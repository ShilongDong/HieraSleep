"""FRD融合关系蒸馏、CCD条件代价蒸馏和DPD决策预测蒸馏。"""
import hashlib
import io
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from models.factory import build_model
from utils.project_paths import project_path
from utils.config import (PROTOTYPE_VARIANT, TRANSPORT_VARIANT, TDPD_VARIANT, CDPD_VARIANT,
                          temporal_prototype_enabled, TEMPORAL_PROTOTYPE_SINKHORN, CORRECTED_DKD_VARIANT)
from .corrected_dkd import prepare_corrected_target, feature_group_diagnostics
from .reliability import teacher_reliability_weights
from .completion import completion_reason
from .modal_distillation import (modal_enabled, modal_pair_contrast, modal_prototype_enabled,
                                 modal_prototype_distillation, MODAL_PROTOTYPE_SINKHORN)
from .feature_completion import completion_enabled, reconstruction_loss
from .task_completion import task_completion_enabled, teacher_task_loss


def teacher_completion(path):
    """确认本折教师已结束训练，并完成当前最佳权重的独立测试。"""
    directory = Path(path).parent
    for name in ('last.pt', 'test_metrics.json', 'test_predictions.npz'):
        if not (directory / name).is_file():
            raise ValueError(f"教师尚未完成训练和测试，缺少 {name}: {directory}")
    last = torch.load(directory / 'last.pt', map_location='cpu', weights_only=True)
    target = last.get('target_epochs', last['config']['epochs'])
    reason = completion_reason(last, target)
    if reason is None or last['best_epoch'] < 1:
        raise ValueError(f"教师尚未完成训练: {directory}，已完成 {last['epoch']}/{target} 轮")
    metrics = json.loads((directory / 'test_metrics.json').read_text(encoding='utf-8'))
    if (metrics.get('epochs_trained') != last['epoch']
            or metrics.get('best_epoch') != last['best_epoch']
            or metrics.get('checkpoint_epoch') != last['best_epoch']):
        raise ValueError(f"教师测试结果与当前训练检查点不一致，请先完成教师测试: {directory}")
    return dict(completed_epoch=last['epoch'], target_epochs=target,
                best_epoch=last['best_epoch'], stop_reason=reason)


def teacher_checkpoint_path(cfg, fold):
    """每折只读取对应完整教师的best.pt，多个缺失率复用同一次教师实验。"""
    run = cfg.get('distillation', {}).get('teacher_run')
    if not run:
        raise ValueError("学生训练需要 --teacher-run 指向完整教师实验目录")
    path = project_path(run) / f'fold_{fold:02d}' / 'best.pt'
    if not path.is_file():
        raise FileNotFoundError(f"对应折教师权重不存在，请先完成教师训练: {path}")
    teacher_completion(path)
    return path


def split_identity(split):
    """目录迁移不改变实验划分；按跨平台记录名、内容哈希及受试者顺序核对。"""
    def filename(path):
        return str(path).replace('\\', '/').rsplit('/', 1)[-1]
    result = dict(split)
    for key in ('train', 'val', 'test'):
        result[key] = [filename(path) for path in split[key]]
    result['data_sha256'] = {filename(path): digest for path, digest in split['data_sha256'].items()}
    if split.get('permutation_path'):
        result['permutation_path'] = filename(split['permutation_path'])
    return result


def load_frozen_teacher(cfg, split, device, snapshot=None):
    """核对任务和训练/验证/测试划分；续训使用last.pt内的固定教师快照。"""
    if snapshot is None:
        path = teacher_checkpoint_path(cfg, split['fold'])
        payload = path.read_bytes()
        checkpoint = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
        completion = teacher_completion(path)
        if checkpoint['epoch'] != completion['best_epoch']:
            raise ValueError(f"教师best.pt与训练/测试记录不一致: {path}")
        snapshot = {key: checkpoint[key] for key in
                    ('model_args', 'model_state', 'config', 'normalization', 'split', 'train_class_counts', 'class_names')}
        snapshot['smoke_test'] = checkpoint.get('smoke_test', True)
        snapshot['completion'] = completion
        snapshot['provenance'] = dict(checkpoint=str(path.resolve()), sha256=hashlib.sha256(payload).hexdigest(),
                                      epoch=checkpoint['epoch'], fold=split['fold'])
    if 'completion' not in snapshot:
        # 旧学生检查点没有完成证据，只在源教师仍可核实时补充；新快照可独立续训。
        path = project_path(snapshot['provenance']['checkpoint'])
        # 先确认源教师权重未变，再读取其完成记录；否则完成状态可能属于另一份权重。
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != snapshot['provenance']['sha256']:
            raise ValueError("旧学生快照的源教师已改变，无法核对教师完成状态")
        completion = teacher_completion(path)
        snapshot = {**snapshot, 'completion': completion}
    if snapshot['model_args'].get('architecture') != 'resnet_perceiver_teacher':
        raise ValueError("学生需要当前resnet_perceiver_teacher完整教师权重")
    if (snapshot['config']['dataset'] != cfg['dataset']
            or snapshot['config']['sequence_length'] != cfg['sequence_length']):
        raise ValueError("教师与学生的数据集或序列长度不一致")
    if split_identity(snapshot['split']) != split_identity(split):
        raise ValueError("教师与学生必须使用同一折、相同训练/验证/测试划分及数据版本")
    if cfg['distillation'].get('initialize_from_teacher', False) and (
            snapshot['model_args'].get('eeg_eog_delayed_pool', False)
            != cfg['model'].get('eeg_eog_delayed_pool', False)):
        raise ValueError("学生初始化需要同版本教师，请核对师生的 EEG/EOG 池化位置")
    teacher = build_model(snapshot['model_args']).to(device)
    teacher.load_state_dict(snapshot['model_state'], strict=True)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher, snapshot


def prediction_distillation(student_logits, teacher_logits, temperature):
    """兼容旧实验的普通预测KL；新学生配置使用DKD。"""
    student = F.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher = F.softmax(teacher_logits.detach().float() / temperature, dim=-1)
    return (F.kl_div(student, teacher, reduction='batchmean') * temperature ** 2).clamp_min(0.)


def dpd_loss(student_logits, teacher_logits, labels, temperature, alpha=1., beta=1.,
                               sample_weights=None):
    """DPD决策预测蒸馏；目标/非目标项沿用DKD计算，可靠性权重按有效片段数平均。"""
    student = student_logits.float() / temperature
    teacher = teacher_logits.detach().float() / temperature
    target = F.one_hot(labels, num_classes=student.shape[-1]).bool()
    student_other = student[~target].reshape(len(labels), -1)
    teacher_other = teacher[~target].reshape(len(labels), -1)
    # 在logit空间合并其余类别，避免先softmax再取log时出现下溢。
    student_binary = torch.stack((student[target], torch.logsumexp(student_other, dim=-1)), dim=-1)
    teacher_binary = torch.stack((teacher[target], torch.logsumexp(teacher_other, dim=-1)), dim=-1)
    def divergence(student_log, teacher_log):
        if sample_weights is None:
            value = F.kl_div(student_log, teacher_log, reduction='batchmean', log_target=True)
        else:
            rows = F.kl_div(student_log, teacher_log, reduction='none', log_target=True).sum(-1)
            value = (rows * sample_weights.detach()).mean()
        return (value * temperature ** 2).clamp_min(0.)

    tckd = divergence(F.log_softmax(student_binary, dim=-1), F.log_softmax(teacher_binary, dim=-1))
    nckd = divergence(F.log_softmax(student_other, dim=-1), F.log_softmax(teacher_other, dim=-1))
    return alpha * tckd + beta * nckd, dict(tckd_loss=tckd, nckd_loss=nckd)


prediction_distillation_dkd = dpd_loss  # 历史协议及调用入口兼容。


def initialize_student_from_teacher(student, teacher):
    """骨干严格加载；学生启用辅助头时优先复用教师头，缺少时保留新头初始化。"""
    source = teacher.state_dict()
    backbone = {key: value for key, value in source.items()
                if not key.startswith('auxiliary_heads.')}
    auxiliary = {key: source.get(key, value) for key, value in student.state_dict().items()
                 if key.startswith('auxiliary_heads.')}
    student_only = {key: value for key, value in student.state_dict().items()
                    if key.startswith(('completion.', 'local_readout.')) or key == 'generated_embedding'}
    student.load_state_dict({**backbone, **auxiliary, **student_only}, strict=True)


def frd_loss(student_features, teacher_features, temperature, eps=1e-8, relation_weight=1.,
              return_per_epoch=False, sample_weights=None):
    """FRD融合关系蒸馏；逐片段MSE与关系KL，查询行及教师参照列可同时软降权。"""
    student, teacher = student_features.float(), teacher_features.detach().float()
    mse = (student - teacher).square().mean(-1)
    weights = torch.ones_like(mse) if sample_weights is None else sample_weights.detach()
    weighted_mse = (weights * mse).mean()
    zero = mse.sum() * 0.
    if len(student) == 1:
        # 单个样本没有可学习的样本间关系，回退为同一片段的特征匹配。
        diagnostics = dict(feature_mse=weighted_mse, relation_kl=zero, weighted_relation_kl=zero)
        if return_per_epoch:
            diagnostics['_per_epoch_loss'] = weights * mse
        return weighted_mse, diagnostics
    student_teacher = F.normalize(student, dim=-1, eps=eps) @ F.normalize(teacher, dim=-1, eps=eps).T
    teacher_teacher = F.normalize(teacher, dim=-1, eps=eps) @ F.normalize(teacher, dim=-1, eps=eps).T
    student_scores, teacher_scores = student_teacher / temperature, teacher_teacher / temperature
    if sample_weights is not None:
        # 错误教师片段作为参照列时也软降权；师生在同一个加权参照集合上归一化。
        reference_prior = weights.log().unsqueeze(0)
        student_scores = student_scores + reference_prior
        teacher_scores = teacher_scores + reference_prior
    log_student = F.log_softmax(student_scores, dim=-1)
    log_teacher = F.log_softmax(teacher_scores, dim=-1)
    # 对称KL的等价形式；近似相同分布时避免分别计算两项KL后相减带来的舍入残差。
    relation_rows = (.5 * (log_student.exp() - log_teacher.exp())
                     * (log_student - log_teacher)).sum(-1)
    relation_kl = (weights * relation_rows).mean().clamp_min(0.)
    weighted_relation = relation_weight * relation_kl
    loss = weighted_mse + weighted_relation
    diagnostics = dict(feature_mse=weighted_mse, relation_kl=relation_kl, weighted_relation_kl=weighted_relation)
    if return_per_epoch:
        diagnostics['_per_epoch_loss'] = weights * (mse + relation_weight * relation_rows)
    return loss, diagnostics


cafd_loss = frd_loss  # 历史协议及调用入口兼容。


def distillation_losses(student, teacher, valid, settings, labels=None, prototype_bank=None, class_weights=None,
                        geometry_bank=None, teacher_model=None, *, include_prediction=True):
    """仅有效片段参与。可延后加入预测损失，供训练循环在A/B平均后决定开关。"""
    zero = student['logits'][valid].sum() * 0.
    use_corrected = settings.get('prediction_variant') == CORRECTED_DKD_VARIANT
    use_dkd = settings.get('prediction_variant', 'temperature_kl') in ('dkd_v1', CORRECTED_DKD_VARIANT)
    sample_weights = None
    # 仅兼容历史TeacherSoft检查点；当前默认配置使用原固定权重。
    if settings.get('teacher_reliability') and valid.any():
        if labels is None:
            raise ValueError('三级教师软权重需要有效片段的真实训练标签')
        sample_weights = teacher.get('distillation_weights')
        if sample_weights is None:
            sample_weights = teacher_reliability_weights(
                teacher['logits'][valid], labels[valid], settings['teacher_reliability']['wrong_weight'])
    use_transport = settings.get('prediction_variant') == TRANSPORT_VARIANT
    use_temporal_transport = settings.get('prediction_variant') == TDPD_VARIANT
    use_cdpd = settings.get('prediction_variant') == CDPD_VARIANT
    prediction_terms = dict(tckd_loss=zero, nckd_loss=zero) if use_dkd else {}
    corrected_target = None
    if use_corrected:
        if labels is None:
            raise ValueError('纠错DKD需要有效片段的真实类别标签')
        corrected_target = teacher.get('corrected_dkd_target')
        if corrected_target is None:
            corrected_target = prepare_corrected_target(teacher['logits'][valid], labels[valid], settings['temperature'])
    if use_transport or use_temporal_transport:
        from .geometry_transport import TRANSPORT_METRICS
        prediction_terms = {key: zero for key in TRANSPORT_METRICS}
    if use_cdpd:
        from .cdpd import CDPD_METRICS
        prediction_terms = {key: zero for key in CDPD_METRICS}
    use_prototype = settings.get('feature_variant') == PROTOTYPE_VARIANT
    temporal_proto_terms = {}
    temporal_rows, temporal_scope = None, None
    if temporal_prototype_enabled(settings):
        if geometry_bank is None or labels is None:
            raise ValueError('时序原型蒸馏需要本折教师的时序原型库和标签')
        from .prototypes import ccd_loss
        section = settings['temporal_prototype_distillation']
        use_sinkhorn = section['variant'] == TEMPORAL_PROTOTYPE_SINKHORN
        # 新SK版本对全部有效片段等权；历史KL版本仍只监督缺失片段。
        selected = valid if use_sinkhorn else valid & student['missing']
        count = selected.sum()
        temporal_proto_loss = zero
        if count:
            temporal_proto_loss, temporal_diagnostics = ccd_loss(
                student['temporal_features'][selected], teacher['temporal_features'][selected],
                labels[selected], geometry_bank, section['temperature'],
                return_per_epoch=use_corrected,
                sample_weights=sample_weights[selected[valid]] if sample_weights is not None else None,
                **({'cost': geometry_bank['prototype_costs'],
                    'sinkhorn_epsilon': section['sinkhorn_epsilon']} if use_sinkhorn else {}))
            if use_corrected:
                temporal_rows = temporal_diagnostics['_per_epoch_loss']
                temporal_scope = selected[valid]
        temporal_proto_terms = dict(temporal_proto_loss=temporal_proto_loss, temporal_proto_epochs=count)
    modal_proto_loss, modal_proto_terms = zero, {}
    if modal_prototype_enabled(settings):
        if geometry_bank is None or labels is None:
            raise ValueError('模态原型蒸馏需要本折教师的逐模态原型库和标签')
        modal_proto = settings['modal_prototype_distillation']
        weighted = modal_proto.get('class_weighted', False)
        if weighted and class_weights is None:
            raise ValueError('类别加权模态原型蒸馏需要训练集类别权重')
        epsilon = (modal_proto['sinkhorn_epsilon']
                   if modal_proto['variant'] == MODAL_PROTOTYPE_SINKHORN else None)
        modal_proto_loss, modal_proto_terms = modal_prototype_distillation(
            student['modal_features'], teacher['modal_features'], student['available'],
            valid, labels, geometry_bank, modal_proto['temperature'], class_weights if weighted else None,
            sinkhorn_epsilon=epsilon)
    if not valid.any():
        modal_terms = {**modal_proto_terms, **temporal_proto_terms}
        if use_corrected:
            modal_terms.update(corrected_target['metrics'])
        if completion_enabled(settings):
            if task_completion_enabled(settings):
                with torch.no_grad():
                    _, modal_terms = reconstruction_loss(student, teacher, valid)
                modal_terms['completion_smooth_l1'] = modal_terms.pop('completion_loss')
                _, task_terms = teacher_task_loss(student, teacher, valid, labels, teacher_model, class_weights)
                modal_terms.update(task_terms)
            else:
                _, modal_terms = reconstruction_loss(student, teacher, valid)
        if modal_enabled(settings):
            _, modal_terms = modal_pair_contrast(student['modal_features'], teacher['modal_features'],
                student['available'], valid, labels, settings['modal_distillation']['margin'])
        if use_prototype:
            return zero, dict(prediction_distillation_loss=zero, prototype_loss=zero,
                              prototype_teacher_entropy=zero, prototype_student_entropy=zero,
                              prototype_teacher_class_mass=zero, prototype_student_class_mass=zero,
                              **prediction_terms, **modal_terms)
        return zero, dict(prediction_distillation_loss=zero, cafd_loss=zero,
                          feature_mse=zero, relation_kl=zero, weighted_relation_kl=zero,
                          **prediction_terms, **modal_terms)
    if use_temporal_transport:
        if geometry_bank is None or labels is None or 'temporal_features' not in teacher:
            raise ValueError('TDPD需要同层原型库、真实标签和完整教师时序后特征')
        from .temporal_geometry import temporal_geometry_transport_dkd
        prediction, prediction_terms = temporal_geometry_transport_dkd(
            student['logits'][valid], teacher['logits'][valid], labels[valid],
            teacher['temporal_features'][valid], geometry_bank, settings)
    elif use_cdpd:
        if labels is None or 'available' not in student:
            raise ValueError('CDPD需要真实类别和学生当前的可用模态掩码')
        from .cdpd import cdpd_distillation
        prediction, prediction_terms = cdpd_distillation(
            student['logits'][valid], teacher['logits'][valid], labels[valid], student['available'][valid], settings)
    elif use_transport:
        if geometry_bank is None or labels is None or 'modal_features' not in teacher:
            raise ValueError('CGTD需要逐模态原型、真实标签和固定教师的模态特征')
        from .geometry_transport import geometry_transport_dkd
        prediction, prediction_terms = geometry_transport_dkd(
            student['logits'][valid], teacher['logits'][valid], labels[valid], student['available'][valid],
            teacher['modal_features'][valid], geometry_bank, settings)
    elif use_dkd and not use_corrected and settings['prediction_weight'] == 0:
        prediction = zero
    elif use_dkd:
        if labels is None:
            raise ValueError('DKD需要有效片段的真实类别标签')
        teacher_prediction = corrected_target['logits'] if use_corrected else teacher['logits'][valid]
        prediction, prediction_terms = dpd_loss(
            student['logits'][valid], teacher_prediction, labels[valid], settings['temperature'],
            settings.get('dkd_alpha', 1.), settings.get('dkd_beta', 1.), sample_weights=sample_weights)
        if use_corrected:
            prediction_terms.update(corrected_target['metrics'])
            # 诊断使用detach后的预测，不额外改变学生梯度或主损失分母。
            with torch.no_grad():
                logits, y = student['logits'][valid].detach().float(), labels[valid]
                ce = F.cross_entropy(logits, y, reduction='none')
                correct = logits.argmax(-1) == y
                for name, group in (('correct', ~corrected_target['wrong']), ('wrong', corrected_target['wrong'])):
                    count = group.sum()
                    grouped_dkd = zero.detach()
                    if count:
                        grouped_dkd, _ = prediction_distillation_dkd(
                            logits[group], teacher_prediction[group], y[group], settings['temperature'],
                            settings.get('dkd_alpha', 1.), settings.get('dkd_beta', 1.))
                    prefix = f'correction_{name}_'
                    prediction_terms[prefix+'dkd'] = grouped_dkd
                    prediction_terms[prefix+'student_ce'] = ce[group].sum()/count.clamp_min(1)
                    prediction_terms[prefix+'student_accuracy'] = correct[group].float().sum()/count.clamp_min(1)
    else:
        prediction = prediction_distillation(student['logits'][valid], teacher['logits'][valid], settings['temperature'])
    if use_prototype:
        from .prototypes import prototype_relation_loss
        if prototype_bank is None or labels is None:
            raise ValueError('原型蒸馏需要固定教师原型库和训练标签')
        feature, diagnostics = prototype_relation_loss(
            student['features'][valid], teacher['features'][valid], labels[valid], prototype_bank,
            settings['prototype_temperature'], class_weights)
        feature_name = 'prototype_loss'
    else:
        feature_name = 'cafd_loss'
        if settings['feature_weight'] > 0 or use_corrected:
            feature, diagnostics = frd_loss(student['features'][valid], teacher['features'][valid],
                                            settings['relation_temperature'], relation_weight=settings['relation_weight'],
                                            return_per_epoch=use_corrected, sample_weights=sample_weights)
        else:
            feature = zero
            diagnostics = dict(feature_mse=zero, relation_kl=zero, weighted_relation_kl=zero)
    total = settings['feature_weight'] * feature
    if include_prediction:
        total = settings['prediction_weight'] * prediction + total
    terms = dict(prediction_distillation_loss=prediction, **{feature_name: feature}, **prediction_terms, **diagnostics)
    if use_corrected:
        cafd_rows = terms.pop('_per_epoch_loss', None)
        terms.update(feature_group_diagnostics(corrected_target, cafd_rows, temporal_rows, temporal_scope))
    if completion_enabled(settings):
        if task_completion_enabled(settings):
            with torch.no_grad():
                _, diagnostic_terms = reconstruction_loss(student, teacher, valid)
            # 逐模态原始字段留给计数汇总；整体SmoothL1仅作诊断。
            completion_terms = diagnostic_terms
            completion_terms['completion_smooth_l1'] = completion_terms.pop('completion_loss')
            reconstruction, task_terms = teacher_task_loss(student, teacher, valid, labels, teacher_model, class_weights)
            completion_terms.update(task_terms)
        else:
            reconstruction, completion_terms = reconstruction_loss(student, teacher, valid)
        total = total + settings['feature_completion']['weight'] * reconstruction
        terms.update(completion_terms)
    if modal_enabled(settings):
        if labels is None:
            raise ValueError('MPCD需要真实片段标签')
        modal, modal_terms = modal_pair_contrast(
            student['modal_features'], teacher['modal_features'], student['available'], valid,
            labels, settings['modal_distillation']['margin'])
        total = total+settings['modal_distillation']['weight']*modal
        terms.update(modal_terms)
    if modal_proto_terms:
        total = total + modal_proto['weight'] * modal_proto_loss
        terms.update(modal_proto_terms)
    if temporal_proto_terms:
        total = total + section['weight'] * temporal_proto_loss
        terms.update(temporal_proto_terms)
    return total, terms
