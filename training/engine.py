"""教师分类和学生蒸馏的训练/评估，仅统计有效30秒片段。"""
from contextlib import nullcontext
import numpy as np
import torch
from evaluation.metrics import classification_metrics
from utils.config import (PAIRED_TRAINING_VIEWS, PROTOTYPE_VARIANT, TRANSPORT_VARIANT, TDPD_VARIANT,
                          temporal_prototype_enabled, TEMPORAL_PROTOTYPE_SINKHORN, CORRECTED_DKD_VARIANT,
                          SCKD_DKD_GATE)
from .corrected_dkd import (prepare_corrected_target, accumulate_correction_metrics, correction_epoch_metrics)
from .sckd import local_global_gradient_cosine
from .reliability import teacher_reliability_weights
from .modal_distillation import (modal_enabled, accumulate_modal_metrics, modal_epoch_metrics,
                                 modal_prototype_enabled, accumulate_modal_prototype_metrics,
                                 modal_prototype_epoch_metrics)
from .feature_completion import (completion_enabled, accumulate_completion_metrics,
                                 completion_epoch_metrics)
from .task_completion import (task_completion_enabled, accumulate_task_metrics,
                              task_epoch_metrics, reconstruction_diagnostics)
from .local_response import (local_response_enabled, capture_local_tokens, teacher_response_targets,
                             local_response_loss, accumulate_local_metrics, local_epoch_metrics)


def auxiliary_classification_terms(view, labels, criterion):
    """仅监督本视图中可用且标签有效的片段，返回各模态自己的归一化分母。"""
    valid = labels != -100
    terms = {}
    for column, (key, prediction) in enumerate(view['auxiliary_logits'].items()):
        selected = valid & view['available'][:, :, column]
        y = labels[selected]
        if len(y):
            value = criterion(prediction[selected], y)
            count = float(criterion.weight[y].sum()) if criterion.weight is not None else len(y)
        else:
            value, count = view['logits'].sum()*0., 0.
        terms[key] = (value, count, len(y))
    return terms


def run_epoch(model, loader, criterion, device, optimizer=None, max_batches=None,
              teacher_model=None, distillation_config=None, teacher_loss_config=None, prototype_bank=None,
              geometry_bank=None, student_loss_config=None):
    model.train(optimizer is not None)
    train_distillation = optimizer is not None and getattr(model, 'is_student', False)
    train_auxiliary = optimizer is not None and getattr(model, 'auxiliary_classification', False)
    auxiliary_settings = student_loss_config if train_distillation else teacher_loss_config
    if train_auxiliary and auxiliary_settings is None:
        raise ValueError('辅助分类需要对应的student_loss或teacher_loss配置')
    if train_distillation and (teacher_model is None or distillation_config is None):
        raise ValueError("学生训练需要固定完整教师和distillation配置")
    train_paired = (train_distillation
                    and distillation_config.get('training_views') == PAIRED_TRAINING_VIEWS)
    train_modal = train_distillation and modal_enabled(distillation_config)
    train_modal_proto = train_distillation and modal_prototype_enabled(distillation_config)
    train_temporal_proto = train_distillation and temporal_prototype_enabled(distillation_config)
    train_corrected = train_distillation and distillation_config.get('prediction_variant') == CORRECTED_DKD_VARIANT
    # 历史TeacherSoft实验沿用保存协议；当前学生配置不启用此分支。
    train_reliability = train_distillation and bool(distillation_config.get('teacher_reliability'))
    if train_reliability:
        reliability_counts = torch.zeros(len(model.class_names), 2, dtype=torch.long, device=device)
        wrong_weight = distillation_config['teacher_reliability']['wrong_weight']
    correction_totals = [{} for _ in range(2 if train_paired else 1)]
    train_sckd = train_distillation and distillation_config.get('prediction_gate') == SCKD_DKD_GATE
    if train_sckd:
        temporal_parameters = tuple(parameter for parameter in model.temporal.parameters() if parameter.requires_grad)
        gate_totals = {state: dict(batches=0, valid_epochs=0, teacher_errors=0)
                       for state in ('open', 'closed')}
        cosine_sum = 0.
    train_completion = train_distillation and completion_enabled(distillation_config)
    train_task_completion = train_distillation and task_completion_enabled(distillation_config)
    train_local = train_distillation and local_response_enabled(distillation_config)
    local_totals = [{} for _ in range(2 if train_paired else 1)]
    task_totals = [{} for _ in range(2 if train_paired else 1)]
    completion_totals = [{} for _ in range(2 if train_paired else 1)]
    modal_totals = [{} for _ in range(2 if train_paired else 1)]
    modal_proto_totals = [{} for _ in range(2 if train_paired else 1)]
    if teacher_model is not None:
        teacher_model.eval()
    distillation_totals = {}
    distillation_denominators = {}
    distillation_epochs = 0
    view_count = 2 if train_paired else 1
    auxiliary_totals = [{} for _ in range(view_count)]
    auxiliary_denominators = [{} for _ in range(view_count)]
    auxiliary_epochs = [{} for _ in range(view_count)]
    y_all, p_all = [], []
    classification_total, total_count = 0., 0.
    context = torch.enable_grad() if optimizer is not None else torch.no_grad()
    with context:
        for batch_id, batch in enumerate(loader):
            if max_batches is not None and batch_id >= max_batches:
                break
            labels = batch["labels"].to(device)
            if hasattr(model, "input_shapes"):
                signals = {key: batch[key].to(device) for key in model.input_shapes}
                kwargs = {"lengths": batch["length"]}
                if model.apply_modality_mask:
                    kwargs["modality_mask"] = batch.get("modality_mask")
                if train_distillation or train_auxiliary:
                    with capture_local_tokens(model) if train_local else nullcontext() as local_tokens:
                        details = model(signals, **kwargs, return_details=True,
                                        **({'return_auxiliary': True} if train_auxiliary else {}),
                                        **({'return_modal_features': True} if train_modal or train_modal_proto else {}),
                                        **({'return_temporal_features': True} if train_temporal_proto else {}),
                                        **({'paired_views': True} if train_paired else {}))
                    logits = details['logits']
                else:
                    logits = model(signals, **kwargs)
            else:
                logits = model(batch["eeg"].to(device), batch["eog"].to(device), batch["length"])
            flat_labels, flat_logits = labels.flatten(), logits.reshape(-1, logits.shape[-1])
            valid = flat_labels != -100
            classification_loss = criterion(flat_logits[valid], flat_labels[valid])
            loss = classification_loss
            distillation_terms = None
            auxiliary_views = []
            if train_distillation:
                from .distillation import distillation_losses
                teacher_options = {}
                if train_modal or train_completion or train_modal_proto:
                    teacher_options['return_modal_features'] = True
                if distillation_config.get('prediction_variant') == TRANSPORT_VARIANT:
                    teacher_options['return_modal_features'] = True
                if train_temporal_proto or distillation_config.get('prediction_variant') == TDPD_VARIANT:
                    teacher_options['return_temporal_features'] = True
                if train_local:
                    local_settings = distillation_config['local_response']
                    teacher_details, local_targets = teacher_response_targets(
                        teacher_model, signals, batch['length'], labels, local_settings['eps'],
                        variant=local_settings['variant'], **teacher_options)
                else:
                    with torch.no_grad():
                        teacher_details = teacher_model(signals, lengths=batch['length'], return_details=True,
                                                        **teacher_options)
                if train_reliability:
                    # 完整教师每批只算一次权重；A/B共用，计数只覆盖一遍有效片段。
                    teacher_valid = labels != -100
                    teacher_labels = labels[teacher_valid]
                    teacher_logits = teacher_details['logits'][teacher_valid]
                    teacher_details['distillation_weights'] = teacher_reliability_weights(
                        teacher_logits, teacher_labels, wrong_weight)
                    teacher_wrong = teacher_logits.argmax(-1) != teacher_labels
                    reliability_counts += torch.bincount(
                        teacher_labels * 2 + teacher_wrong,
                        minlength=reliability_counts.numel()).reshape_as(reliability_counts)
                if train_corrected:
                    # 原始A与轮换B具有相同有效片段和标签，概率校正只准备一次。
                    teacher_valid = labels != -100
                    teacher_details['corrected_dkd_target'] = prepare_corrected_target(
                        teacher_details['logits'][teacher_valid], labels[teacher_valid],
                        distillation_config['temperature'])
                auxiliary, distillation_terms = distillation_losses(
                    details, teacher_details, valid.reshape(labels.shape), distillation_config, labels=labels,
                    prototype_bank=prototype_bank, class_weights=criterion.weight, geometry_bank=geometry_bank,
                    teacher_model=teacher_model, include_prediction=not train_sckd)
                if train_paired:
                    factual_classification, factual_terms = classification_loss, distillation_terms
                    paired = details['paired']
                    if paired is not None:
                        paired_classification = criterion(paired['logits'].reshape_as(flat_logits)[valid], flat_labels[valid])
                        paired_auxiliary, paired_terms = distillation_losses(
                            paired, teacher_details, valid.reshape(labels.shape), distillation_config, labels=labels,
                            prototype_bank=prototype_bank, class_weights=criterion.weight, geometry_bank=geometry_bank,
                            teacher_model=teacher_model, include_prediction=not train_sckd)
                        classification_loss = (factual_classification + paired_classification) / 2
                        auxiliary = (auxiliary + paired_auxiliary) / 2
                        distillation_terms = {key: (factual_terms[key] + paired_terms[key]) / 2
                                              for key in factual_terms}
                    else:
                        # 全模态等A/B掩码完全相同的批次只算一次，复用A的损失。
                        paired_classification, paired_terms = factual_classification, factual_terms
                        distillation_terms = dict(factual_terms)
                    distillation_terms.update(factual_classification_loss=factual_classification,
                                              paired_classification_loss=paired_classification,
                                              paired_branch_active=logits.new_tensor(float(paired is not None)))
                    for prefix, terms in (('factual', factual_terms), ('paired', paired_terms)):
                        for key, value in terms.items():
                            distillation_terms[f'{prefix}_{key}'] = value
                if train_sckd:
                    prediction_loss = distillation_terms['prediction_distillation_loss']
                    cosine = local_global_gradient_cosine(classification_loss, prediction_loss, temporal_parameters)
                    gate_state = 'open' if cosine >= 0. else 'closed'
                    cosine_sum += cosine
                    if gate_state == 'open':
                        auxiliary = auxiliary + distillation_config['prediction_weight'] * prediction_loss
                    distillation_terms['sckd_dkd_applied_loss'] = prediction_loss.detach() * (gate_state == 'open')
                if train_corrected:
                    views = (factual_terms, paired_terms) if train_paired else (distillation_terms,)
                    for state, terms in zip(correction_totals, views):
                        accumulate_correction_metrics(state, terms)
                if train_modal:
                    views = (factual_terms, paired_terms) if train_paired else (distillation_terms,)
                    for state, terms in zip(modal_totals, views):
                        accumulate_modal_metrics(state, terms, len(model.encoders))
                if train_modal_proto:
                    views = (factual_terms, paired_terms) if train_paired else (distillation_terms,)
                    for state, terms in zip(modal_proto_totals, views):
                        accumulate_modal_prototype_metrics(state, terms, len(model.encoders))
                if train_completion:
                    views = (factual_terms, paired_terms) if train_paired else (distillation_terms,)
                    for state, terms in zip(completion_totals, views):
                        accumulate_completion_metrics(state, terms, len(model.encoders))
                if train_task_completion:
                    views = (factual_terms, paired_terms) if train_paired else (distillation_terms,)
                    for state, terms in zip(task_totals, views):
                        accumulate_task_metrics(state, terms)
                loss = classification_loss + auxiliary
                if train_local:
                    # 与A/B的CE、DKD、CAFD使用相同的视图平均；整轮另按实际局部监督数累计。
                    views = [details]
                    if train_paired:
                        views.append(details['paired'] if details['paired'] is not None else details)
                    local_losses = []
                    for view, state in zip(views, local_totals):
                        value, terms = local_response_loss(local_tokens, local_targets, view['available'],
                                                          valid.reshape(labels.shape), local_settings['eps'])
                        local_losses.append(value)
                        accumulate_local_metrics(state, terms)
                    loss = loss + local_settings['weight']*torch.stack(local_losses).mean()
            if train_auxiliary:
                factual_auxiliary = auxiliary_classification_terms(details, labels, criterion)
                auxiliary_views = [factual_auxiliary]
                if train_paired:
                    auxiliary_views.append(auxiliary_classification_terms(details['paired'], labels, criterion)
                                           if details['paired'] is not None else factual_auxiliary)
                auxiliary_loss = sum(sum(value[0] for value in terms.values())
                                     for terms in auxiliary_views)/view_count
                loss = loss + auxiliary_settings['auxiliary_weight']*auxiliary_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"非有限损失，batch={batch_id}")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
            count = int(valid.sum())
            if train_sckd:
                group = gate_totals[gate_state]
                group['batches'] += 1
                group['valid_epochs'] += count
                teacher_wrong = teacher_details['logits'].argmax(-1).ne(labels).flatten()
                group['teacher_errors'] += int((teacher_wrong & valid).sum())
            denominator = float(criterion.weight[flat_labels[valid]].sum()) if criterion.weight is not None else count
            classification_total += float(classification_loss.detach()) * denominator
            total_count += denominator
            for index, terms in enumerate(auxiliary_views):
                for key, (term, term_count, epochs) in terms.items():
                    auxiliary_totals[index][key] = auxiliary_totals[index].get(key, 0.) + float(term.detach())*term_count
                    auxiliary_denominators[index][key] = auxiliary_denominators[index].get(key, 0.) + term_count
                    auxiliary_epochs[index][key] = auxiliary_epochs[index].get(key, 0) + epochs
            if distillation_terms is not None:
                distillation_epochs += count
                for key, value in distillation_terms.items():
                    if key.startswith(('modal_', 'factual_modal_', 'paired_modal_',
                                       'completion_', 'factual_completion_', 'paired_completion_',
                                       'correction_', 'factual_correction_', 'paired_correction_')):
                        continue
                    if key.endswith('temporal_proto_epochs'):
                        distillation_totals[key] = distillation_totals.get(key, 0.) + int(value)
                        distillation_denominators[key] = 1
                        continue
                    # CE和类别加权原型项按类别权重和汇总；DKD等按有效片段数汇总。
                    if key.endswith('temporal_proto_loss'):
                        # A/B只轮换模态列；按该协议实际参与原型监督的片段数汇总。
                        term_count = int(distillation_terms[key.removesuffix('loss')+'epochs'])
                    else:
                        term_count = denominator if key.endswith('_classification_loss') or 'prototype_' in key else count
                    distillation_totals[key] = distillation_totals.get(key, 0.) + float(value.detach()) * term_count
                    distillation_denominators[key] = distillation_denominators.get(key, 0.) + term_count
            y_all.append(flat_labels[valid].detach().cpu().numpy())
            p_all.append(flat_logits[valid].argmax(-1).detach().cpu().numpy())
    if not y_all:
        raise ValueError("加载器没有提供有效批次")
    y, pred = np.concatenate(y_all), np.concatenate(p_all)
    metrics = classification_metrics(y, pred, getattr(model, "class_names", None))
    metrics.update(loss=classification_total / total_count,
                   partial_evaluation=max_batches is not None, max_batches=max_batches)
    if train_distillation:
        metrics.update(classification_loss=classification_total / total_count,
                       distillation_epochs=distillation_epochs,
                       loss_aggregation=('component_means_prototype_weighted_v1'
                                         if distillation_config.get('feature_variant') == PROTOTYPE_VARIANT
                                         else 'component_means_v2'),
                       **{key: value / distillation_denominators[key] if distillation_denominators[key] else 0.
                          for key, value in distillation_totals.items()})
        prediction_key = 'sckd_dkd_applied_loss' if train_sckd else 'prediction_distillation_loss'
        metrics['weighted_prediction_distillation_loss'] = distillation_config['prediction_weight'] * metrics[prediction_key]
        if train_sckd:
            batches = sum(group['batches'] for group in gate_totals.values())
            metrics['sckd_dkd_mean_cosine'] = cosine_sum / batches
            metrics['sckd_dkd_open_fraction'] = gate_totals['open']['batches'] / batches
            for state, group in gate_totals.items():
                metrics.update({f'sckd_dkd_{state}_{key}': value for key, value in group.items()})
                n = group['valid_epochs']
                metrics[f'sckd_dkd_{state}_teacher_error_rate'] = group['teacher_errors'] / n if n else None
        feature_name = ('prototype_loss' if distillation_config.get('feature_variant') == PROTOTYPE_VARIANT else 'cafd_loss')
        metrics[f'weighted_{feature_name}'] = distillation_config['feature_weight'] * metrics[feature_name]
        # 各项分母不同，总损失日志由各项的整轮均值重组，不再共用CE分母。
        metrics['loss'] += metrics['weighted_prediction_distillation_loss'] + metrics[f'weighted_{feature_name}']
        if train_corrected:
            metrics.update(correction_epoch_metrics(correction_totals))
        if train_temporal_proto:
            weight = distillation_config['temporal_prototype_distillation']['weight']
            metrics['weighted_temporal_proto_loss'] = weight * metrics['temporal_proto_loss']
            metrics['loss'] += metrics['weighted_temporal_proto_loss']
            metrics['loss_aggregation'] = (
                'temporal_prototype_valid_counts_v1'
                if distillation_config['temporal_prototype_distillation']['variant'] == TEMPORAL_PROTOTYPE_SINKHORN
                else 'temporal_prototype_missing_valid_counts_v1')
        if train_reliability:
            counts = reliability_counts.cpu().tolist()
            groups = [('reliability', reliability_counts.sum(0).cpu().tolist())]
            groups.extend((f'reliability_class_{i}', values) for i, values in enumerate(counts))
            for prefix, (correct_count, wrong_count) in groups:
                count = correct_count + wrong_count
                metrics.update({f'{prefix}_count': count,
                                f'{prefix}_wrong_count': wrong_count,
                                f'{prefix}_error_rate': wrong_count / count if count else 0.,
                                f'{prefix}_mean_weight': (correct_count + wrong_weight * wrong_count) / count
                                if count else 0.})
            metrics['reliability_wrong_weight'] = wrong_weight
            metrics['loss_aggregation'] = 'teacher_reliability_all_valid_epoch_mean_v1'
        if train_local:
            metrics.update(local_epoch_metrics(local_totals, distillation_config['local_response']['weight']))
            metrics['loss'] += metrics['weighted_local_response_loss']
            metrics['loss_aggregation'] = 'local_response_per_view_per_modality_valid_counts_v1'
        if train_modal:
            metrics.update(modal_epoch_metrics(modal_totals, distillation_config['modal_distillation']['weight']))
            metrics['loss'] += metrics['weighted_modal_loss']
            metrics['loss_aggregation'] = 'per_view_per_modality_query_means_v1'
        if train_modal_proto:
            section = distillation_config['modal_prototype_distillation']
            metrics.update(modal_prototype_epoch_metrics(modal_proto_totals, section['weight']))
            metrics['loss'] += metrics['weighted_modal_proto_loss']
            metrics['loss_aggregation'] = ('modal_prototype_per_view_per_modality_weight_sums_v1'
                                           if section.get('class_weighted')
                                           else 'modal_prototype_per_view_per_modality_valid_counts_v1')
        if train_completion:
            weight = distillation_config['feature_completion']['weight']
            if train_task_completion:
                metrics.update(reconstruction_diagnostics(completion_epoch_metrics(completion_totals, 0.)))
                metrics.update(task_epoch_metrics(task_totals, weight))
            else:
                metrics.update(completion_epoch_metrics(completion_totals, weight))
            metrics['loss'] += metrics['weighted_completion_loss']
            metrics['loss_aggregation'] = ('task_ce_class_weighted_and_reconstruction_diagnostic_v1' if train_task_completion
                                           else 'per_view_per_modality_missing_counts_v1')
    if train_auxiliary:
        metrics['classification_loss'] = classification_total / total_count
        means = [{key: total/counts[key] if counts[key] else 0. for key, total in totals.items()}
                 for totals, counts in zip(auxiliary_totals, auxiliary_denominators)]
        weight = auxiliary_settings['auxiliary_weight']
        weighted_total = 0.
        for key in means[0]:
            value = sum(terms[key] for terms in means)/view_count
            weighted = weight*value
            metrics[f'{key}_classification_loss'] = value
            metrics[f'weighted_{key}_classification_loss'] = weighted
            metrics[f'{key}_auxiliary_epochs'] = sum(counts[key] for counts in auxiliary_epochs)
            weighted_total += weighted
        metrics['weighted_auxiliary_loss'] = weighted_total
        metrics.update(auxiliary_weight=weight, auxiliary_scope='observed_valid_epochs')
        metrics['loss'] += weighted_total
        if train_paired:
            for prefix, terms, counts in zip(('factual', 'paired'), means, auxiliary_epochs):
                metrics.update({f'{prefix}_{key}_classification_loss': value for key, value in terms.items()})
                metrics.update({f'{prefix}_{key}_auxiliary_epochs': count for key, count in counts.items()})
                metrics[f'{prefix}_weighted_auxiliary_loss'] = weight*sum(terms.values())
            metrics['loss_aggregation'] = 'per_view_observed_auxiliary_component_means_v1'
    if train_distillation and distillation_config.get('module_names'):
        # 新日志使用三级模块名；旧字段同时保留，供历史分析和检查点调用读取。
        aliases = {'cafd_loss': 'frd_loss', 'temporal_proto_loss': 'ccd_loss',
                   'temporal_proto_epochs': 'ccd_epochs', 'prediction_distillation_loss': 'dpd_loss',
                   'tckd_loss': 'dpd_target_loss', 'nckd_loss': 'dpd_non_target_loss'}
        for source, target in aliases.items():
            for prefix in ('', 'weighted_', 'factual_', 'paired_'):
                if prefix + source in metrics:
                    metrics[prefix + target] = metrics[prefix + source]
        metrics['distillation_module_names'] = dict(distillation_config['module_names'])
    return metrics, y, pred
