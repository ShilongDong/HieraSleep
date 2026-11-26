"""配置、随机种子与运行目录管理。"""
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from .project_paths import ROOT, data_root, project_path, rebase_project_paths

BASELINE_ARCHITECTURE = "resnet_perceiver_baseline"
SUPPORTED_ARCHITECTURES = ("resnet_perceiver_teacher", "resnet_perceiver_student", BASELINE_ARCHITECTURE)
CAFD_VARIANT = 'mse_relation_kl_v2'
PROTOTYPE_VARIANT = 'fixed_teacher_multi_prototype_kl_v1'
TRANSPORT_VARIANT = 'observed_geometry_transport_dkd_v1'
TDPD_VARIANT = 'complete_teacher_post_temporal_geometry_transport_dkd_v1'
# 协议ID保持不变，历史导入和已保存检查点继续兼容；对外名称由配置记录。
TEMPORAL_TRANSPORT_VARIANT = TDPD_VARIANT
CDPD_VARIANT = 'conditional_decoupled_prediction_distillation_v1'
CORRECTED_DKD_VARIANT = 'label_rectified_dkd_v1'
SCKD_DKD_GATE = 'sckd_local_global_batch_v1'
DPD_ERROR_GRADIENT = 'wrong_teacher_margin_projection_v1'  # 历史权重的评估标记
TEACHER_RELIABILITY_VARIANT = 'teacher_correctness_soft_weight_v1'
DISTILLATION_MODULE_NAMES = dict(fusion='FRD', semantic='CCD', decision='DPD')
PAIRED_TRAINING_VIEWS = 'paired_mask_permutation_v1'
TEMPORAL_PROTOTYPE_VARIANT = 'missing_epoch_temporal_prototype_kl_v1'
TEMPORAL_PROTOTYPE_SINKHORN = 'valid_epoch_temporal_prototype_sinkhorn_v1'


def teacher_reliability_name(settings):
    section = (settings or {}).get('teacher_reliability')
    return f"TeacherSoftW{section['wrong_weight']:g}".replace('.', 'p') if section else ''


def temporal_prototype_enabled(settings):
    return ((settings or {}).get('temporal_prototype_distillation') or {}).get('weight', 0.) > 0


def temporal_prototype_name(settings):
    if not temporal_prototype_enabled(settings):
        return ''
    section = settings['temporal_prototype_distillation']
    if section['variant'] == TEMPORAL_PROTOTYPE_SINKHORN:
        return settings.get('module_names', {}).get('semantic', 'TemporalProtoSK')
    return 'TemporalProto'


def validate_model_protocol(model_args):
    """本版本仅允许编码后遮挡，不能静默切换旧检查点的协议。"""
    if model_args.get('mask_stage', 'after_encoder') != 'after_encoder':
        raise ValueError("本版本仅支持 after_encoder（先编码后遮挡），不支持前遮挡配置或检查点")
    temporal = model_args.get('temporal_module', 'transformer')
    if temporal not in ('transformer', 'local_global'):
        raise ValueError('temporal_module 必须为 transformer 或 local_global')
    if temporal == 'local_global':
        kernel = model_args.get('local_kernel_size', 3)
        if type(kernel) is not int or kernel < 1 or kernel % 2 != 1:
            raise ValueError('local_kernel_size 必须为正奇数')
    if type(model_args.get('auxiliary_classification', False)) is not bool:
        raise ValueError('auxiliary_classification 必须为布尔值')
    delayed_pool = model_args.get('eeg_eog_delayed_pool', False)
    if type(delayed_pool) is not bool:
        raise ValueError('eeg_eog_delayed_pool 必须为布尔值')
    if delayed_pool and model_args.get('dataset') == 'mhr':
        raise ValueError('EEG/EOG 延后池化仅用于含 EEG 和 EOG 的数据集')
    local_readout = model_args.get('local_readout', False)
    if type(local_readout) is not bool:
        raise ValueError('local_readout 必须为布尔值')
    if local_readout and model_args.get('architecture') != 'resnet_perceiver_student':
        raise ValueError('local_readout 仅用于 Perceiver 学生')
    if model_args.get("architecture") == "resnet_perceiver_teacher":
        if (model_args.get("apply_modality_mask", False) or model_args.get("compensation", False)
                or model_args.get("mode", "both") != "both"):
            raise ValueError("Perceiver 教师只训练完整多模态：mode=both，关闭掩码和补全")
    if model_args.get("architecture") in ("resnet_perceiver_student", BASELINE_ARCHITECTURE):
        if not model_args.get("apply_modality_mask", False) or model_args.get("mode", "both") != "both":
            raise ValueError("缺失分期模型使用mode=both及固定掩码")
    if model_args.get("architecture") == BASELINE_ARCHITECTURE:
        if model_args.get("compensation", False) or model_args.get("auxiliary_classification", False):
            raise ValueError("纯 CE 基线关闭特征补全和辅助分类")
    completion = model_args.get('completion')
    if model_args.get('compensation', False):
        from models.feature_completion import COMPLETION_VARIANT
        if not isinstance(completion, dict) or completion.get('variant') != COMPLETION_VARIANT:
            raise ValueError('当前补全器使用observed_epoch_shared_mlp_v1；旧Cross-Attention权重请使用其备份源码')
        if completion.get('detach_condition') is not True:
            raise ValueError('本版补全条件分支必须停止梯度')
        if type(completion.get('hidden_dim')) is not int or completion['hidden_dim'] < 1:
            raise ValueError('completion.hidden_dim必须为正整数')
        dropout = completion.get('dropout')
        if type(dropout) not in (int, float) or not 0 <= dropout < 1:
            raise ValueError('completion.dropout必须在[0,1)内')
    elif completion is not None:
        raise ValueError('completion配置需要启用model.compensation')


def validate_training_config(cfg):
    if cfg.get('selection_metric', 'macro_f1') != 'macro_f1':
        raise ValueError('本版本固定按验证集Macro-F1选模，不支持ACC配置或ACC实验续训')
    validate_model_protocol({**cfg.get("model", {}), "dataset": cfg.get("dataset")})
    distillation = cfg.get('distillation', {})
    if cfg.get('model', {}).get('architecture') == BASELINE_ARCHITECTURE:
        if cfg.get('missing') is None or distillation:
            raise ValueError("纯 CE 基线需要固定掩码配置，并独立于蒸馏训练")
    if distillation.get('module_names', DISTILLATION_MODULE_NAMES) != DISTILLATION_MODULE_NAMES:
        raise ValueError('本版本模块名称为FRD、CCD、DPD')
    reliability = distillation.get('teacher_reliability')
    if reliability is not None:
        if (not isinstance(reliability, dict)
                or reliability.get('variant') != TEACHER_RELIABILITY_VARIANT):
            raise ValueError('不支持的teacher_reliability协议')
        weight = reliability.get('wrong_weight')
        if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 < weight <= 1:
            raise ValueError('teacher_reliability.wrong_weight必须在(0,1]内')
        if (cfg['model'].get('architecture') != 'resnet_perceiver_student'
                or distillation.get('prediction_variant') != 'dkd_v1'
                or distillation.get('feature_variant') == PROTOTYPE_VARIANT
                or distillation.get('prediction_gate') is not None):
            raise ValueError('三级共享软权重使用原DKD和CAFD，不能叠加概率校正或批次开关')
    prediction_gate = distillation.get('prediction_gate')
    if distillation.get('prediction_gradient') is not None:
        raise ValueError('当前训练已恢复原版DPD。ErrorGrad权重可评估，续训请使用原实验代码')
    if prediction_gate is not None:
        if prediction_gate != SCKD_DKD_GATE:
            raise ValueError('不支持的distillation.prediction_gate')
        if (cfg['model'].get('architecture') != 'resnet_perceiver_student'
                or cfg['model'].get('temporal_module') != 'local_global'
                or distillation.get('prediction_variant') != 'dkd_v1'
                or distillation.get('training_views') != PAIRED_TRAINING_VIEWS):
            raise ValueError('SCKD-DKD需要原DKD、A/B配对训练和LocalGlobal学生')
    if cfg.get('distillation', {}).get('interaction_distillation'):
        raise ValueError('MID实验不能在当前版本切换目标续训；请使用当前配置新建实验')
    if (cfg.get('student_ema') or {}).get('enabled', False):
        raise ValueError('EMA已移除，旧EMA实验不能按普通学生续训；请使用当前配置新建实验')
    if cfg.get('model', {}).get('architecture', 'resnet_perceiver_teacher') not in SUPPORTED_ARCHITECTURES:
        raise ValueError('配置指定了不支持的模型架构')
    if (cfg.get('model', {}).get('architecture') == 'resnet_perceiver_teacher'
            and (cfg.get('missing') or {}).get('rate', 0) != 0):
        raise ValueError("完整模态教师的缺失率必须为0")
    if cfg.get('model', {}).get('auxiliary_classification', False):
        section = 'student_loss' if cfg['model']['architecture'] == 'resnet_perceiver_student' else 'teacher_loss'
        weight = cfg.get(section, {}).get('auxiliary_weight')
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
            raise ValueError(f'{section}.auxiliary_weight 必须为有限非负数')
    if 'lr_schedule' in cfg:
        settings = cfg['lr_schedule']
        if not isinstance(settings, dict) or settings.get('name') != 'warmup_cosine':
            raise ValueError('lr_schedule.name 必须为 warmup_cosine')
        if 'lr_milestones' in cfg or 'lr_step' in cfg:
            raise ValueError('预热余弦调度不能与阶梯调度同时配置')
        warmup, total = settings.get('warmup_epochs'), settings.get('total_epochs')
        if type(warmup) is not int or warmup < 2 or type(total) is not int or total <= warmup + 1:
            raise ValueError('预热至少2轮，学习率计划总轮数必须大于预热轮数+1')
        for key in ('start_lr', 'min_lr'):
            value = settings.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= cfg['learning_rate']:
                raise ValueError(f'lr_schedule.{key} 必须大于0且不超过峰值learning_rate')
    if cfg.get('model', {}).get('architecture') == 'resnet_perceiver_student':
        if cfg.get('missing') is None:
            raise ValueError("学生需要missing配置，完整输入实验也请显式设置rate=0")
        settings = cfg.get('distillation', {})
        completion = settings.get('feature_completion')
        if bool(cfg['model'].get('compensation', False)) != (completion is not None):
            raise ValueError('model.compensation与distillation.feature_completion必须同时启用')
        if completion is not None:
            if not isinstance(completion, dict) or completion.get('loss') not in ('smooth_l1', 'teacher_task_ce_v1'):
                raise ValueError('feature_completion.loss必须为smooth_l1或teacher_task_ce_v1')
            weight = completion.get('weight')
            if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
                raise ValueError('feature_completion.weight必须为有限非负数')
            if settings.get('modal_distillation'):
                raise ValueError('新特征补全替换MPCD，不能同时启用两种第一级损失')
        local = settings.get('local_response')
        if local is not None:
            from training.local_response import SUPPORTED_LOCAL_RESPONSE_VARIANTS
            if not isinstance(local, dict) or local.get('variant') not in SUPPORTED_LOCAL_RESPONSE_VARIANTS:
                raise ValueError('不支持的local_response协议')
            for key in ('weight', 'eps'):
                value = local.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'local_response.{key}必须为有限非负数')
            if local['eps'] <= 0:
                raise ValueError('local_response.eps必须大于0')
            if completion is not None or settings.get('modal_distillation'):
                raise ValueError('local_response替换原第一级，不能与补全或MPCD同时启用')
        modal = settings.get('modal_distillation')
        if modal is not None:
            from training.modal_distillation import MODAL_VARIANT
            if not isinstance(modal, dict) or modal.get('variant') != MODAL_VARIANT:
                raise ValueError('不支持的modal_distillation协议')
            for key in ('weight', 'margin'):
                value = modal.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'modal_distillation.{key}必须为有限非负数')
            if not 0 < modal['margin'] <= 2:
                raise ValueError('归一化特征的modal_distillation.margin必须在(0,2]内')
        if settings.get('training_views', 'single_mask_v1') not in ('single_mask_v1', PAIRED_TRAINING_VIEWS):
            raise ValueError('distillation.training_views 必须为 single_mask_v1 或 paired_mask_permutation_v1')
        variant = settings.get('prediction_variant', 'temperature_kl')
        if variant not in ('temperature_kl', 'dkd_v1', CORRECTED_DKD_VARIANT, TRANSPORT_VARIANT, TDPD_VARIANT, CDPD_VARIANT):
            raise ValueError('不支持的distillation.prediction_variant')
        modal_proto = settings.get('modal_prototype_distillation')
        if modal_proto is not None:
            from training.modal_distillation import MODAL_PROTOTYPE_VARIANT, MODAL_PROTOTYPE_SINKHORN
            if (not isinstance(modal_proto, dict)
                    or modal_proto.get('variant') not in (MODAL_PROTOTYPE_VARIANT, MODAL_PROTOTYPE_SINKHORN)):
                raise ValueError('不支持的modal_prototype_distillation协议')
            for key, minimum in (('weight', 0), ('temperature', 1e-8)):
                value = modal_proto.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
                    raise ValueError(f'modal_prototype_distillation.{key}必须有限且不小于{minimum}')
            if modal_proto['variant'] == MODAL_PROTOTYPE_SINKHORN:
                for key, minimum in (('cross_class_cost', 0.), ('sinkhorn_epsilon', 1e-8)):
                    value = modal_proto.get(key)
                    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
                        raise ValueError(f'modal_prototype_distillation.{key}必须有限且不小于{minimum}')
            count = modal_proto.get('prototypes_per_class')
            if type(count) is not int or count < 1:
                raise ValueError('modal_prototype_distillation.prototypes_per_class必须为正整数')
            class_weighted = modal_proto.get('class_weighted', False)
            if type(class_weighted) is not bool:
                raise ValueError('modal_prototype_distillation.class_weighted必须为布尔值')
            if class_weighted and modal_proto['weight'] > 0 and cfg.get('class_weights') != 'inverse_sqrt':
                raise ValueError('类别加权模态原型蒸馏需要class_weights=inverse_sqrt')
            if completion is not None or local is not None or modal is not None:
                raise ValueError('模态原型蒸馏不能与其他第一级蒸馏或补全同时启用')
            if variant not in ('dkd_v1', CORRECTED_DKD_VARIANT) or settings.get('feature_variant') == PROTOTYPE_VARIANT:
                raise ValueError('当前模态原型蒸馏与DKD和CAFD组合使用')
        temporal_proto = settings.get('temporal_prototype_distillation')
        if temporal_proto is not None:
            if (not isinstance(temporal_proto, dict)
                    or temporal_proto.get('variant') not in (TEMPORAL_PROTOTYPE_VARIANT, TEMPORAL_PROTOTYPE_SINKHORN)):
                raise ValueError('不支持的temporal_prototype_distillation协议')
            for key, minimum in (('weight', 0.), ('temperature', 1e-8)):
                value = temporal_proto.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
                    raise ValueError(f'temporal_prototype_distillation.{key}必须有限且不小于{minimum}')
            if temporal_proto['variant'] == TEMPORAL_PROTOTYPE_SINKHORN:
                for key, minimum in (('cross_class_cost', 0.), ('sinkhorn_epsilon', 1e-8)):
                    value = temporal_proto.get(key)
                    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
                        raise ValueError(f'temporal_prototype_distillation.{key}必须有限且不小于{minimum}')
            count = temporal_proto.get('prototypes_per_class')
            if type(count) is not int or count < 1:
                raise ValueError('temporal_prototype_distillation.prototypes_per_class必须为正整数')
            if any(section is not None for section in (completion, local, modal, modal_proto)):
                raise ValueError('时序原型蒸馏不能与其他额外特征监督同时配置')
            if variant not in ('dkd_v1', CORRECTED_DKD_VARIANT) or settings.get('feature_variant') == PROTOTYPE_VARIANT:
                raise ValueError('时序原型蒸馏与普通DKD和CAFD组合使用')
        if variant in ('dkd_v1', CORRECTED_DKD_VARIANT):
            for key in ('dkd_alpha', 'dkd_beta'):
                value = settings.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'distillation.{key} 必须为有限非负数')
        if variant in (TRANSPORT_VARIANT, TDPD_VARIANT):
            for key in ('dkd_alpha', 'transport_beta', 'geometry_temperature', 'sinkhorn_epsilon',
                        'sinkhorn_tolerance', 'transport_probability_floor'):
                value = settings.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'distillation.{key}必须为有限非负数')
            if min(settings['geometry_temperature'], settings['sinkhorn_epsilon'], settings['sinkhorn_tolerance']) <= 0:
                raise ValueError('几何温度、Sinkhorn正则与精度必须大于0')
            if not 0 < settings['transport_probability_floor'] < 1:
                raise ValueError('transport_probability_floor必须在(0,1)内')
            if type(settings.get('sinkhorn_iterations')) is not int or settings['sinkhorn_iterations'] < 1:
                raise ValueError('sinkhorn_iterations必须为正整数')
        if variant == CDPD_VARIANT:
            if settings.get('feature_variant') != PROTOTYPE_VARIANT:
                raise ValueError('CDPD的feature_variant必须使用PGFD固定融合原型配置')
            for key in ('target_weight', 'distribution_weight', 'sinkhorn_epsilon', 'sinkhorn_tolerance'):
                value = settings.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'distillation.{key}必须为有限非负数')
            if min(settings['sinkhorn_epsilon'], settings['sinkhorn_tolerance']) <= 0:
                raise ValueError('CDPD的Sinkhorn正则与精度必须大于0')
            if type(settings.get('sinkhorn_iterations')) is not int or settings['sinkhorn_iterations'] < 1:
                raise ValueError('sinkhorn_iterations必须为正整数')
        prototype = settings.get('feature_variant') == PROTOTYPE_VARIANT
        if settings.get('feature_variant') not in (None, PROTOTYPE_VARIANT, CAFD_VARIANT):
            raise ValueError('不支持的特征蒸馏 feature_variant')
        if not prototype and settings.get('cafd_variant') != CAFD_VARIANT:
            raise ValueError("当前学生使用 mse_relation_kl_v2 特征损失；旧CAFD学生请保留历史结果，使用新版学生配置开始新实验")
        # TDPD的预测距离表仍依赖时序后原型，与是否启用PGFD无关。
        if prototype or variant in (TRANSPORT_VARIANT, TDPD_VARIANT):
            if type(settings.get('prototypes_per_class')) is not int or settings['prototypes_per_class'] < 1:
                raise ValueError('prototypes_per_class 必须为正整数')
        if prototype:
            if settings.get('prototype_classification', False) or settings.get('prototype_classification_weight', 0.):
                raise ValueError('本版本已恢复仅原型KL；ProtoCE实验不能在此版本中续训切换目标')
            keys = ('prediction_weight', 'feature_weight', 'temperature', 'prototype_temperature')
        else:
            keys = ('prediction_weight', 'feature_weight', 'relation_weight', 'temperature', 'relation_temperature')
        for key in keys:
            value = settings.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"distillation.{key} 必须为有限非负数")
        feature_temperature = settings['prototype_temperature'] if prototype else settings['relation_temperature']
        if settings['temperature'] <= 0 or feature_temperature <= 0:
            raise ValueError("蒸馏温度必须大于0")
        if type(settings.get('initialize_from_teacher')) is not bool:
            raise ValueError("initialize_from_teacher 必须为布尔值")


def read_config(path):
    with project_path(path).open(encoding="utf-8") as f:
        cfg = rebase_project_paths(json.load(f))
    for key in ("data_dir", "output_dir", "permutation_path"):
        p = Path(cfg[key])
        if key != "output_dir" and p.parts[:1] == ("data",):
            p = data_root().joinpath(*p.parts[1:])
        cfg[key] = str(p if p.is_absolute() else ROOT / p)
    if cfg.get('distillation', {}).get('teacher_run'):
        p = Path(cfg['distillation']['teacher_run'])
        cfg['distillation']['teacher_run'] = str(p if p.is_absolute() else ROOT / p)
    for key in ("sequence_length", "batch_size", "epochs", "patience", "val_subjects"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} 必须是正整数")
    if "lr_milestones" in cfg:
        milestones = cfg["lr_milestones"]
        if (not isinstance(milestones, list) or not milestones
                or any(type(epoch) is not int or epoch < 1 for epoch in milestones)
                or milestones != sorted(set(milestones))):
            raise ValueError("lr_milestones 必须是递增且不重复的正整数列表")
    elif 'lr_schedule' not in cfg and (type(cfg.get("lr_step")) is not int or cfg["lr_step"] < 1):
        raise ValueError("lr_step 必须是正整数")
    if cfg["num_workers"] < 0 or cfg.get("cache_records", 39) < 1:
        raise ValueError("num_workers 必须非负，cache_records 必须为正")
    from data_loader.missing import validate_missing
    validate_missing(cfg.get("missing"))
    validate_training_config(cfg)
    return cfg

def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
