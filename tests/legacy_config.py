"""历史算法回归测试显式恢复旧配置，避免依赖当前新实验默认值。"""
from utils.config import read_config


def read_legacy_student_config(path):
    cfg = read_config(path)
    if cfg.get('model', {}).get('architecture') == 'resnet_perceiver_student':
        cfg['distillation'].pop('teacher_reliability', None)
        cfg['distillation'].pop('module_names', None)
        cfg['distillation']['prediction_variant'] = 'dkd_v1'
        cfg['model'].pop('local_readout', None)
        cfg['model']['compensation'] = False
        cfg['model'].pop('completion', None)
        cfg['distillation'].pop('feature_completion', None)
        cfg['distillation'].pop('local_response', None)
        cfg['distillation'].pop('modal_prototype_distillation', None)
        cfg['distillation'].pop('temporal_prototype_distillation', None)
    return cfg


def read_historical_mpcd_config(path):
    from training.modal_distillation import MODAL_VARIANT
    cfg = read_legacy_student_config(path)
    cfg['distillation']['modal_distillation'] = dict(variant=MODAL_VARIANT, weight=.1, margin=1.)
    return cfg
