"""创建完整Perceiver教师或缺失模态蒸馏学生。"""
from .hierasleep import HieraSleep
from utils.config import SUPPORTED_ARCHITECTURES


def build_model(model_args):
    architecture = model_args.get("architecture", "resnet_perceiver_teacher")
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError('不支持的模型架构')
    return HieraSleep(**model_args)
