"""历史TeacherSoft检查点的权重兼容；当前默认训练使用固定蒸馏权重。"""
import torch


@torch.no_grad()
def teacher_reliability_weights(teacher_logits, labels, wrong_weight):
    """输入仅包含有效片段；A/B共享结果，正确为1，错误保留配置的最低权重。"""
    wrong = teacher_logits.detach().argmax(-1) != labels
    return torch.where(wrong, float(wrong_weight), 1.).float()
