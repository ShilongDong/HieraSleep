"""从同一次学生前向计算LocalGlobal上的CE与DKD梯度相似度。"""
import math

import torch
from torch.nn import functional as F


def local_global_gradient_cosine(classification_loss, prediction_loss, parameters):
    """只读取一阶梯度，不写入参数的.grad，保留计算图供正式反传。"""
    ce = torch.autograd.grad(classification_loss, parameters, retain_graph=True)
    dkd = torch.autograd.grad(prediction_loss, parameters, retain_graph=True)
    ce_vector = torch.cat([gradient.reshape(-1).float() for gradient in ce])
    dkd_vector = torch.cat([gradient.reshape(-1).float() for gradient in dkd])
    # 零向量得到0，按非负规则保留DKD；此时没有测到相反的方向。
    cosine = float(F.cosine_similarity(ce_vector, dkd_vector, dim=0))
    if not math.isfinite(cosine):
        raise FloatingPointError('SCKD检测到非有限的LocalGlobal梯度相似度')
    return cosine
