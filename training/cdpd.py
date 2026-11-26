"""CDPD：原TCKD + 按真实类别、可用模态分组的非目标预测分布蒸馏。

批次级分布匹配借鉴SinKD；本项目使用条件分组和去偏Sinkhorn散度，
不是HCKD原文DCD的精确复现。PGFD的融合原型库与本模块相互独立。
"""
import math

import torch
from torch.nn import functional as F


CDPD_METRICS = ('tckd_loss', 'conditional_distribution_loss', 'conditional_group_count',
                'conditional_singleton_fraction', 'transport_marginal_error',
                'transport_unconverged_fraction', 'transport_iterations')


def target_class_distillation(student_logits, teacher_logits, labels, temperature):
    """保持旧CGTD的目标/非目标二分类KL，数值与原TCKD逐位一致。"""
    student = student_logits.float() / temperature
    teacher = teacher_logits.detach().float() / temperature
    truth = F.one_hot(labels, student.shape[-1]).bool()
    student_other = student[~truth].reshape(len(labels), -1)
    teacher_other = teacher[~truth].reshape(len(labels), -1)
    student_binary = torch.stack((student[truth], torch.logsumexp(student_other, dim=-1)), dim=-1)
    teacher_binary = torch.stack((teacher[truth], torch.logsumexp(teacher_other, dim=-1)), dim=-1)
    return (F.kl_div(F.log_softmax(student_binary, dim=-1), F.log_softmax(teacher_binary, dim=-1),
                     reduction='batchmean', log_target=True) * temperature ** 2).clamp_min(0.)


def _squared_distance(left, right):
    # 直接作差避免近似相同概率向量的平方距离出现负数或对角舍入残差。
    return (left[:, None, :] - right[None, :, :]).square().sum(-1)


@torch.no_grad()
def _conditional_plans(costs, compatible, group_sizes, epsilon, max_iterations, tolerance):
    """同一批次的交叉/教师自项/学生自项，FP64 log域求解，不展开迭代计算图。

不同组之间的核固定为0。每个片段边缘质量为1/N，因此每组占n_g/N；
去偏后恰好等价于按n_g/N加权的组内Sinkhorn散度。组权重的熵常数抵消。
自项使用对称缩放；不使用旧类级求解器的大矩阵Newton分支。
"""
    count = costs.shape[-1]
    log_mass = -math.log(count)
    kernel = (-costs / epsilon).masked_fill(~compatible[None], -torch.inf)
    u = costs.new_zeros((3, count))
    v = u.clone()
    # 按条件分布的边缘质量核对精度，避免大批次掩盖小组的相对误差。
    conditional_scale = count / group_sizes.to(costs.dtype)
    for step in range(1, max_iterations + 1):
        cross_u = log_mass - torch.logsumexp(kernel[:1] + v[:1, None, :], dim=-1)
        cross_v = log_mass - torch.logsumexp(kernel[:1] + cross_u[:, :, None], dim=-2)
        shift = cross_u.mean(-1, keepdim=True)
        cross_u, cross_v = cross_u - shift, cross_v + shift
        self_u = .5 * (u[1:] + log_mass
                         - torch.logsumexp(kernel[1:] + u[1:, None, :], dim=-1))
        u = torch.cat((cross_u, self_u))
        v = torch.cat((cross_v, self_u))
        if step % 10 == 0 or step == max_iterations:
            log_plan = u[:, :, None] + v[:, None, :] + kernel
            plan = log_plan.exp()
            errors = torch.maximum((plan.sum(-1) - 1. / count).abs(),
                                   (plan.sum(-2) - 1. / count).abs()) * conditional_scale
            if bool((errors <= tolerance).all()):
                break
    if bool((errors > max(1e-4, tolerance * 10)).any()):
        raise FloatingPointError('CDPD条件Sinkhorn未收敛，最大组内边缘误差='
                                 f'{float(errors.max()):.3g}')
    # 禁止组间匹配的位置为0质量，显式避开0*(-inf)。
    entropy = (plan * (log_plan.masked_fill(~compatible[None], 0.) - 1.)).sum((-1, -2))
    values = (plan * costs).sum((-1, -2)) + epsilon * entropy
    return values, plan, errors.amax(0), step


def conditional_sinkhorn_divergence(teacher_points, student_points, groups, epsilon=.2,
                                    max_iterations=1000, tolerance=1e-6):
    """同条件的预测点集去偏匹配；只向学生点坐标反传，边缘质量始终均匀。

与旧CGTD的固定类别代价不同，这里的代价依赖学生预测。通过最优计划
构造包络梯度dOT/dC=plan，学生自项的两个坐标端均参与梯度。
"""
    count = len(student_points)
    zero = student_points.sum() * 0.
    if not count:
        return zero, dict(error=zero.detach(), unconverged=zero.detach(), steps=0,
                          group_count=0, singleton_fraction=zero.detach())
    teacher = teacher_points.detach().double()
    student = student_points.double()
    _, inverse, sizes = torch.unique(groups.detach(), dim=0, return_inverse=True, return_counts=True)
    group_sizes = sizes[inverse]
    diagnostics = dict(group_count=len(sizes), singleton_fraction=(group_sizes == 1).double().mean())
    if len(sizes) == count:
        # 每个组只有一个点：S=平方欧氏距离；这些片段照常参与监督。
        value = (teacher - student).square().sum(-1).mean()
        return value.to(student_points.dtype), dict(error=zero.detach(), unconverged=zero.detach(),
                                                     steps=0, **diagnostics)
    compatible = inverse[:, None] == inverse[None, :]
    costs = torch.stack((_squared_distance(teacher, student),
                         _squared_distance(teacher, teacher), _squared_distance(student, student)))
    values, plan, errors, steps = _conditional_plans(
        costs.detach(), compatible, group_sizes, epsilon, max_iterations, tolerance)
    raw = values[0] - .5 * values[1] - .5 * values[2]
    if bool(raw < -1e-5):
        raise FloatingPointError(f'CDPD散度出现明显负值: {float(raw):.3g}')
    coefficients = costs.new_tensor([1., -.5, -.5])[:, None, None]
    gradient = ((costs - costs.detach()) * plan * coefficients).sum()
    identical = (teacher == student.detach()).all()
    value = (raw.clamp_min(0.) + gradient).masked_fill(identical, 0.)
    return value.to(student_points.dtype), dict(error=errors.max(),
        unconverged=(errors > tolerance).double().mean(), steps=steps, **diagnostics)


def cdpd_distillation(student_logits, teacher_logits, labels, available, settings):
    """每个视图独立分组；分布项按有效片段数加权，不额外添加NCKD或全类别KL。"""
    zero = student_logits.sum() * 0.
    if not len(labels):
        return zero, {key: zero for key in CDPD_METRICS}
    temperature = settings['temperature']
    tckd = target_class_distillation(student_logits, teacher_logits, labels, temperature)
    truth = F.one_hot(labels, student_logits.shape[-1]).bool()
    teacher = (teacher_logits.detach().float() / temperature)[~truth].reshape(len(labels), -1)
    student = (student_logits.float() / temperature)[~truth].reshape(len(labels), -1)
    # 同一真实类别确保非目标坐标一致；同一可用模态组合确保观测条件一致。
    groups = torch.cat((labels[:, None], available.detach().long()), dim=-1)
    distribution, info = conditional_sinkhorn_divergence(
        teacher.double().softmax(-1), student.double().softmax(-1), groups,
        settings['sinkhorn_epsilon'], settings['sinkhorn_iterations'], settings['sinkhorn_tolerance'])
    distribution = distribution.float() * temperature ** 2
    loss = settings['target_weight'] * tckd + settings['distribution_weight'] * distribution
    return loss, dict(tckd_loss=tckd, conditional_distribution_loss=distribution,
        conditional_group_count=tckd.new_tensor(float(info['group_count'])),
        conditional_singleton_fraction=info['singleton_fraction'].float(),
        transport_marginal_error=info['error'].float(),
        transport_unconverged_fraction=info['unconverged'].float(),
        transport_iterations=tckd.new_tensor(float(info['steps'])))
