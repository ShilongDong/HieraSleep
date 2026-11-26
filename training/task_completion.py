"""固定教师下游网络判断补全结果；教师参数冻结，保留对生成输入的梯度。"""
import torch
from torch.nn import functional as F


TASK_COMPLETION_LOSS = 'teacher_task_ce_v1'


def task_completion_enabled(settings):
    return (settings or {}).get('feature_completion', {}).get('loss') == TASK_COMPLETION_LOSS


def teacher_task_loss(student, target, valid, labels, teacher_model, class_weights=None):
    prediction = student['completion_predictions']
    missing = valid[..., None] & ~student['available']
    selected = missing.any(-1)
    zero = prediction[missing].sum() * 0.
    count = int(selected.sum())
    if not count:
        return zero, dict(completion_task_ce=zero, completion_task_weight_sum=zero.detach(),
                          completion_task_count=zero.detach(), completion_task_correct=zero.detach())
    if labels is None or teacher_model is None:
        raise ValueError('任务补全需要真实标签和固定完整教师')
    if teacher_model.training or any(p.requires_grad for p in teacher_model.parameters()):
        raise ValueError('任务补全要求教师eval且全部参数冻结')
    # 缺失处的真实教师特征不进入判断路径；填充也完全排除。
    mixed = torch.where(missing[..., None], prediction, target['modal_features'].detach())
    mixed = mixed.masked_fill(~valid[..., None, None], 0.)
    # 不能在这里使用no_grad：梯度必须穿过固定融合/时序/分类模块返回生成器。
    fused = teacher_model.fuse_modalities(mixed, valid)
    logits = teacher_model.classify_features(fused, valid)[selected].float()
    y = labels[selected]
    loss = F.cross_entropy(logits, y, weight=class_weights)
    denominator = class_weights[y].sum() if class_weights is not None else zero.detach().new_tensor(count)
    return loss, dict(completion_task_ce=loss, completion_task_weight_sum=denominator.detach(),
                      completion_task_count=zero.detach().new_tensor(count),
                      completion_task_correct=(logits.detach().argmax(-1) == y).sum())


def accumulate_task_metrics(state, terms):
    denominator = float(terms['completion_task_weight_sum'].detach())
    state['weighted_sum'] = state.get('weighted_sum', 0.) + float(terms['completion_task_ce'].detach()) * denominator
    for key in ('weight_sum', 'count', 'correct'):
        state[key] = state.get(key, 0.) + float(terms[f'completion_task_{key}'].detach())


def task_epoch_metrics(states, weight):
    result, losses = {}, []
    for index, state in enumerate(states):
        prefix = ('factual_' if index == 0 else 'paired_') if len(states) == 2 else ''
        loss = state['weighted_sum'] / state['weight_sum'] if state['weight_sum'] else 0.
        losses.append(loss)
        result.update({prefix+'completion_task_ce': loss,
                       prefix+'completion_task_accuracy': state['correct']/state['count'] if state['count'] else 0.,
                       prefix+'completion_task_count': state['count'],
                       prefix+'completion_task_weight_sum': state['weight_sum']})
    result['completion_task_ce'] = sum(losses)/len(losses)
    result['completion_loss'] = result['completion_task_ce']
    result['completion_task_count'] = sum(state['count'] for state in states)
    result['completion_task_weight_sum'] = sum(state['weight_sum'] for state in states)
    result['completion_task_accuracy'] = (sum(state['correct'] for state in states) / result['completion_task_count']
                                          if result['completion_task_count'] else 0.)
    result['weighted_completion_loss'] = weight * result['completion_task_ce']
    result['completion_objective'] = TASK_COMPLETION_LOSS
    return result


def reconstruction_diagnostics(metrics):
    """重建只作诊断，使用明确字段名，避免将SmoothL1误加到训练总损失。"""
    result = {}
    for key, value in metrics.items():
        if key == 'weighted_completion_loss':
            continue
        if key.endswith('_loss'):
            key = key[:-5] + '_smooth_l1'
        result[key] = value
    return result
