"""完整教师任务梯度引导的模态内局部响应蒸馏，仅用于训练。

在编码器的位置编码入口读取CNN token；不改变模型参数、正常前向或检查点结构。
新协议使用窗口内有效片段的中心化真实类logit之和，不是逐片段独立归因。
"""
from contextlib import contextmanager

import torch
from torch.nn import functional as F


LEGACY_LOCAL_RESPONSE_VARIANT = 'teacher_task_weighted_local_energy_v1'
LOCAL_RESPONSE_VARIANT = 'teacher_centered_logit_weighted_local_energy_v2'
SUPPORTED_LOCAL_RESPONSE_VARIANTS = (LEGACY_LOCAL_RESPONSE_VARIANT, LOCAL_RESPONSE_VARIANT)


def local_score_name(settings):
    variant = (settings or {}).get('local_response', {}).get('variant')
    return ('sum_centered_true_class_logits_over_valid_window_epochs' if variant == LOCAL_RESPONSE_VARIANT
            else 'sum_true_class_logits_over_valid_window_epochs')


def local_response_enabled(settings):
    section = (settings or {}).get('local_response')
    return bool(section and section.get('weight', 0.) > 0)


@contextmanager
def capture_local_tokens(model, teacher=False):
    """捕获[N有效片段,L,D]的真实CNN输出；教师仅从这个边界建立梯度图。"""
    captured, handles = {}, []

    def hook(key):
        def capture(module, inputs):
            tokens = inputs[0]
            if teacher:
                tokens = tokens.detach().requires_grad_(True)
            captured[key] = tokens
            return (tokens, *inputs[1:])
        return capture

    try:
        for key, encoder in model.encoders.items():
            handles.append(encoder.position.register_forward_pre_hook(hook(key)))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def _detach(value):
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, dict):
        return {key: _detach(item) for key, item in value.items()}
    return value


def weighted_energy(tokens, weights):
    """按教师通道重要性汇总局部能量，保留L个位置；计算统一使用float32。"""
    return (tokens.float().square() * weights.detach()[:, None, :]).sum(-1)


def teacher_response_targets(teacher, signals, lengths, labels, eps=1e-8,
                             variant=LOCAL_RESPONSE_VARIANT, **options):
    """教师eval且冻结；一次完整前向和一次激活梯度，返回全部停止梯度的目标。

    v2先减去所有类别logit的均值，排除随输入变化的类别公共偏移；返回的教师
    logits保持原值，CAFD与DKD不受影响。v1仅用于旧检查点按原算法续训。
    通道重要性=局部位置上任务梯度绝对值的均值。先按样本最大权重缩放，
    再计算加权能量与L2归一化；权重或响应过小时排除监督。
    autograd.grad不写入任何教师参数.grad；释放教师下游计算图后再训练学生。
    """
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError('局部响应蒸馏需要eval且全部参数冻结的完整教师')
    valid = labels != -100
    with torch.enable_grad(), capture_local_tokens(teacher, teacher=True) as local:
        details = teacher(signals, lengths=lengths, return_details=True, **options)
        logits = details['logits'][valid].float()
        true_class_scores = logits.gather(1, labels[valid].unsqueeze(-1)).squeeze(-1)
        if variant == LOCAL_RESPONSE_VARIANT:
            # 均值必须保留梯度；detach会使公共偏移在反向时重新出现。
            scores = (true_class_scores - logits.mean(dim=-1)).sum()
        elif variant == LEGACY_LOCAL_RESPONSE_VARIANT:
            scores = true_class_scores.sum()
        else:
            raise ValueError(f'不支持的local_response协议: {variant}')
        gradients = torch.autograd.grad(scores, tuple(local.values()), create_graph=False)
    targets = {}
    with torch.no_grad():
        for (key, tokens), gradient in zip(local.items(), gradients):
            weights = gradient.float().abs().mean(dim=1)
            scale = weights.amax(-1, keepdim=True)
            weights = weights / scale.clamp_min(eps)
            energy = weighted_energy(tokens, weights)
            norm = energy.norm(dim=-1)
            if not torch.isfinite(weights).all() or not torch.isfinite(energy).all():
                raise FloatingPointError(f'教师局部响应非有限: {key}')
            usable = (scale[:, 0] > eps) & (norm > eps)
            targets[key] = dict(weights=weights.detach(),
                                response=F.normalize(energy, dim=-1, eps=eps).detach(),
                                usable=usable.detach())
    return _detach(details), targets


def local_response_loss(local, targets, available, valid, eps=1e-8):
    """先在每个可用模态内平均，再等权平均有监督的模态；完整样本也参与。

    可用性在索引时排除，缺失/填充位置不进入能量计算。共享一次学生编码的
    A/B可复用local与targets；各视图仍使用各自掩码和归一化分母。
    """
    zero = next(iter(local.values())).reshape(-1)[:0].sum()
    losses, terms = [], {}
    for column, (key, tokens) in enumerate(local.items()):
        target = targets[key]
        observed = available[..., column][valid].bool()
        selected = observed & target['usable']
        count, observed_count = selected.sum(), observed.sum()
        if selected.any():
            energy = weighted_energy(tokens[selected], target['weights'][selected])
            response = F.normalize(energy, dim=-1, eps=eps)
            per_epoch = (response - target['response'][selected].detach()).square().sum(-1)
            loss = per_epoch.mean()
            losses.append(loss)
        else:
            loss = zero
        terms[column] = dict(loss=loss, count=count.detach(), observed_count=observed_count.detach())
    return (torch.stack(losses).mean() if losses else zero), terms


def accumulate_local_metrics(state, terms):
    """只按本视图、本模态实际参与监督的片段数累计。"""
    for column, terms_m in terms.items():
        row = state.setdefault(column, dict(weighted_sum=0., count=0., observed_count=0.))
        count = float(terms_m['count'])
        row['weighted_sum'] += float(terms_m['loss'].detach()) * count
        row['count'] += count
        row['observed_count'] += float(terms_m['observed_count'])


def local_epoch_metrics(states, weight):
    result, view_losses = {}, []
    for index, state in enumerate(states):
        prefix = ('factual_' if index == 0 else 'paired_') if len(states) == 2 else ''
        modal_losses = []
        for column, row in state.items():
            loss = row['weighted_sum'] / row['count'] if row['count'] else 0.
            if row['count']:
                modal_losses.append(loss)
            result.update({f'{prefix}local_m{column}_loss': loss,
                           f'{prefix}local_m{column}_count': row['count'],
                           f'{prefix}local_m{column}_observed_count': row['observed_count'],
                           f'{prefix}local_m{column}_teacher_skipped': row['observed_count']-row['count']})
        view_loss = sum(modal_losses) / max(len(modal_losses), 1)
        result[prefix+'local_response_loss'] = view_loss
        view_losses.append(view_loss)
    result['local_response_loss'] = sum(view_losses)/len(view_losses)
    result['weighted_local_response_loss'] = weight*result['local_response_loss']
    for column in states[0]:
        rows = [state[column] for state in states]
        count = sum(row['count'] for row in rows)
        observed_count = sum(row['observed_count'] for row in rows)
        result.update({f'local_m{column}_loss': sum(row['weighted_sum'] for row in rows)/count if count else 0.,
                       f'local_m{column}_count': count,
                       f'local_m{column}_observed_count': observed_count,
                       f'local_m{column}_teacher_skipped': observed_count-count})
    result['local_response_count'] = sum(row['count'] for state in states for row in state.values())
    result['local_response_observed_count'] = sum(row['observed_count'] for state in states for row in state.values())
    result['local_response_teacher_skipped'] = result['local_response_observed_count']-result['local_response_count']
    return result
