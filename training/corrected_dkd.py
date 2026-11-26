"""完整教师的概率校正及按教师对错分组的训练诊断，不更新教师。"""
import torch
from torch.nn import functional as F


def group_mean(values, selected):
    return values[selected].sum() / selected.sum().clamp_min(1)


@torch.no_grad()
def prepare_corrected_target(teacher_logits, labels, temperature):
    """在温度概率空间校正真实类与原错误类，其他类别概率保持不变。

    用等价log运算避免softmax下溢；返回T*log(q)，供原DKD仅除一次温度。
    正确行保留原始logits，确保这些片段的DKD值和梯度与旧版相同。
    校正保证真实类超过原错误类，但不保证超过所有其他类别，单独记录残留错误。
    """
    original = teacher_logits.detach().float()
    log_probability = F.log_softmax(original / temperature, dim=-1)
    prediction = original.argmax(-1)
    wrong = prediction != labels
    rows = torch.arange(len(labels), device=labels.device)
    selected = rows[wrong]
    truth, mistaken = labels[wrong], prediction[wrong]
    log_y, log_k = log_probability[selected, truth], log_probability[selected, mistaken]
    log_mass = torch.logaddexp(log_y, log_k)
    log_denominator = F.softplus(log_mass)  # log(1 + p_y + p_k)
    corrected_log = log_probability.clone()
    corrected_log[selected, truth] = log_mass + F.softplus(log_y) - log_denominator
    corrected_log[selected, mistaken] = log_mass + log_k - log_denominator
    logits = original.clone()
    logits[wrong] = temperature * corrected_log[wrong]
    still_wrong = wrong & (logits.argmax(-1) != labels)
    before = log_probability[rows, labels].exp()
    after = corrected_log[rows, labels].exp()
    metrics = dict(correction_count=wrong.new_tensor(len(labels), dtype=torch.long),
                   correction_correct_count=(~wrong).sum(), correction_wrong_count=wrong.sum(),
                   correction_still_wrong_count=still_wrong.sum(),
                   correction_wrong_gt_prob_before=group_mean(before, wrong),
                   correction_wrong_gt_prob_after=group_mean(after, wrong),
                   correction_wrong_gt_prob_gain=group_mean(after-before, wrong))
    for category in range(original.shape[-1]):
        member = labels == category
        metrics[f'correction_class_{category}_count'] = member.sum()
        metrics[f'correction_class_{category}_wrong_count'] = (member & wrong).sum()
        metrics[f'correction_class_{category}_still_wrong_count'] = (member & still_wrong).sum()
    return dict(logits=logits, wrong=wrong, metrics=metrics)


@torch.no_grad()
def feature_group_diagnostics(target, cafd_rows=None, prototype_rows=None, prototype_scope=None):
    """保持原CAFD全批次参照；只把逐片段损失按教师对错分组，不改变反传。"""
    wrong, metrics = target['wrong'], {}
    for name, group in (('correct', ~wrong), ('wrong', wrong)):
        prefix = f'correction_{name}_'
        if cafd_rows is not None:
            metrics[prefix+'cafd'] = group_mean(cafd_rows.detach(), group)
        selected = group if prototype_scope is None else group[prototype_scope]
        if prototype_rows is None:
            metrics[prefix+'sk_count'] = group.new_zeros((), dtype=torch.long)
            metrics[prefix+'sk'] = target['logits'].new_zeros(())
        else:
            metrics[prefix+'sk_count'] = selected.sum()
            metrics[prefix+'sk'] = group_mean(prototype_rows.detach(), selected)
    return metrics


CORRECTION_MEANS = {
    'correction_wrong_gt_prob_before': 'correction_wrong_count',
    'correction_wrong_gt_prob_after': 'correction_wrong_count',
    'correction_wrong_gt_prob_gain': 'correction_wrong_count',
}
for _group in ('correct', 'wrong'):
    for _term in ('student_ce', 'student_accuracy', 'dkd', 'cafd', 'sk'):
        CORRECTION_MEANS[f'correction_{_group}_{_term}'] = (
            f'correction_{_group}_sk_count' if _term == 'sk' else f'correction_{_group}_count')


def accumulate_correction_metrics(state, terms):
    """各组用自身实际片段数累计，不能把稀少的错误组按整批片段数加权。"""
    for key, value in terms.items():
        if key.startswith('correction_') and key.endswith('_count'):
            state[key] = state.get(key, 0.) + int(value)
    for key, denominator in CORRECTION_MEANS.items():
        if key in terms:
            state[key] = state.get(key, 0.) + float(terms[key].detach()) * int(terms[denominator])


def correction_epoch_metrics(states):
    views = []
    for state in states:
        result = {key: value for key, value in state.items() if key.endswith('_count')}
        for key, denominator in CORRECTION_MEANS.items():
            if key in state:
                count = state.get(denominator, 0.)
                result[key] = state[key]/count if count else 0.
        result['correction_teacher_error_rate'] = (
            state.get('correction_wrong_count', 0.)/max(state.get('correction_count', 0.), 1.))
        result['correction_remaining_error_rate'] = (
            state.get('correction_still_wrong_count', 0.)/max(state.get('correction_wrong_count', 0.), 1.))
        views.append(result)
    # A/B共用完整教师，因此主计数是一遍训练集的片段数，不把两视图重复相加。
    metrics = {key: sum(view[key] for view in views)/len(views) for key in views[0]}
    if len(views) == 2:
        for prefix, view in zip(('factual', 'paired'), views):
            metrics.update({f'{prefix}_{key}': value for key, value in view.items()})
    metrics['correction_aggregation'] = 'per_view_group_valid_epoch_counts_v1'
    return metrics
