"""固定教师的缺失模态特征监督；按视图、模态和真实缺失数汇总日志。"""
import torch
from torch.nn import functional as F


def completion_enabled(settings):
    return 'feature_completion' in (settings or {})


def reconstruction_loss(student, teacher, valid):
    prediction = student['completion_predictions'].float()
    target = teacher['modal_features'].detach().float()
    missing = valid[..., None] & ~student['available']
    zero = prediction[missing].sum() * 0.
    values, terms = [], {}
    for column in range(prediction.shape[2]):
        selected = missing[..., column]
        count = int(selected.sum())
        loss = mse = cosine = zero
        if count:
            generated, real = prediction[:, :, column][selected], target[:, :, column][selected]
            loss = F.smooth_l1_loss(generated, real)
            mse = (generated - real).square().mean()
            cosine = F.cosine_similarity(generated, real, dim=-1, eps=1e-8).mean()
            values.append(loss)
        terms.update({f'completion_m{column}_loss': loss,
                      f'completion_m{column}_mse': mse,
                      f'completion_m{column}_cosine': cosine,
                      f'completion_m{column}_count': zero.detach().new_tensor(count)})
    loss = torch.stack(values).mean() if values else zero
    terms['completion_loss'] = loss
    return loss, terms


def accumulate_completion_metrics(state, terms, modalities):
    for column in range(modalities):
        prefix = f'completion_m{column}_'
        count = float(terms[prefix + 'count'].detach())
        row = state.setdefault(column, dict(count=0., loss=0., mse=0., cosine=0.))
        row['count'] += count
        for key in ('loss', 'mse', 'cosine'):
            row[key] += float(terms[prefix + key].detach()) * count


def completion_epoch_metrics(states, weight):
    result, views = {}, []
    for index, state in enumerate(states):
        prefix = ('factual_' if index == 0 else 'paired_') if len(states) == 2 else ''
        rows = []
        for column, row in state.items():
            values = {key: row[key] / row['count'] if row['count'] else 0.
                      for key in ('loss', 'mse', 'cosine')}
            values['count'] = row['count']
            result.update({f'{prefix}completion_m{column}_{key}': value for key, value in values.items()})
            if row['count']:
                rows.append(values)
        view = {f'completion_{key}': sum(row[key] for row in rows) / max(len(rows), 1)
                for key in ('loss', 'mse', 'cosine')}
        view['completion_count'] = sum(row['count'] for row in state.values())
        result.update({prefix + key: value for key, value in view.items()})
        views.append(view)
    for key in views[0]:
        total = sum(view[key] for view in views)
        result[key] = total if key == 'completion_count' else total / len(views)
    # 逐模态诊断合并A/B的真实监督数；总损失仍保持先模态、后视图平均。
    for column in states[0]:
        count = sum(state[column]['count'] for state in states)
        result[f'completion_m{column}_count'] = count
        for key in ('loss', 'mse', 'cosine'):
            result[f'completion_m{column}_{key}'] = (
                sum(state[column][key] for state in states) / count if count else 0.)
    result['weighted_completion_loss'] = weight * result['completion_loss']
    return result
