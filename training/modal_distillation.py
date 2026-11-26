"""融合前的模态蒸馏，只使用当前可用的学生查询。"""
import torch
from torch.nn import functional as F


MODAL_VARIANT = 'observed_same_modality_pair_contrast_v1'
MODAL_PROTOTYPE_VARIANT = 'observed_modal_prototype_kl_v1'
MODAL_PROTOTYPE_SINKHORN = 'observed_modal_prototype_sinkhorn_v1'


def modal_enabled(settings):
    section = (settings or {}).get('modal_distillation')
    return bool(section and section.get('weight', 0.) > 0)


def modal_prototype_enabled(settings):
    section = (settings or {}).get('modal_prototype_distillation')
    return bool(section and section.get('weight', 0.) > 0)


def modal_prototype_name(settings):
    if not modal_prototype_enabled(settings):
        return ''
    section = settings['modal_prototype_distillation']
    name = 'CWModalProto' if section.get('class_weighted') else 'ModalProto'
    if section.get('variant') == MODAL_PROTOTYPE_SINKHORN:
        name += 'SK'
    weight = section['weight']
    if weight != 0.1:
        name += 'W' + f'{weight:g}'.replace('.', 'p')
    return name


@torch.no_grad()
def modal_prototype_costs(prototypes, cross_class_cost):
    """按模态建立固定代价，归一化原型距离后提高跨类搬运成本。"""
    _, classes, per_class, _ = prototypes.shape
    centers = F.normalize(prototypes.detach().float().flatten(1, 2), dim=-1)
    costs = (centers[:, :, None] - centers[:, None, :]).square().sum(-1)
    n = centers.shape[1]
    scale = costs.sum(dim=(-1, -2), keepdim=True) / (n * (n - 1))
    class_ids = torch.arange(classes, device=centers.device).repeat_interleave(per_class)
    cross_class = class_ids[:, None] != class_ids[None, :]
    return costs / scale.clamp_min(1e-6) + cross_class_cost * cross_class


def modal_prototype_distillation(student, teacher, available, valid, labels, bank, temperature, class_weights=None,
                               *, sinkhorn_epsilon=None):
    """在同一模态原型库中对齐师生的软关系分布，再平均有观测的模态。"""
    from .prototypes import prototype_relation_loss

    prototypes = bank['prototypes']
    modalities, classes, per_class, width = prototypes.shape
    class_ids = torch.arange(classes, device=student.device).repeat_interleave(per_class)
    observed = valid[..., None] & available
    zero = student[observed].float().sum() * 0.
    if class_weights is not None:
        class_weights = class_weights.detach().to(student.device, dtype=torch.float32)
    values, terms = [], {}
    for column in range(modalities):
        selected = observed[..., column]
        count = int(selected.sum())
        loss = teacher_mass = student_mass = zero
        selected_labels = labels[selected]
        if count:
            reference = dict(prototypes=prototypes[column].reshape(-1, width), class_ids=class_ids)
            cost = bank['prototype_costs'][column] if sinkhorn_epsilon is not None else None
            loss, diagnostics = prototype_relation_loss(
                student[..., column, :][selected], teacher[..., column, :][selected],
                selected_labels, reference, temperature, class_weights, cost=cost, sinkhorn_epsilon=sinkhorn_epsilon)
            teacher_mass = diagnostics['prototype_teacher_class_mass']
            student_mass = diagnostics['prototype_student_class_mass']
            values.append(loss)
        prefix = f'modal_proto_m{column}_'
        terms.update({prefix+'count': zero.detach().new_tensor(count), prefix+'loss': loss,
                      prefix+'teacher_class_mass': teacher_mass, prefix+'student_class_mass': student_mass})
        if class_weights is not None:
            terms[prefix+'weight_sum'] = class_weights[selected_labels].sum()
    return torch.stack(values).mean() if values else zero, terms


def accumulate_modal_prototype_metrics(state, terms, modalities):
    for column in range(modalities):
        prefix = f'modal_proto_m{column}_'
        row = state.setdefault(column, dict(count=0, weight_sum=0., loss=0., teacher_class_mass=0., student_class_mass=0.))
        count = int(terms[prefix+'count'].detach())
        weight_sum = float(terms[prefix+'weight_sum']) if prefix+'weight_sum' in terms else count
        row['count'] += count
        row['weight_sum'] += weight_sum
        for key in ('loss', 'teacher_class_mass', 'student_class_mass'):
            row[key] += float(terms[prefix+key].detach()) * weight_sum


def modal_prototype_epoch_metrics(states, weight):
    result, views = {}, []
    for index, state in enumerate(states):
        prefix = ('factual_' if index == 0 else 'paired_') if len(states) == 2 else ''
        losses = []
        for column, row in state.items():
            key_prefix = f'{prefix}modal_proto_m{column}_'
            result[key_prefix+'count'] = row['count']
            weight_sum = row['weight_sum']
            for key in ('loss', 'teacher_class_mass', 'student_class_mass'):
                result[key_prefix+key] = row[key] / weight_sum if weight_sum else 0.
            if weight_sum:
                losses.append(result[key_prefix+'loss'])
        loss = sum(losses) / max(len(losses), 1)
        result[prefix+'modal_proto_loss'] = loss
        views.append(loss)
    result['modal_proto_loss'] = sum(views) / len(views)
    result['weighted_modal_proto_loss'] = weight * result['modal_proto_loss']
    return result


def modal_pair_contrast(student, teacher, available, valid, labels, margin, chunk_size=256):
    """同模态同片段拉近；同模态异类别在间隔内推远，同类异片段不作负样本。

    教师参照为本批全部有效片段（完整教师）；学生仅取本视图可用节点。
    每查询分别平均异类负样本，再平均查询，最后等权平均有查询的模态。
    分块计算距离，避免保存[N,N,D]广播张量；不引入投影头或新参数。
    """
    zero = student[valid[..., None] & available].float().sum() * 0.
    teacher = teacher.detach()
    reference_labels = labels[valid]
    losses, positives, negatives, active_fractions = [], [], [], []
    terms = {}
    for column in range(student.shape[-2]):
        selected = valid & available[..., column]
        count = int(selected.sum())
        positive = negative = active = zero
        pair_count = 0
        if count:
            queries = F.normalize(student[:, :, column][selected].float(), dim=-1, eps=1e-8)
            corresponding = F.normalize(teacher[:, :, column][selected].float(), dim=-1, eps=1e-8)
            reference = F.normalize(teacher[:, :, column][valid].float(), dim=-1, eps=1e-8)
            query_labels = labels[selected]
            positive = (queries-corresponding).square().sum(-1).mean()
            negative_sum, active_count = zero, zero.detach()
            for start in range(0, count, chunk_size):
                query = queries[start:start+chunk_size]
                distance = torch.cdist(query, reference, p=2, compute_mode='donot_use_mm_for_euclid_dist')
                different = query_labels[start:start+chunk_size, None] != reference_labels[None]
                hinge = (margin-distance).clamp_min(0.).square()
                per_query = (hinge*different).sum(-1)/different.sum(-1).clamp_min(1)
                negative_sum = negative_sum+per_query.sum()
                active_count = active_count+((distance.detach() < margin) & different).sum()
                pair_count += int(different.sum())
            negative = negative_sum/count
            active = active_count/max(pair_count, 1)
            losses.append(positive+negative)
            positives.append(positive)
            negatives.append(negative)
            active_fractions.append(active)
        prefix = f'modal_m{column}_'
        terms.update({prefix+'positive_loss': positive, prefix+'negative_loss': negative,
                      prefix+'loss': positive+negative, prefix+'negative_active_fraction': active,
                      prefix+'query_count': zero.detach().new_tensor(count),
                      prefix+'negative_pairs': zero.detach().new_tensor(pair_count)})
    average = lambda values: torch.stack(values).mean() if values else zero
    loss = average(losses)
    terms.update(modal_loss=loss, modal_positive_loss=average(positives),
                 modal_negative_loss=average(negatives),
                 modal_negative_active_fraction=average(active_fractions))
    return loss, terms


def accumulate_modal_metrics(state, terms, num_modalities):
    """每视图、每模态使用自己的查询数；触发比例使用真实异类对数。"""
    for column in range(num_modalities):
        prefix = f'modal_m{column}_'
        count = float(terms[prefix+'query_count'].detach())
        pairs = float(terms[prefix+'negative_pairs'].detach())
        row = state.setdefault(column, dict(count=0., pairs=0., positive=0., negative=0., active=0.))
        row['count'] += count
        row['pairs'] += pairs
        row['positive'] += float(terms[prefix+'positive_loss'].detach())*count
        row['negative'] += float(terms[prefix+'negative_loss'].detach())*count
        row['active'] += float(terms[prefix+'negative_active_fraction'].detach())*pairs


def modal_epoch_metrics(states, weight):
    """先按模态汇总查询均值，再平均模态和A/B；计数直接求和。"""
    result, views = {}, []
    for index, state in enumerate(states):
        prefix = ('factual_' if index == 0 else 'paired_') if len(states) == 2 else ''
        rows = []
        for column, row in state.items():
            count, pairs = row['count'], row['pairs']
            values = dict(positive_loss=row['positive']/count if count else 0.,
                          negative_loss=row['negative']/count if count else 0.,
                          negative_active_fraction=row['active']/pairs if pairs else 0.,
                          query_count=count, negative_pairs=pairs)
            values['loss'] = values['positive_loss']+values['negative_loss']
            result.update({f'{prefix}modal_m{column}_{key}': value for key, value in values.items()})
            if count:
                rows.append(values)
        view = {f'modal_{key}': sum(row[key] for row in rows)/max(len(rows), 1)
                for key in ('loss', 'positive_loss', 'negative_loss')}
        pairs = sum(row['pairs'] for row in state.values())
        view.update(modal_query_count=sum(row['count'] for row in state.values()), modal_negative_pairs=pairs,
                    modal_negative_active_fraction=sum(row['active'] for row in state.values())/pairs if pairs else 0.)
        result.update({prefix+key: value for key, value in view.items()})
        views.append(view)
    for key in views[0]:
        total = sum(view[key] for view in views)
        result[key] = total if key in ('modal_query_count', 'modal_negative_pairs') else total/len(views)
    all_pairs = result['modal_negative_pairs']
    result['modal_negative_active_fraction'] = (sum(sum(row['active'] for row in state.values()) for state in states)
                                               / all_pairs if all_pairs else 0.)
    result['weighted_modal_loss'] = weight*result['modal_loss']
    return result
