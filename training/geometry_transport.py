"""CGTD：固定教师的观测条件几何，替换DKD的非目标KL。

Wasserstein logit KD参考：Lv等，NeurIPS 2024，WKD。
本实现用逐片段、可用模态的局部原型几何，并使用去偏Sinkhorn散度。
"""
import torch
from torch.nn import functional as F


TRANSPORT_METRICS = ('tckd_loss', 'transport_loss', 'transport_marginal_error',
                     'transport_unconverged_fraction', 'transport_iterations',
                     'geometry_non_target_cost', 'geometry_cost_spread', 'geometry_fallback_fraction')


@torch.no_grad()
def observed_geometry(teacher_modal, available, prototypes, temperature=.2):
    """[N,M,D]、[N,M]、[M,C,K,D] -> [N,C,C]；不读取缺失位置作为查询。

    每类软选局部代表，在可用模态的拼接欧氏空间计算平方距离。
    归一化使用完整C类的非对角均值；不能对删除真类后的子矩阵再归一化。
    """
    available = available.detach().to(teacher_modal.device).bool()
    query = teacher_modal.detach().float().masked_fill(~available[..., None], 0.)
    query = F.normalize(query, dim=-1)
    centers = F.normalize(prototypes.detach().to(query.device, dtype=torch.float32), dim=-1)
    weights = (torch.einsum('nmd,mckd->nmck', query, centers)/temperature).softmax(-1)
    representatives = torch.einsum('nmck,mckd->nmcd', weights, centers)
    # 实际平方欧氏距离保证代价具有欧氏几何；不手工指定睡眠阶段的远近。
    distances = (representatives[:, :, :, None] - representatives[:, :, None, :]).square().sum(-1)
    cost = distances.masked_fill(~available[..., None, None], 0.).sum(1)/available.sum(1)[:, None, None]
    classes = cost.shape[-1]
    scale = cost.sum((-1, -2))/(classes*(classes-1))
    fallback = scale < 1e-6
    neutral = 1.-torch.eye(classes, device=cost.device)
    cost = torch.where(fallback[:, None, None], neutral, cost/scale.clamp_min(1e-6)[:, None, None])
    return cost, fallback


@torch.no_grad()
def _newton_transport(a, b, cost, epsilon, initial_g, max_iterations, tolerance):
    """小类别数下求解半对偶：行边缘精确满足，Newton修正列边缘。

    固定最后一个对偶势消除常数自由度；阻尼与回溯保持凸目标下降。
    仅优化同一个熵正则OT问题，不改变代价或边缘概率。
    """
    g = initial_g-initial_g[:, -1:]
    eye = torch.eye(g.shape[-1]-1, device=g.device, dtype=g.dtype)
    for step in range(1, max_iterations+1):
        logits = (g[:, None, :]-cost)/epsilon
        conditional = logits.softmax(-1)
        column = (a[:, :, None]*conditional).sum(1)
        residual = column-b
        error = residual.abs().amax(-1)
        if bool((error <= tolerance).all()):
            break
        hessian = (torch.diag_embed(column)-torch.einsum('ni,nij,nik->njk', a, conditional, conditional))/epsilon
        reduced = hessian[:, :-1, :-1]
        damping = reduced.diagonal(dim1=-2, dim2=-1).abs().amax(-1)*1e-8+1e-12
        direction = torch.linalg.solve(reduced+damping[:, None, None]*eye, residual[:, :-1, None]).squeeze(-1)
        direction = F.pad(direction, (0,1))
        cap = cost.amax((-1,-2))+epsilon*25
        direction = direction*(cap/direction.abs().amax(-1).clamp_min(1e-30)).clamp_max(1.)[:, None]
        direction = direction.masked_fill((error <= tolerance)[:, None], 0.)
        objective = epsilon*(a*logits.logsumexp(-1)).sum(-1)-(b*g).sum(-1)
        slope = (residual*direction).sum(-1)
        rate = torch.ones_like(objective)
        accepted = torch.zeros_like(objective, dtype=torch.bool)
        next_g = g.clone()
        for _ in range(24):
            candidate = g-rate[:, None]*direction
            candidate_value = epsilon*(a*((candidate[:, None, :]-cost)/epsilon).logsumexp(-1)).sum(-1)-(b*candidate).sum(-1)
            good = candidate_value <= objective-1e-4*rate*slope+1e-12
            chosen = ~accepted & good
            next_g = torch.where(chosen[:, None], candidate, next_g)
            accepted |= good
            if bool(accepted.all()):
                break
            rate = torch.where(accepted, rate, rate*.5)
        g = next_g
    logits = (g[:, None, :]-cost)/epsilon
    conditional = logits.softmax(-1)
    error = ((a[:, :, None]*conditional).sum(1)-b).abs().amax(-1)
    f = epsilon*(a.log()-logits.logsumexp(-1))
    value = (a*f).sum(-1)+(b*g).sum(-1)-epsilon
    return value, f, g, error, step


@torch.no_grad()
def _sinkhorn(a, b, cost, epsilon, max_iterations, tolerance, symmetric=False):
    """FP64 log域矩阵缩放；返回熵正则OT值及对两边概率的最优对偶势。"""
    log_a, log_b, kernel = a.log(), b.log(), -cost/epsilon
    u, v = torch.zeros_like(a), torch.zeros_like(b)
    step = 0
    while step < max_iterations:
        if not symmetric and step == 20 and max_iterations > 20:
            # 20轮缩放作热启动，再以至多50轮小矩阵Newton加速慢收敛条目。
            result = _newton_transport(a, b, cost, epsilon, epsilon*v,
                                      min(50,max_iterations-20), tolerance)
            value, f, g, error, newton_steps = result
            step += newton_steps
            if bool((error <= tolerance).all()):
                return value, f, g, error, step
            # 极端退化时回退原缩放求解，不用未收敛的Newton结果替代目标。
            u, v = f/epsilon, g/epsilon
            if step >= max_iterations:
                return value, f, g, error, step
        step += 1
        if symmetric:
            # 自项a=b、C对称；对称缩放避免近对角核下交替缩放的缓慢漂移。
            u = .5*(u+log_a-torch.logsumexp(kernel+u[:, None, :], dim=-1))
            v = u
        else:
            u = log_a-torch.logsumexp(kernel+v[:, None, :], dim=-1)
            v = log_b-torch.logsumexp(kernel+u[:, :, None], dim=-2)
            # 规范化对偶势的任意常数，不改变传输计划。
            shift = u.mean(-1, keepdim=True)
            u, v = u-shift, v+shift
        if step % 10 == 0 or step == max_iterations:
            plan = (u[:, :, None]+v[:, None, :]+kernel).exp()
            error = torch.maximum((plan.sum(-1)-a).abs().amax(-1), (plan.sum(-2)-b).abs().amax(-1))
            if bool((error <= tolerance).all()):
                break
    f, g = epsilon*u, epsilon*v
    value = (a*f).sum(-1)+(b*g).sum(-1)-epsilon*plan.sum((-1, -2))
    return value, f, g, error, step


def sinkhorn_divergence(teacher_probability, student_probability, cost,
                        epsilon=.2, max_iterations=1000, tolerance=1e-6, probability_floor=1e-6):
    """去偏OT(T,S)-OT(T,T)/2-OT(S,S)/2，只向学生概率反传。

    求解器停止梯度；由最优对偶势按包络定理构造等价一阶梯度，避免保留
    数百轮迭代图。学生自项的两个边缘都参与梯度，不能漏掉其中一边。
    """
    a = teacher_probability.detach().double()
    b = student_probability.double()
    size = b.shape[-1]
    a, b = (1.-probability_floor)*a+probability_floor/size, (1.-probability_floor)*b+probability_floor/size
    cost = cost.detach().to(device=b.device, dtype=torch.float64)
    n = len(a)
    with torch.no_grad():
        cross, _, cross_g, cross_error, cross_steps = _sinkhorn(
            a, b.detach(), cost, epsilon, max_iterations, tolerance)
        values, f, g, errors, self_steps = _sinkhorn(
            torch.cat((a, b.detach())), torch.cat((a, b.detach())),
            cost.repeat(2, 1, 1), epsilon, max_iterations, tolerance, symmetric=True)
        error = torch.maximum(cross_error, errors.reshape(2, n).amax(0))
        if bool((error > max(1e-4, tolerance*10)).any()):
            raise FloatingPointError('Sinkhorn未收敛：请增大sinkhorn_iterations；最大边缘误差='
                                     f'{float(error.max()):.3g}')
        raw = cross-.5*values[:n]-.5*values[n:]
        if bool((raw < -1e-5).any()):
            raise FloatingPointError('Sinkhorn散度出现明显负值，请检查代价与求解精度')
        derivative = cross_g-.5*(f[n:]+g[n:])
        derivative = derivative-derivative.mean(-1, keepdim=True)
        identical = (a == b.detach()).all(-1)
        raw = raw.masked_fill(identical, 0.)
        derivative = derivative.masked_fill(identical[:, None], 0.)
    value = raw.clamp_min(0.)+((b-b.detach())*derivative).sum(-1)
    return value.to(student_probability.dtype), dict(
        error=error, unconverged=error > tolerance, steps=max(cross_steps, self_steps))


def geometry_transport_dkd(student_logits, teacher_logits, labels, available,
                           teacher_modal, geometry_bank, settings):
    """原TCKD逐位保持；非目标概率以观测几何传输匹配，不叠加原NCKD。"""
    temperature = settings['temperature']
    student, teacher = student_logits.float()/temperature, teacher_logits.detach().float()/temperature
    truth = F.one_hot(labels, student.shape[-1]).bool()
    student_other = student[~truth].reshape(len(labels), -1)
    teacher_other = teacher[~truth].reshape(len(labels), -1)
    student_binary = torch.stack((student[truth], torch.logsumexp(student_other, dim=-1)), dim=-1)
    teacher_binary = torch.stack((teacher[truth], torch.logsumexp(teacher_other, dim=-1)), dim=-1)
    tckd = (F.kl_div(F.log_softmax(student_binary, dim=-1), F.log_softmax(teacher_binary, dim=-1),
                     reduction='batchmean', log_target=True)*temperature**2).clamp_min(0.)
    cost, fallback = observed_geometry(teacher_modal, available, geometry_bank['prototypes'], settings['geometry_temperature'])
    ids = torch.arange(student.shape[-1], device=labels.device).expand(len(labels), -1)[~truth].reshape(len(labels), -1)
    subcost = cost[torch.arange(len(labels), device=labels.device)[:, None, None], ids[:, :, None], ids[:, None, :]]
    divergence, info = sinkhorn_divergence(
        teacher_other.double().softmax(-1), student_other.double().softmax(-1), subcost,
        settings['sinkhorn_epsilon'], settings['sinkhorn_iterations'], settings['sinkhorn_tolerance'],
        settings['transport_probability_floor'])
    transport = divergence.float().mean()*temperature**2
    off_diagonal = ~torch.eye(subcost.shape[-1], device=labels.device, dtype=torch.bool)
    terms = dict(tckd_loss=tckd, transport_loss=transport,
                 transport_marginal_error=info['error'].float().mean(),
                 transport_unconverged_fraction=info['unconverged'].float().mean(),
                 transport_iterations=tckd.new_tensor(float(info['steps'])),
                 geometry_non_target_cost=subcost[:, off_diagonal].mean(),
                 geometry_cost_spread=subcost[:, off_diagonal].std(-1, unbiased=False).mean(),
                 geometry_fallback_fraction=fallback.float().mean())
    return settings['dkd_alpha']*tckd+settings['transport_beta']*transport, terms
