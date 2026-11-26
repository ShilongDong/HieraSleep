"""同折训练集的固定教师多原型库；缺失率之间复用，不参与推理。"""
import hashlib
import json
import os
from pathlib import Path
import uuid

from filelock import FileLock
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data_loader.dataset import SleepDataset
from utils.project_paths import rebase_project_paths
from .checkpoints import capture_rng, restore_rng


FEATURE_STAGE = 'after_fusion_before_temporal'


def bank_identity(cfg, teacher_snapshot, split):
    """仅绑定教师和完整训练输入；不包含学生缺失率。"""
    return dict(version='teacher_normalized_kmeans_v1', dataset=cfg['dataset'], fold=split['fold'],
                teacher_sha256=teacher_snapshot['provenance']['sha256'],
                train_files=list(split['train']),
                train_sha256={p: split['data_sha256'][p] for p in split['train']},
                normalization=teacher_snapshot['normalization'], sequence_length=cfg['sequence_length'],
                feature_stage=FEATURE_STAGE, feature_dim=teacher_snapshot['model_args']['feature_dim'],
                class_names=teacher_snapshot['class_names'],
                prototypes_per_class=cfg['distillation']['prototypes_per_class'],
                extraction_batch_size=cfg['batch_size'], seed=cfg['seed'] + split['fold'],
                kmeans_n_init=10, kmeans_max_iter=300)


def identity_key(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def validate_bank(bank, identity):
    if rebase_project_paths(bank['identity']) != identity:
        raise ValueError('原型库与当前教师、训练划分或特征设置不一致')
    classes, per_class = len(identity['class_names']), identity['prototypes_per_class']
    expected = (classes * per_class, identity['feature_dim'])
    if tuple(bank['prototypes'].shape) != expected or not torch.isfinite(bank['prototypes']).all():
        raise ValueError(f'原型库形状或数值无效，应为 {expected}')
    if not torch.equal(bank['class_ids'].cpu(), torch.arange(classes).repeat_interleave(per_class)):
        raise ValueError('原型类别排列与类别清单不一致')
    return bank


@torch.no_grad()
def build_bank(teacher, dataset, identity, device, num_workers=0):
    """教师eval；每个有效训练片段仅提取融合后特征，不经过LocalGlobal。"""
    teacher.eval()
    generator = torch.Generator().manual_seed(identity['seed'])
    loader = DataLoader(dataset, batch_size=identity['extraction_batch_size'], shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == 'cuda', generator=generator)
    features, labels = [], []
    for batch in loader:
        signals = {key: batch[key].to(device) for key in teacher.input_shapes}
        fused, valid, _, _ = teacher.encode_fused(signals, lengths=batch['length'], force_complete=True)
        valid = valid & (batch['labels'].to(device) != -100)
        features.append(F.normalize(fused[valid].float(), dim=-1).cpu())
        labels.append(batch['labels'].to(device)[valid].cpu())
    features, labels = torch.cat(features).numpy(), torch.cat(labels).numpy()
    prototypes, counts, inertias = [], [], []
    k = identity['prototypes_per_class']
    # 聚类在CPU单线程运行，避免多个缺失率/折同时启动时争抢全部CPU。
    with threadpool_limits(limits=1):
        for category in range(len(identity['class_names'])):
            selected = features[labels == category]
            if len(selected) < k:
                raise ValueError(f'类别 {identity["class_names"][category]} 仅有 {len(selected)} 个训练片段，'
                                 f'不足以建立 {k} 个原型')
            clustering = KMeans(n_clusters=k, random_state=identity['seed'],
                                n_init=identity['kmeans_n_init'], max_iter=identity['kmeans_max_iter'])
            clustering.fit(selected)
            prototypes.append(torch.from_numpy(clustering.cluster_centers_.astype(np.float32)))
            counts.append(len(selected))
            inertias.append(float(clustering.inertia_))
    centers = F.normalize(torch.cat(prototypes), dim=-1).contiguous()
    return dict(identity=identity, key=identity_key(identity), prototypes=centers,
                class_ids=torch.arange(len(counts)).repeat_interleave(k),
                class_counts=counts, kmeans_inertia=inertias)


def prepare_bank(cfg, teacher, teacher_snapshot, split, device, saved_bank=None):
    """续训优先用检查点中的库；新实验以文件锁复用缓存，并保持训练RNG不变。"""
    identity = bank_identity(cfg, teacher_snapshot, split)
    if saved_bank is not None:
        return validate_bank(saved_bank, identity)
    key = identity_key(identity)
    cache = Path(cfg['output_dir']) / 'prototype_cache' / f'fold_{split["fold"]:02d}_{key}.pt'
    cache.parent.mkdir(parents=True, exist_ok=True)
    # 多个缺失率同时开始同一折时，只有一个进程提取和聚类；进程退出自动释放锁。
    with FileLock(str(cache) + '.lock'):
        if cache.is_file():
            bank = validate_bank(torch.load(cache, map_location='cpu', weights_only=True), identity)
            print(f'复用固定原型库: {cache}', flush=True)
            return bank
        print(f'建立固定原型库（仅本折训练集，完整输入）: {cache}', flush=True)
        rng = capture_rng({})
        try:
            dataset = SleepDataset(split['train'], teacher_snapshot['normalization'], cfg['sequence_length'],
                                   cache_size=cfg.get('cache_records', 39), missing=None, dataset=cfg['dataset'])
            bank = build_bank(teacher, dataset, identity, device, cfg['num_workers'])
        finally:
            restore_rng(rng, {})
        validate_bank(bank, identity)
        temporary = cache.with_name(cache.name + f'.{uuid.uuid4().hex}.tmp')
        try:
            torch.save(bank, temporary)
            os.replace(temporary, cache)
        finally:
            temporary.unlink(missing_ok=True)
        return bank


def ccd_loss(student, teacher, labels, bank, temperature, class_weights=None,
                            *, cost=None, sinkhorn_epsilon=None, return_per_epoch=False, sample_weights=None):
    """CCD条件代价蒸馏；cost为空时兼容历史原型KL，只向学生传梯度。"""
    centers = F.normalize(bank['prototypes'].detach().to(student.device, dtype=torch.float32), dim=-1)
    student_cos = F.normalize(student.float(), dim=-1) @ centers.T
    teacher_cos = F.normalize(teacher.detach().float(), dim=-1) @ centers.T
    log_student = F.log_softmax(student_cos / temperature, dim=-1)
    log_teacher = F.log_softmax(teacher_cos / temperature, dim=-1)
    teacher_probability = log_teacher.exp()
    if cost is None:
        per_sample = F.kl_div(log_student, log_teacher, reduction='none', log_target=True).sum(-1).clamp_min(0.)
    else:
        from .geometry_transport import sinkhorn_divergence
        per_sample, _ = sinkhorn_divergence(
            teacher_probability, log_student.exp(), cost.expand(len(student), -1, -1),
            epsilon=sinkhorn_epsilon)
    weights = (torch.ones_like(per_sample) if class_weights is None
               else class_weights.detach().to(student.device, dtype=torch.float32)[labels])

    def average(value):
        return (weights * value).sum() / weights.sum()

    same_class = labels[:, None] == bank['class_ids'].detach().to(labels.device)[None, :]
    # 可靠性权重不进入平均分母，教师错误片段的监督强度实际降低。
    loss = average(per_sample if sample_weights is None else per_sample * sample_weights.detach())
    diagnostics = dict(prototype_teacher_entropy=average(-(teacher_probability * log_teacher).sum(-1)),
                      prototype_student_entropy=average(-(log_student.exp() * log_student).sum(-1)),
                      prototype_teacher_class_mass=average((teacher_probability * same_class).sum(-1)),
                      prototype_student_class_mass=average((log_student.exp() * same_class).sum(-1)))
    if return_per_epoch:
        diagnostics['_per_epoch_loss'] = per_sample
    return loss, diagnostics


prototype_relation_loss = ccd_loss  # 历史原型蒸馏入口兼容。
