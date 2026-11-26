"""目标解耦预测蒸馏（TDPD）：原TCKD＋时序后类别几何的逐片段非目标Sinkhorn。"""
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
from .checkpoints import capture_rng, restore_rng
from .geometry_transport import geometry_transport_dkd
from .prototypes import bank_identity, identity_key, validate_bank


TEMPORAL_GEOMETRY_STAGE = 'after_temporal_before_classifier'


def temporal_geometry_identity(cfg, snapshot, split):
    identity = bank_identity(cfg, snapshot, split)
    identity.update(version='complete_teacher_post_temporal_kmeans_geometry_v1',
                    feature_stage=TEMPORAL_GEOMETRY_STAGE,
                    teacher_condition='complete_modalities',
                    temporal_module=snapshot['model_args'].get('temporal_module', 'transformer'),
                    local_kernel_size=snapshot['model_args'].get('local_kernel_size', 3))
    return identity


@torch.no_grad()
def build_temporal_geometry_bank(teacher, dataset, identity, device, num_workers=0):
    """训练集完整窗口经过融合和时序模块；有效片段按自身标签聚类。"""
    teacher.eval()
    loader = DataLoader(dataset, batch_size=identity['extraction_batch_size'], shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == 'cuda',
                        generator=torch.Generator().manual_seed(identity['seed']))
    features, labels = [], []
    for batch in loader:
        signals = {key: batch[key].to(device) for key in teacher.input_shapes}
        fused, valid, _, _ = teacher.encode_fused(signals, lengths=batch['length'], force_complete=True)
        temporal = teacher.encode_temporal(fused, valid)
        y = batch['labels'].to(device)
        selected = valid & (y != -100)
        features.append(F.normalize(temporal[selected].float(), dim=-1).cpu())
        labels.append(y[selected].cpu())
    features, labels = torch.cat(features).numpy(), torch.cat(labels).numpy()
    classes, k = len(identity['class_names']), identity['prototypes_per_class']
    counts = np.bincount(labels, minlength=classes).tolist()
    if min(counts) < k:
        raise ValueError('训练片段数不足以建立时序后类别原型')
    centers, inertias = [], []
    with threadpool_limits(limits=1):
        for category in range(classes):
            clustering = KMeans(n_clusters=k, random_state=identity['seed'],
                                n_init=identity['kmeans_n_init'], max_iter=identity['kmeans_max_iter'])
            clustering.fit(features[labels == category])
            centers.append(torch.from_numpy(clustering.cluster_centers_.astype(np.float32)))
            inertias.append(float(clustering.inertia_))
    return dict(identity=identity, key=identity_key(identity),
                prototypes=F.normalize(torch.cat(centers), dim=-1).contiguous(),
                class_ids=torch.arange(classes).repeat_interleave(k),
                class_counts=counts, kmeans_inertia=inertias)


def prepare_temporal_geometry_bank(cfg, teacher, snapshot, split, device, saved_bank=None):
    identity = temporal_geometry_identity(cfg, snapshot, split)
    if saved_bank is not None:
        return validate_bank(saved_bank, identity)
    key = identity_key(identity)
    cache = Path(cfg['output_dir']) / 'temporal_geometry_cache' / f'fold_{split["fold"]:02d}_{key}.pt'
    cache.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache) + '.lock'):
        if cache.is_file():
            bank = validate_bank(torch.load(cache, map_location='cpu', weights_only=True), identity)
            print(f'复用时序后几何原型: {cache}', flush=True)
            return bank
        print(f'建立时序后几何原型（仅本折完整训练窗口）: {cache}', flush=True)
        rng = capture_rng({})
        try:
            dataset = SleepDataset(split['train'], snapshot['normalization'], cfg['sequence_length'],
                                   cache_size=cfg.get('cache_records', 39), missing=None, dataset=cfg['dataset'])
            bank = build_temporal_geometry_bank(teacher, dataset, identity, device, cfg['num_workers'])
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


def temporal_geometry_transport_dkd(student_logits, teacher_logits, labels,
                                    teacher_temporal, geometry_bank, settings):
    """原TCKD不变；同片段概率用完整教师时序几何匹配，A/B共享参照。

    把融合时序表示视为一个完整查询，复用已验证的旧类别几何和逐片段求解器。
    不是批次点集匹配；不使用学生特征或学生掩码改变距离表。
    """
    classes = student_logits.shape[-1]
    centers = geometry_bank['prototypes'].reshape(classes, settings['prototypes_per_class'], -1)
    return geometry_transport_dkd(
        student_logits, teacher_logits, labels,
        torch.ones((len(labels), 1), dtype=torch.bool, device=student_logits.device),
        teacher_temporal[:, None], {'prototypes': centers[None]}, settings)
