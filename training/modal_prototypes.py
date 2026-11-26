"""本折完整训练集的逐模态原型；服务于CGTD条件几何，不改变PGFD融合原型。"""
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
from .prototypes import bank_identity, identity_key


def geometry_identity(cfg, snapshot, split, modalities):
    identity = bank_identity(cfg, snapshot, split)
    identity.update(version='teacher_per_modal_kmeans_geometry_v1',
                    feature_stage='after_perceiver_before_fusion', modalities=list(modalities))
    return identity


def validate_geometry_bank(bank, identity):
    if rebase_project_paths(bank['identity']) != identity or bank['key'] != identity_key(bank['identity']):
        raise ValueError('模态几何原型与当前教师、训练划分或特征设置不一致')
    shape = (len(identity['modalities']), len(identity['class_names']),
             identity['prototypes_per_class'], identity['feature_dim'])
    if tuple(bank['prototypes'].shape) != shape or not torch.isfinite(bank['prototypes']).all():
        raise ValueError(f'模态几何原型形状或数值无效，应为{shape}')
    return bank


@torch.no_grad()
def build_geometry_bank(teacher, dataset, identity, device, num_workers=0):
    teacher.eval()
    loader = DataLoader(dataset, batch_size=identity['extraction_batch_size'], shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == 'cuda',
                        generator=torch.Generator().manual_seed(identity['seed']))
    features, labels = [], []
    for batch in loader:
        signals = {key: batch[key].to(device) for key in teacher.input_shapes}
        full, valid, _ = teacher.encode_modalities(signals, lengths=batch['length'], force_complete=True)
        y = batch['labels'].to(device); valid = valid & (y != -100)
        features.append(F.normalize(full[valid].float(), dim=-1).cpu()); labels.append(y[valid].cpu())
    features, labels = torch.cat(features).numpy(), torch.cat(labels).numpy()
    classes, k = len(identity['class_names']), identity['prototypes_per_class']
    counts = np.bincount(labels, minlength=classes).tolist()
    if min(counts) < k:
        raise ValueError('训练片段数不足以建立逐模态类别原型')
    all_centers, inertias = [], []
    with threadpool_limits(limits=1):
        for column in range(len(identity['modalities'])):
            centers, errors = [], []
            for category in range(classes):
                clustering = KMeans(n_clusters=k, random_state=identity['seed'],
                                    n_init=identity['kmeans_n_init'], max_iter=identity['kmeans_max_iter'])
                clustering.fit(features[labels == category, column])
                centers.append(torch.from_numpy(clustering.cluster_centers_.astype(np.float32)))
                errors.append(float(clustering.inertia_))
            all_centers.append(torch.stack(centers)); inertias.append(errors)
    return dict(identity=identity, key=identity_key(identity),
                prototypes=F.normalize(torch.stack(all_centers), dim=-1).contiguous(),
                class_counts=counts, kmeans_inertia=inertias)


def prepare_geometry_bank(cfg, teacher, snapshot, split, device, saved_bank=None):
    identity = geometry_identity(cfg, snapshot, split, teacher.input_shapes)
    if saved_bank is not None:
        return validate_geometry_bank(saved_bank, identity)
    key = identity_key(identity)
    cache = Path(cfg['output_dir'])/'geometry_cache'/f'fold_{split["fold"]:02d}_{key}.pt'
    cache.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache)+'.lock'):
        if cache.is_file():
            bank = validate_geometry_bank(torch.load(cache, map_location='cpu', weights_only=True), identity)
            print(f'复用逐模态几何原型: {cache}', flush=True)
            return bank
        print(f'建立逐模态几何原型（仅本折训练集）: {cache}', flush=True)
        rng = capture_rng({})
        try:
            dataset = SleepDataset(split['train'], snapshot['normalization'], cfg['sequence_length'],
                                   cache_size=cfg.get('cache_records', 39), missing=None, dataset=cfg['dataset'])
            bank = build_geometry_bank(teacher, dataset, identity, device, cfg['num_workers'])
        finally:
            restore_rng(rng, {})
        validate_geometry_bank(bank, identity)
        temporary = cache.with_name(cache.name+f'.{uuid.uuid4().hex}.tmp')
        try:
            torch.save(bank, temporary); os.replace(temporary, cache)
        finally:
            temporary.unlink(missing_ok=True)
        return bank
