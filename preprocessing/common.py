"""新数据集共用的标签校验、嵌套掩码和原子保存。"""
import hashlib
import json
from pathlib import Path
import os
import tempfile
import numpy as np
from data_loader.missing import (
    DEFAULT_MISSING, MASK_RATES, bank_protocol, stored_mask_fields, validate_missing,
)


def stage_codes(values):
    values = np.asarray(values).reshape(-1)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError("睡眠阶段必须是有限整数")
    return values.astype(np.int64)


def mask_fields(indices, record, modalities, config=None):
    """两模态沿用 EDF 原算法；三模态最多缺失两个，始终保留一个。"""
    config = dict(DEFAULT_MISSING if config is None else config)
    validate_missing(config)
    if len(modalities) == 2:
        return stored_mask_fields(indices, record, config)
    if len(modalities) != 3:
        raise ValueError("预处理掩码目前支持两个或三个模态")
    indices = np.asarray(indices)
    n = len(indices)
    digest = hashlib.sha256(f'{config["seed"]}:{Path(record).name}'.encode()).digest()
    rng = np.random.RandomState(int.from_bytes(digest[:4], "little"))
    cuts = np.r_[0, np.flatnonzero(np.diff(indices) != 1) + 1, n]
    blocks = [(a, min(a + config["chunk_epochs"], int(right)))
              for left, right in zip(cuts[:-1], cuts[1:])
              for a in range(int(left), int(right), config["chunk_epochs"])]
    # 每块随机保留一个模态；另外两个模态按固定顺序逐步加入缺失。
    choices = [rng.permutation(3)[:2] for _ in blocks]
    order = rng.permutation(len(blocks))
    slots = [(blocks[i], int(choices[i][j])) for j in range(2) for i in order]
    fields = {}
    for rate in MASK_RATES:
        mask = np.ones((n, 3), dtype=np.uint8)
        remaining = int(round(rate * 3 * n))
        for (a, b), channel in slots:
            count = min(b - a, remaining)
            mask[a:a + count, channel] = 0
            remaining -= count
            if remaining == 0:
                break
        if remaining or np.any(mask.sum(1) == 0):
            raise RuntimeError("三模态缺失掩码生成失败")
        fields[f"mask_r{int(round(rate * 10)):02d}"] = mask
    protocol = {**bank_protocol(config), "n_modalities": 3, "modalities": list(modalities)}
    fields["missing_protocol"] = np.array(json.dumps(protocol, sort_keys=True))
    return fields


def save_record(output, signals, labels, indices, sample_rates, units, class_names,
                missing=None, extra=None):
    """每晚保存一个 NPZ；不执行归一化、不替换完整波形。"""
    output = Path(output)
    labels = stage_codes(labels)
    indices = stage_codes(indices)
    n = len(labels)
    if not n or len(indices) != n or np.any(indices < 0) or np.any(np.diff(indices) <= 0):
        raise ValueError("片段索引必须非负、严格递增且与标签数一致")
    if not np.isin(labels, np.arange(len(class_names))).all():
        raise ValueError("标签不属于指定任务")
    fields = {}
    for key, values in signals.items():
        values = np.asarray(values, dtype=np.float32)
        fs = sample_rates[key]
        if values.ndim != 3 or values.shape[0] != n or values.shape[-1] != int(30 * fs):
            raise ValueError(f"{key} 必须为 [片段数, 通道数, 30*采样率]")
        if not np.isfinite(values).all():
            raise ValueError(f"{key} 存在非有限数据")
        fields[key] = values
        fields[f"{key}_fs"] = np.array(fs)
    fields.update(mask_fields(indices, output, list(signals), missing))
    fields.update(y=labels, epoch_indices=indices, epoch_seconds=np.array(30),
                  modalities=np.array(list(signals)), class_names=np.array(class_names),
                  signal_units=np.array(json.dumps(units, sort_keys=True)))
    fields.update(extra or {})
    output.parent.mkdir(parents=True, exist_ok=True)
    # 临时文件与目标位于同一目录，避免失败后留下不完整记录。
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as f:
        temporary = Path(f.name)
    try:
        np.savez(temporary, **fields)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {"file": str(output), "epochs": n,
            "class_counts": np.bincount(labels, minlength=len(class_names)).tolist()}
