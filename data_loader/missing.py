"""固定的连续块缺失：1 为可用，0 为缺失；每个有效片段至少保留一个模态。"""
import hashlib
import math
from pathlib import Path
import numpy as np

MASK_RATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
NESTED_STRATEGY = "cim_nested_v1"
DEFAULT_MISSING = dict(strategy=NESTED_STRATEGY, rate=0.5, chunk_epochs=25, seed=2024)


def validate_missing(config):
    if config is None:
        return
    if config.get("strategy") not in ("cim_chunk_v1", NESTED_STRATEGY):
        raise ValueError("missing.strategy 必须为 cim_chunk_v1 或 cim_nested_v1")
    rate = config["rate"]
    if not math.isfinite(rate) or not 0 <= rate <= 0.5:
        raise ValueError("缺失率是两个模态槽位中的比例，必须位于 [0, 0.5]")
    if config["strategy"] == NESTED_STRATEGY and rate not in MASK_RATES:
        raise ValueError("嵌套掩码仅支持预先保存的缺失率 0、0.1、0.2、0.3、0.4、0.5")
    for key in ("chunk_epochs", "seed"):
        if type(config[key]) is not int or config[key] < (1 if key == "chunk_epochs" else 0):
            raise ValueError(f"missing.{key} 参数无效")



def make_missing_mask(indices, record, config):
    validate_missing(config)
    n = len(indices)
    mask = np.ones((n, 2), dtype=np.float32)
    # 文件名绑定种子，跨折、数据清单顺序变化及重新评估时保持同一晚的缺失位置。
    digest = hashlib.sha256(f'{config["seed"]}:{Path(record).name}'.encode()).digest()
    rng = np.random.RandomState(int.from_bytes(digest[:4], "little"))
    cuts = np.r_[0, np.flatnonzero(np.diff(indices) != 1) + 1, n]
    blocks = [(a, min(a + config["chunk_epochs"], int(right)))
              for left, right in zip(cuts[:-1], cuts[1:])
              for a in range(int(left), int(right), config["chunk_epochs"])]
    remaining = min(n, int(round(config["rate"] * 2 * n)))
    for i in rng.permutation(len(blocks)):
        if remaining == 0:
            break
        a, b = blocks[i]
        count = min(b - a, remaining)
        channel = 0 if rng.rand() < 0.5 else 1
        mask[a:a + count, channel] = 0
        remaining -= count
    return mask


def mask_protocol(config):
    """仅保存控制缺失位置的参数，不涉及模型设计。"""
    validate_missing(config)
    return {key: config[key] for key in ("strategy", "rate", "chunk_epochs", "seed")}


def bank_protocol(config):
    validate_missing(config)
    return {"strategy": NESTED_STRATEGY, "rates": list(MASK_RATES),
            "chunk_epochs": config["chunk_epochs"], "seed": config["seed"]}


def stored_mask_fields(indices, record, config=None):
    """一次保存六组嵌套掩码，波形不替换；低缺失率是高缺失率的子集。"""
    import json
    config = dict(DEFAULT_MISSING if config is None else config)
    config["strategy"] = NESTED_STRATEGY
    validate_missing(config)
    fields = {}
    previous = None
    for rate in MASK_RATES:
        # 每个缺失率复用相同块顺序和模态选择，直到达到对应缺失数量。
        mask = make_missing_mask(indices, record, {**config, "rate": rate}).astype(np.uint8)
        if previous is not None and np.any(mask > previous):
            raise RuntimeError("嵌套掩码出现已缺失位置恢复")
        fields[f"mask_r{int(round(rate * 10)):02d}"] = mask
        previous = mask
    fields["missing_protocol"] = np.array(json.dumps(bank_protocol(config), sort_keys=True))
    return fields


def _check_mask(mask, n, rate, n_modalities=2):
    if mask.shape != (n, n_modalities) or not np.isin(mask, (0, 1)).all():
        raise ValueError("固定掩码必须为 [片段数, 2] 的 0/1 数组")
    if np.any(mask.sum(1) < 1):
        raise ValueError("固定掩码存在双模态同时缺失")
    if int((mask == 0).sum()) != min((n_modalities - 1) * n, int(round(rate * n_modalities * n))):
        raise ValueError("固定掩码缺失比例不符合预处理参数")


def read_missing_mask(z, n, config, modalities=None):
    """只读取预先保存的掩码；参数不匹配时报错，不在加载时重新随机生成。"""
    import json
    validate_missing(config)
    if "missing_protocol" not in z:
        raise ValueError("NPZ 缺少固定掩码，请用 preprocessing.prepare 一次生成六组嵌套掩码")
    protocol = json.loads(str(z["missing_protocol"].item()))
    if protocol.get("strategy") == NESTED_STRATEGY:
        expected = bank_protocol(config)
        n_modalities = len(modalities) if modalities is not None else 2
        if n_modalities == 3:
            expected.update(n_modalities=3, modalities=modalities)
        if protocol != expected:
            raise ValueError("NPZ 的掩码种子或块长度与配置不一致，请使用匹配的预处理参数")
        previous = None
        selected = None
        for rate in MASK_RATES:
            key = f"mask_r{int(round(rate * 10)):02d}"
            if key not in z:
                raise ValueError(f"NPZ 缺少 {key}，请一次预处理生成全部六组掩码")
            mask = z[key]
            _check_mask(mask, n, rate, n_modalities)
            if previous is not None and np.any(mask > previous):
                raise ValueError("保存的掩码不满足嵌套关系")
            if rate == config["rate"]:
                selected = mask.astype(np.float32)
            previous = mask
        if selected is None:
            raise ValueError("此缺失率没有预先保存的掩码")
        return selected
    # 兼容之前单缺失率的文件，必须与原始参数一致。
    if config["strategy"] != "cim_chunk_v1" or protocol != mask_protocol(config):
        raise ValueError("旧 NPZ 没有六组嵌套掩码，请重新运行一次预处理")
    if not all(key in z for key in ("eeg_mask", "eog_mask")):
        raise ValueError("NPZ 缺少旧版固定掩码")
    mask = np.stack([z["eeg_mask"], z["eog_mask"]], axis=-1)
    _check_mask(mask, n, config["rate"])
    return mask.astype(np.float32)
