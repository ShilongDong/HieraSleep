"""原子保存模型、优化器及随机状态；支持从完成的训练轮次续训。"""
from pathlib import Path
import json
import os
import random
import numpy as np
import torch

def plain(value):
    return json.loads(json.dumps(value))

def save_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)

def capture_rng(generators):
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loaders": {k: g.get_state() for k, g in generators.items()}}

def restore_rng(state, generators, source_device=None, target_device=None):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
        if source_device is not None and target_device is not None:
            source, target = torch.device(source_device), torch.device(target_device)
            if source.type == target.type == "cuda":
                source_index = source.index if source.index is not None else 0
                target_index = target.index if target.index is not None else torch.cuda.current_device()
                if source_index != target_index and source_index < len(state["cuda"]):
                    # 换卡后，Dropout等操作继续使用原训练卡的随机数状态。
                    torch.cuda.set_rng_state(state["cuda"][source_index].cpu(), device=target_index)
    for key, generator in generators.items():
        generator.set_state(state["loaders"][key].cpu())

def provenance(checkpoint, path):
    # 旧 best.pt 可评估；从旧实验侧文件恢复试跑标记，无法判断时明确标为 unknown。
    if "smoke_test" in checkpoint:
        return {"smoke_test": checkpoint["smoke_test"], "max_train_batches": checkpoint.get("max_train_batches"),
                "max_eval_batches": checkpoint.get("max_eval_batches")}
    sidecar = Path(path).parent / "experiment.json"
    if sidecar.exists():
        info = json.loads(sidecar.read_text(encoding="utf-8"))
        return {"smoke_test": info.get("smoke_test", "unknown"), "legacy_checkpoint": True}
    return {"smoke_test": "unknown", "legacy_checkpoint": True}
