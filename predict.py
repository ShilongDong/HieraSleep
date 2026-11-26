"""对一晚统一 NPZ 数据预测；按原片段索引输出，不使用标签作输入。"""
import argparse
from pathlib import Path
import numpy as np
import torch
from utils.config import validate_model_protocol, SUPPORTED_ARCHITECTURES
from data_loader.records import read_signals
from data_loader.dataset import SleepDataset
from torch.utils.data import DataLoader
from models.hierasleep import HieraSleep
from utils.project_paths import project_path
from training.checkpoints import provenance
from training.conditions import input_metadata
import json

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--record", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    output = project_path(args.output)
    checkpoint_path = project_path(args.checkpoint)
    record = project_path(args.record)
    if output.suffix != ".npz":
        output = Path(str(output) + ".npz")
    if output.exists():
        raise FileExistsError(output)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint_path, map_location=device, weights_only=True)
    validate_model_protocol(ck.get("model_args", {}))
    if ck["model_args"] and ck["model_args"].get("architecture") not in SUPPORTED_ARCHITECTURES:
        raise ValueError("当前仅支持Perceiver教师或学生权重")
    model = HieraSleep(**ck["model_args"]).to(device).eval()
    model.load_state_dict(ck["model_state"])
    from data_loader.tasks import task_spec
    input_shapes, class_names = task_spec(ck["config"].get("dataset"))
    dataset = SleepDataset([record], ck["normalization"], ck["config"]["sequence_length"], require_labels=False, missing=ck["config"].get("missing"), dataset=ck["config"].get("dataset"))
    probabilities = []
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=16, num_workers=0):
            if hasattr(model, "input_shapes"):
                kwargs = {"lengths": batch["length"]}
                if model.apply_modality_mask:
                    kwargs["modality_mask"] = batch.get("modality_mask")
                logits = model({key: batch[key].to(device) for key in input_shapes}, **kwargs)
            else:
                logits = model(batch["eeg"].to(device), batch["eog"].to(device), batch["length"])
            for item, length in zip(logits.softmax(-1).cpu().numpy(), batch["length"].tolist()):
                probabilities.append(item[:length])
    probabilities = np.concatenate(probabilities)
    _, _, indices = read_signals(record, ck["config"].get("dataset"), require_labels=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    # 排他创建，防止计算期间另一个任务创建同名结果后被覆盖。
    with output.open("xb") as stream:
        np.savez(stream, pred=probabilities.argmax(-1), probabilities=probabilities, epoch_indices=indices,
                 modality_mask=dataset.missing_masks[0] if dataset.missing_masks[0] is not None else np.ones((len(indices), len(input_shapes)), dtype=np.float32),
                 **{key: (json.dumps(value, ensure_ascii=False) if isinstance(value, dict) or value is None else value)
                    for key, value in input_metadata(ck["config"], ck["model_args"]).items() if key != "missing_protocol"},
                 missing_protocol=json.dumps(ck["config"].get("missing")),
                 class_names=np.array(class_names),
                 provenance=json.dumps(provenance(ck, checkpoint_path)))
    print(f"已预测 {len(indices)} 个片段: {output}")

if __name__ == "__main__":
    main()
