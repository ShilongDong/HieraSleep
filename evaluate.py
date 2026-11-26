"""使用保存的最佳模型和原测试划分重新评估。"""
import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader
from data_loader.dataset import SleepDataset
from data_loader.splits import verify_test_fingerprints
from models.hierasleep import HieraSleep
from utils.project_paths import project_path, rebase_project_paths
from training.engine import run_epoch
from utils.config import save_json, validate_model_protocol, SUPPORTED_ARCHITECTURES
from training.checkpoints import provenance
from training.conditions import input_metadata

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-batches", type=int)
    args = p.parse_args()
    checkpoint_path = project_path(args.checkpoint)
    if args.batch_size < 1 or (args.max_batches is not None and args.max_batches < 1):
        p.error("batch-size 和 max-batches 必须为正")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint_path, map_location=device, weights_only=True)
    validate_model_protocol(ck.get("model_args", {}))
    if "model_args" in ck and ck["model_args"].get("architecture") not in SUPPORTED_ARCHITECTURES:
        raise ValueError("当前仅支持Perceiver教师或学生权重")
    split = rebase_project_paths(ck["split"])
    verify_test_fingerprints(split)
    model = HieraSleep(**ck["model_args"]).to(device)
    model.load_state_dict(ck["model_state"])
    dataset = SleepDataset(split["test"], ck["normalization"], ck["config"]["sequence_length"], missing=ck["config"].get("missing"), dataset=ck["config"].get("dataset"))
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0)
    weights = None if ck["class_weights"] is None else torch.tensor(ck["class_weights"], device=device)
    metrics, _, _ = run_epoch(model, loader, nn.CrossEntropyLoss(weight=weights), device, max_batches=args.max_batches)
    metrics.update(provenance(ck, checkpoint_path))
    metrics["checkpoint_epoch"] = ck["epoch"]
    metrics["data_integrity_verified"] = True
    metrics.update(input_metadata(ck["config"], ck["model_args"]))
    name = "reevaluation_partial.json" if args.max_batches is not None else "reevaluation_full.json"
    save_json(checkpoint_path.parent / name, metrics)
    print(metrics)

if __name__ == "__main__":
    main()
