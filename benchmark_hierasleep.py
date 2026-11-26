"""Measure the HieraSleep checkpoints used in the main comparison.

Run from the HieraSleep-Prompt-Ding project: python benchmark_hierasleep.py --gpu 0
The comparison project's benchmark_inference.py supplies the shared MAC counter,
window sampler, and CSV format. This script only reads the trained checkpoints.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import mean, median
import sys
import time


ROOT = Path(__file__).resolve().parent
SERVER_COMPARISON = Path("/mnt/data/00_Comparative_Sleep/benchmark_inference.py")
LOCAL_COMPARISON = ROOT.parent / "00-Comparison" / "benchmark_inference.py"
DATASETS = ("edf20", "ucd")
RUN_FOLDERS = {"teacher": "teacher", "student": "student_PairedMask_FRD_CCD_DPD/missing"}
PAPER_SCORES = {
    ("edf20", "teacher"): (0.856, 0.808, 0.803),
    ("edf20", "student"): (0.826, 0.769, 0.762),
    ("ucd", "teacher"): (0.755, 0.742, 0.680),
    ("ucd", "student"): (0.664, 0.646, 0.562),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_comparison(path):
    if not path.is_file():
        raise FileNotFoundError(f"Comparison benchmark script not found: {path}. Set --comparison-script.")
    spec = importlib.util.spec_from_file_location("comparison_benchmark", path)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    return benchmark


def select_checkpoint(dataset, role, fold, override):
    parent = ROOT / "outputs" / dataset / RUN_FOLDERS[role]
    metrics_paths = [override / "cv_metrics.json"] if override else sorted(parent.glob("*/cv_metrics.json"))
    expected_rate = 0.0 if role == "teacher" else 0.5
    matches = []
    for metrics_path in metrics_paths:
        metrics = read_json(metrics_path)
        if (metrics.get("status") != "complete" or metrics.get("smoke_test") is not False
                or metrics.get("missing_rate") != expected_rate):
            continue
        config = read_json(metrics_path.parent / "config.json")
        if config.get("dataset") != dataset:
            continue
        if fold >= metrics["n_folds"]:
            raise ValueError(f"Fold {fold} is outside the saved 0–{metrics['n_folds'] - 1} range")
        scores = tuple(round(metrics[name], 3) for name in ("accuracy", "macro_f1", "kappa"))
        checkpoint = metrics_path.parent / f"fold_{fold:02d}" / "best.pt"
        if checkpoint.is_file() and (override or scores == PAPER_SCORES[dataset, role]):
            matches.append(checkpoint)
    if len(matches) != 1:
        detail = f" under {override or parent}"
        if matches:
            detail += "\n" + "\n".join(str(path.parents[1]) for path in matches)
        raise ValueError(f"{dataset}:{role}: found {len(matches)} matching checkpoints{detail}. "
                         f"Select a specific run with --run {dataset}:{role}=/path/to/run.")
    return matches[0]


def verify_test_data(files, saved_split, fingerprints):
    from data_loader.splits import data_fingerprints

    saved = {Path(path.replace("\\", "/")).name: digest for path, digest in saved_split["data_sha256"].items()}
    fingerprints.update(data_fingerprints(path for path in files if str(path.resolve()) not in fingerprints))
    for path in files:
        if fingerprints[str(path.resolve())] != saved.get(path.name):
            raise ValueError(f"Test recording does not match the checkpoint: {path}")


def benchmark_model(shared, args, dataset, role, checkpoint, device, fingerprints):
    import torch

    from data_loader.dataset import SleepDataset
    from models.factory import build_model

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg, split, model_args = saved["config"], saved["split"], saved["model_args"]
    if (cfg["dataset"] != dataset or split["fold"] != args.fold or saved.get("smoke_test") is not False
            or cfg["sequence_length"] != shared.EPOCHS or model_args.get("mode") != "both"
            or model_args.get("architecture") != f"resnet_perceiver_{role}"):
        raise ValueError(f"Checkpoint does not match the requested benchmark: {checkpoint}")
    is_student = role == "student"
    if bool(model_args.get("apply_modality_mask")) != is_student:
        raise ValueError(f"Checkpoint has an unexpected modality-mask setting: {checkpoint}")
    if (cfg.get("missing") or {}).get("rate", 0.0) != (0.5 if is_student else 0.0):
        raise ValueError(f"Checkpoint was trained at an unexpected missing rate: {checkpoint}")
    files = shared.test_files(split["test"], args.data_root, dataset, ROOT)
    verify_test_data(files, split, fingerprints)
    model = build_model(model_args).to(device)
    model.load_state_dict(saved["model_state"], strict=True)
    model.eval()
    rates = (0.5,) if args.paper_only else (0.0, 0.5)
    if not is_student:
        rates = (0.0,)
    for rate in rates:
        missing = {**cfg["missing"], "rate": rate} if is_student else None
        data = SleepDataset([str(path) for path in files], saved["normalization"], shared.EPOCHS,
                            missing=missing, dataset=dataset)
        sampled = shared.build_inputs(data, False, args.seed, args.windows)
        reference = {"dataset": dataset, "method": f"HieraSleep ({role.capitalize()})", "role": role,
                     "missing_rate": rate, "checkpoint": str(checkpoint), "checkpoint_epoch": saved["epoch"],
                     "fold": args.fold, "n_windows": len(sampled), "window_epochs": shared.EPOCHS}
        print(f"{dataset} {role} rho={rate:g} ({len(sampled)} windows)", flush=True)
        with torch.no_grad():
            row = measure(shared, args, model, data, sampled, reference, device)
        yield row


def measure(shared, args, model, data, sampled, reference, device):
    import numpy as np
    import torch
    from torch.utils.data import default_collate

    window_hash, mask_hash = hashlib.sha256(), hashlib.sha256()
    windows, masks, timings, mac_values = [], [], [], []
    counted, other_ops = Counter(), Counter()
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    for (record, start), indices in sampled:
        batch = default_collate([data[index] for index in indices])
        signals = {name: batch[name].to(device) for name in model.input_shapes}
        epochs = batch["epoch_indices"].reshape(-1).numpy()
        if len(epochs) != shared.EPOCHS or np.any(np.diff(epochs) != 1):
            raise ValueError(f"Window is not contiguous: {record}:{start}")
        mask_cpu = batch.get("modality_mask")
        if mask_cpu is None:
            mask_cpu = torch.ones((1, shared.EPOCHS, len(signals)))
        mask = mask_cpu.to(device) if model.apply_modality_mask else None
        masks.append(float((mask_cpu == 0).float().mean()))
        if reference["missing_rate"] == 0 and masks[-1] != 0:
            raise ValueError(f"A full-input window has masked entries: {record}:{start}")
        window_hash.update(f"{record}:{start}:{epochs[0]}\n".encode())
        mask_hash.update(mask_cpu.to(torch.uint8).numpy().tobytes())
        windows.append((record, int(epochs[0])))

        def forward():
            return model(signals, lengths=batch["length"], modality_mask=mask)

        def predict():
            return forward().reshape(shared.EPOCHS, 5).float().softmax(-1)

        if not timings:
            if not torch.isfinite(predict()).all().item():
                raise ValueError("Model produced non-finite probabilities")
            for _ in range(args.warmup):
                predict()
            sync()
        for _ in range(args.repeats):
            sync()
            start_time = time.perf_counter()
            predict()
            sync()
            timings.append((time.perf_counter() - start_time) * 1000)
        ops, uncounted = shared.profile_mac_count(forward)
        counted.update(ops)
        other_ops.update(uncounted)
        mac_values.append(sum(ops.values()))
    return {**reference, "params_m": sum(parameter.numel() for parameter in model.parameters()) / 1e6,
            "gmacs_per_window": mean(mac_values) / 1e9, "latency_ms_per_window": median(timings),
            "latency_p95_ms": float(np.percentile(timings, 95)), "latency_samples": len(timings),
            "mean_realized_missing_rate": mean(masks), "precision": "FP32 (TF32 disabled)",
            "warmup": args.warmup, "repeats_per_window": args.repeats, "seed": args.seed,
            "cpu_threads": torch.get_num_threads(), "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "window_sha256": window_hash.hexdigest(), "mask_sha256": mask_hash.hexdigest(),
            "windows": windows, "macs_by_operator": dict(counted), "other_operator_calls": dict(other_ops),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch": str(torch.__version__), "cuda": torch.version.cuda}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--data-root", type=Path, help="Parent of processed/; defaults to the project data root")
    parser.add_argument("--comparison-script", type=Path, help="Path to the previously uploaded benchmark_inference.py")
    parser.add_argument("--run", action="append", default=[], metavar="DATASET:ROLE=RUN_DIR")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="Sanity check only")
    parser.add_argument("--windows", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--paper-only", action="store_true", help="Measure only teacher at 0%% and student at 50%%")
    parser.add_argument("--plan", action="store_true", help="List checkpoints without running inference")
    args = parser.parse_args()
    if min(args.windows, args.repeats) < 1 or min(args.fold, args.gpu, args.warmup) < 0:
        parser.error("Invalid fold, GPU, window, repeat, or warmup count")
    overrides = {}
    for value in args.run:
        key, sep, path = value.partition("=")
        dataset, _, role = key.partition(":")
        if not sep or not path or dataset not in DATASETS or role not in RUN_FOLDERS or (dataset, role) in overrides:
            parser.error(f"Expected one --run DATASET:ROLE=RUN_DIR per override, got {value}")
        overrides[dataset, role] = Path(path).expanduser().resolve()
    try:
        jobs = [(dataset, role, select_checkpoint(dataset, role, args.fold, overrides.get((dataset, role))))
                for dataset in dict.fromkeys(args.datasets) for role in RUN_FOLDERS]
        for dataset, role, checkpoint in jobs:
            print(f"{dataset} {role}: {checkpoint}")
        if args.plan:
            return 0
        shared = load_comparison(args.comparison_script or (SERVER_COMPARISON if sys.platform == "linux" else LOCAL_COMPARISON))
        from utils.project_paths import data_root
        import torch

        args.data_root = (args.data_root or data_root()).expanduser().resolve()
        device = torch.device("cpu" if args.cpu else f"cuda:{args.gpu}")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        directory = args.output or ROOT / "benchmark_results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        directory = directory.expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=False)
        rows, errors, fingerprints, window_refs, mask_refs = [], [], {}, {}, {}
        for dataset, role, checkpoint in jobs:
            try:
                for row in benchmark_model(shared, args, dataset, role, checkpoint, device, fingerprints):
                    same_windows = window_refs.setdefault(dataset, row["window_sha256"]) == row["window_sha256"]
                    condition = dataset, row["missing_rate"]
                    same_masks = mask_refs.setdefault(condition, row["mask_sha256"]) == row["mask_sha256"]
                    if not (same_windows and same_masks):
                        raise ValueError("Selected windows or missing masks differ from the other conditions")
                    rows.append(row)
                    print(f'  {row["params_m"]:.3f} M | {row["gmacs_per_window"]:.3f} GMACs | '
                          f'{row["latency_ms_per_window"]:.3f} ms', flush=True)
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                errors.append({"dataset": dataset, "role": role, "checkpoint": str(checkpoint), "error": str(error)})
                print(f"{dataset} {role}: {error}", file=sys.stderr)
            shared.write_results(directory, rows, errors)
        print(f"Results: {directory}")
        return int(bool(errors))
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
