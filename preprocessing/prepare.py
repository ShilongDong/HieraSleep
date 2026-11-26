"""预处理入口：python -m preprocessing.prepare。"""
import argparse
from pathlib import Path
from utils.config import ROOT, save_json, read_config
from utils.project_paths import data_root
from . import sleep_edf, svuh_ucd, mhr, isruc
from data_loader.missing import DEFAULT_MISSING, NESTED_STRATEGY, bank_protocol, validate_missing

def main():
    p = argparse.ArgumentParser(description="Sleep-EDF、SVUH-UCD、MHR：一次保存整晚片段和六组固定掩码")
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--dataset", choices=["edf20", "edf78", "ucd", "mhr", "isruc1"], default=None)
    p.add_argument("--wake-minutes", type=int, default=None,
                   help="前后保留清醒分钟数；EDF 默认30，其他数据集默认保留全部有效标注时间")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--config", "--missing-config", dest="missing_config", help="实验配置；一次预处理保存完整波形与六组嵌套掩码")
    p.add_argument("--missing-seed", type=int, help="六组掩码共用的种子，默认 2024")
    p.add_argument("--missing-chunk-epochs", type=int, help="连续缺失块长度，默认 25")
    p.add_argument("--ucd-eeg-channel", default="C3A2")
    p.add_argument("--ucd-eog-channel", default="Lefteye")
    p.add_argument("--ucd-emg-channel", default="EMG")
    p.add_argument("--mhr-motion-fs", type=int, default=50)
    p.add_argument("--mhr-hr-fs", type=int, default=1)
    p.add_argument("--mhr-motion-max-gap", type=float, default=1.0,
                   help="运动插值允许的最大实测点间隔（秒）；超过此间隔的片段排除")
    p.add_argument("--mhr-hr-max-gap", type=float, default=60.0,
                   help="心率插值允许的最大实测点间隔（秒）；不跨越更长空档")
    p.add_argument("--list-only", action="store_true", help="只检查文件配对，不生成数据")
    args = p.parse_args()
    cfg = read_config(args.missing_config) if args.missing_config else None
    missing = dict((cfg or {}).get("missing") or DEFAULT_MISSING)
    missing["strategy"] = NESTED_STRATEGY
    if args.missing_seed is not None:
        missing["seed"] = args.missing_seed
    if args.missing_chunk_epochs is not None:
        missing["chunk_epochs"] = args.missing_chunk_epochs
    validate_missing(missing)
    args.dataset = args.dataset or (cfg["dataset"] if cfg else "edf20")
    if cfg and cfg["dataset"] != args.dataset:
        p.error("配置的 dataset 与命令参数不一致")
    if args.wake_minutes is not None and args.wake_minutes < 0:
        p.error("wake-minutes 不能为负数")
    defaults = {
        "edf20": "sleep-edf-database-expanded-1.0.0/sleep-cassette",
        "edf78": "sleep-edf-database-expanded-1.0.0/sleep-cassette",
        "ucd": "st-vincents-university-hospital-university-college-dublin-sleep-apnea-database-1.0.0",
        "mhr": "motion-and-heart-rate-from-a-wrist-worn-wearable-and-labeled-sleep-from-polysomnography-1.0.0",
        "isruc1": "C:/2D分类任务/脑电/ISRUC-Sleep-I",
    }
    raw_dir = Path(args.raw_dir) if args.raw_dir else ROOT.parent / defaults[args.dataset]
    out = Path(args.output_dir) if args.output_dir else data_root() / "processed" / f"{args.dataset}_missing"
    if cfg and args.output_dir is None:
        out = Path(cfg["data_dir"])
    if args.dataset.startswith("edf"):
        pairs = sleep_edf.find_pairs(raw_dir, args.dataset)
        names = [psg.name.replace("-PSG.edf", ".npz") for psg, _ in pairs]
        wake_minutes = 30 if args.wake_minutes is None else args.wake_minutes
        modalities, units, classes = ["eeg", "eog"], "uV", ["W", "N1", "N2", "N3", "REM"]
    elif args.dataset == "isruc1":
        pairs = isruc.find_pairs(raw_dir)
        names = [f"isruc1_{int(psg.stem):03d}.npz" for psg, _ in pairs]
        wake_minutes = args.wake_minutes
        modalities, units, classes = ["eeg", "eog"], "uV", list(isruc.CLASS_NAMES)
    elif args.dataset == "ucd":
        pairs = svuh_ucd.find_pairs(raw_dir)
        names = [psg.stem + ".npz" for psg, _ in pairs]
        wake_minutes = args.wake_minutes
        modalities, units, classes = ["eeg", "eog", "emg"], "EDF_header", list(svuh_ucd.CLASS_NAMES)
    else:
        import math
        if min(args.mhr_motion_fs, args.mhr_hr_fs) < 1 or any(
            not math.isfinite(x) or x <= 0 for x in (args.mhr_motion_max_gap, args.mhr_hr_max_gap)
        ):
            p.error("MHR 采样率和最大插值间隔必须为有限正数")
        pairs = mhr.find_records(raw_dir)
        names = [label.name.removesuffix("_labeled_sleep.txt") + ".npz" for _, _, label in pairs]
        wake_minutes = args.wake_minutes
        modalities, units, classes = ["motion", "heart_rate"], {"motion": "g", "heart_rate": "bpm"}, list(mhr.CLASS_NAMES)
    destinations = [out / name for name in names]
    if args.list_only:
        print(f"{args.dataset}: {len(pairs)} 条记录，模态 {modalities}，类别 {classes}")
        print(f"原始数据: {raw_dir}\n输出目录: {out}")
        return
    if not args.overwrite and any(path.exists() for path in destinations + [out / "manifest.json"]):
        raise FileExistsError("输出已存在，需显式指定 --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (pair, dest) in enumerate(zip(pairs, destinations), 1):
        if args.dataset.startswith("edf"):
            record = sleep_edf.prepare_record(*pair, dest, wake_minutes, missing=missing)
        elif args.dataset == "isruc1":
            record = isruc.prepare_record(*pair, dest, missing=missing, wake_minutes=wake_minutes)
        elif args.dataset == "ucd":
            record = svuh_ucd.prepare_record(*pair, dest, missing=missing, wake_minutes=wake_minutes,
                       eeg_channel=args.ucd_eeg_channel, eog_channel=args.ucd_eog_channel,
                       emg_channel=args.ucd_emg_channel)
        else:
            record = mhr.prepare_record(*pair, dest, missing=missing, wake_minutes=wake_minutes,
                       motion_fs=args.mhr_motion_fs, hr_fs=args.mhr_hr_fs,
                       motion_max_gap=args.mhr_motion_max_gap, hr_max_gap=args.mhr_hr_max_gap)
        records.append(record)
        print(f"[{i}/{len(pairs)}] {dest.name}: {record['epochs']} epochs", flush=True)
    protocol = bank_protocol(missing)
    if len(modalities) == 3:
        protocol.update(n_modalities=3, modalities=modalities)
    save_json(out / "manifest.json", {"dataset": args.dataset, "wake_minutes": wake_minutes,
                "unit": units, "modalities": modalities, "class_names": classes,
                "epoch_seconds": 30, "missing": protocol, "records": records})

if __name__ == "__main__":
    main()
