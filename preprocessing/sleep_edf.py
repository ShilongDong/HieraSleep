"""Sleep-EDF EDF 配对、标签对齐和有效片段筛选，参考 AttnSleep 的五类映射及清醒裁剪。
使用 MNE 读取 EDF 注释，不依赖 dhedfreader。
"""
from pathlib import Path
import numpy as np
import mne
from data_loader.records import subject_from_name
from data_loader.missing import stored_mask_fields

STAGES = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
          "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4}

def annotations_to_labels(annotations, n_epochs, offset=0.):
    labels = np.full(n_epochs, -100, dtype=np.int64)
    for onset, duration, desc in zip(annotations.onset, annotations.duration, annotations.description):
        start, stop = (onset + offset) / 30, (onset + offset + duration) / 30
        if abs(start - round(start)) > 1e-4 or abs(stop - round(stop)) > 1e-4:
            raise ValueError(f"注释不在 30 秒边界: {onset}, {duration}")
        a, b = max(0, round(start)), min(n_epochs, round(stop))
        if b > a:
            labels[a:b] = STAGES.get(str(desc), -100)
    return labels

def selected_indices(labels, wake_minutes=30):
    valid = np.flatnonzero(labels >= 0)
    sleep = np.flatnonzero((labels >= 1) & (labels <= 4))
    if len(sleep) == 0:
        raise ValueError("记录没有有效睡眠标签")
    margin = int(wake_minutes * 2)
    return valid[(valid >= max(0, sleep[0] - margin)) & (valid <= sleep[-1] + margin)]

def find_pairs(raw_dir, dataset="edf20"):
    root = Path(raw_dir)
    psgs = sorted(root.glob("SC*-PSG.edf"))
    if dataset == "edf20":
        psgs = [p for p in psgs if 400 <= int(subject_from_name(p.name)) <= 419]
    if not psgs:
        raise FileNotFoundError(f"未找到 PSG EDF: {raw_dir}")
    pairs = []
    for psg in psgs:
        hyp = sorted(root.glob(psg.name[:6] + "*-Hypnogram.edf"))
        if len(hyp) != 1:
            raise ValueError(f"{psg.name} 必须对应一个 Hypnogram，实际 {len(hyp)}")
        pairs.append((psg, hyp[0]))
    if dataset == "edf20" and (len(pairs) != 39 or len({subject_from_name(p.name) for p, _ in pairs}) != 20):
        raise ValueError("EDF20 必须有前 20 名受试者的 39 晚记录")
    if dataset == "edf78" and (len(pairs) != 153 or len({subject_from_name(p.name) for p, _ in pairs}) != 78):
        raise ValueError("EDF78 必须有 78 名受试者的 153 晚记录")
    return pairs

def prepare_record(psg_path, hyp_path, output, wake_minutes=30, missing=None):
    raw = mne.io.read_raw_edf(psg_path, include=["EEG Fpz-Cz", "EOG horizontal"], preload=True, verbose="ERROR")
    if raw.ch_names != ["EEG Fpz-Cz", "EOG horizontal"]:
        raw.reorder_channels(["EEG Fpz-Cz", "EOG horizontal"])
    if raw.info["sfreq"] != 100:
        raise ValueError("本实现要求 Sleep-EDF 100 Hz 输入")
    annotation = mne.read_annotations(hyp_path)
    offset = 0.
    if annotation.orig_time is not None and raw.info["meas_date"] is not None:
        offset = (annotation.orig_time - raw.info["meas_date"]).total_seconds()
    n_epochs = raw.n_times // 3000
    labels = annotations_to_labels(annotation, n_epochs, offset)
    indices = selected_indices(labels, wake_minutes)
    # MNE 返回伏特，这里统一保存微伏；归一化仅在训练集上计算。
    waveform = (raw.get_data()[:, :n_epochs * 3000] * 1e6).reshape(2, n_epochs, 3000)
    fields = stored_mask_fields(indices, output, missing)
    np.savez(output, **fields, eeg=waveform[0, indices, None, :].astype(np.float32),
             eog=waveform[1, indices, None, :].astype(np.float32), y=labels[indices],
             epoch_indices=indices, fs=100, signal_unit="uV")
    raw.close()
    return {"file": str(output), "subject": subject_from_name(psg_path.name), "epochs": len(indices),
            "class_counts": np.bincount(labels[indices], minlength=5).tolist()}
