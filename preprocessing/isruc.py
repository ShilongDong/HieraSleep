"""ISRUC-I：第一位专家标注，C3-A2 EEG 与 LOC-A2 EOG，整晚五分类。"""
from pathlib import Path
import shutil
import tempfile
import mne
import numpy as np
from .common import save_record, stage_codes
from .sleep_edf import selected_indices

CLASS_NAMES = ("W", "N1", "N2", "N3", "REM")
CHANNELS = ("C3-A2", "LOC-A2")
CHANNEL_ALIASES = (("C3-A2", "C3-M2"), ("LOC-A2", "E1-M2"))


def select_channels(names):
    if not any(c in names for c in CHANNEL_ALIASES[0]) and all(c in names for c in ("C3", "LOC", "A2")):
        return ["C3", "LOC", "A2"]
    selected = []
    for aliases in CHANNEL_ALIASES:
        found = [name for name in aliases if name in names]
        if len(found) != 1:
            raise ValueError(f"ISRUC 通道 {aliases} 必须唯一对应，实际 {found}")
        selected.append(found[0])
    return selected


def map_labels(values):
    codes = stage_codes(values)
    if not np.isin(codes, [0, 1, 2, 3, 5, 6]).all():
        raise ValueError("ISRUC 标签必须属于 0、1、2、3、5、6，不能套用 UCD 标签映射")
    return np.array([{0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 6: -100}[int(x)]
                     for x in codes], dtype=np.int64)


def find_pairs(raw_dir):
    root = Path(raw_dir)
    ids = {int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()}
    if ids != set(range(1, 101)):
        raise ValueError("ISRUC-I 必须包含编号 1~100 的受试者目录")
    pairs = []
    for subject in range(1, 101):
        folder = root / str(subject)
        # 仅选择规范文件，忽略下载产生的 (1) 副本，不计为额外夜晚。
        psg, labels = folder / f"{subject}.rec", folder / f"{subject}_1.txt"
        for path in (psg, labels):
            if not path.is_file():
                raise FileNotFoundError(path)
        pairs.append((psg, labels))
    return pairs


def prepare_record(psg_path, label_path, output, missing=None, wake_minutes=None):
    labels = map_labels(np.loadtxt(label_path, ndmin=1))
    annotated_epochs = len(labels)
    with tempfile.TemporaryDirectory(prefix="sleepnet_isruc_") as folder:
        edf = Path(folder) / (Path(psg_path).stem + ".edf")
        shutil.copyfile(psg_path, edf)
        header = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
        try:
            channels = select_channels(header.ch_names)
        finally:
            header.close()
        raw = mne.io.read_raw_edf(edf, include=channels, preload=True, verbose="ERROR")
        try:
            raw.reorder_channels(channels)
            units = [raw._orig_units.get(c, "") for c in channels]
            if not all(u in {"uV", "µV", "μV", "mV", "V"} for u in units):
                raise ValueError(f"ISRUC 电压单位无法转换为微伏: {units}")
            original_fs = float(raw.info["sfreq"])
            n_wave = int(np.floor((raw.n_times / original_fs + 1e-6) / 30))
            if abs(n_wave - len(labels)) > 1:
                raise ValueError(f"ISRUC 波形/标注相差超过一段，需核对对齐: {n_wave}/{len(labels)}")
            n = min(n_wave, len(labels))
            # MNE 重采样包含抗混叠处理；先处理连续波形，再切成 30 秒片段。
            raw.resample(100, verbose="ERROR")
            voltage = raw.get_data()[:, :n * 3000] * 1e6
            if channels == ["C3", "LOC", "A2"]:
                voltage = voltage[:2] - voltage[2:3]
            waveform = voltage.reshape(2, n, 3000)
        finally:
            raw.close()
    labels = labels[:n]
    indices = (np.flatnonzero(labels >= 0) if wake_minutes is None
               else selected_indices(labels, wake_minutes))
    record = save_record(output,
                        {key: waveform[i, indices, None, :] for i, key in enumerate(("eeg", "eog"))},
                        labels[indices], indices, {"eeg": 100, "eog": 100},
                        {"eeg": "uV", "eog": "uV"}, CLASS_NAMES, missing,
                        extra={"fs": np.array(100), "signal_unit": np.array("uV"),
                               "channel_names": np.array(CHANNELS if len(channels) == 3 else channels),
                               "source_channels": np.array(channels), "scorer": np.array(1)})
    return {**record, "subject": f"isruc1_{int(Path(psg_path).stem):03d}",
            "channels": channels, "scorer": 1, "original_fs": original_fs,
            "waveform_epochs": n_wave, "annotated_epochs": annotated_epochs,
            "excluded_invalid_epochs": int(np.sum(labels < 0)),
            "unlabelled_tail_epochs": max(0, n_wave - annotated_epochs),
            "labels_without_complete_waveform": max(0, annotated_epochs - n_wave)}
