"""SVUH-UCD：EDF(.rec) 的 EEG/EOG/EMG 转换，R&K 标签映射为五类。

官方映射：https://physionet.org/content/ucddb/1.0.0/
原文件单位 NV 非标准且校准范围为 0~1，保留 EDF 物理值，不能宣称是微伏。
"""
from pathlib import Path
import shutil
import tempfile
import mne
import numpy as np
from .common import save_record, stage_codes
from .sleep_edf import selected_indices

CLASS_NAMES = ("W", "N1", "N2", "N3", "REM")
# 本地 ucddb008/024 还出现官方未定义的 8，作为未知片段排除，不猜测类别。
STAGE_MAP = {0: 0, 1: 4, 2: 1, 3: 2, 4: 3, 5: 3, 6: -100, 7: -100, 8: -100}


def map_labels(codes):
    codes = stage_codes(codes)
    if not np.isin(codes, list(STAGE_MAP)).all():
        raise ValueError("UCD 标签必须属于 0~8；6、7、8 按无效片段处理")
    return np.array([STAGE_MAP[int(code)] for code in codes], dtype=np.int64)


def find_pairs(raw_dir):
    root = Path(raw_dir)
    if (root / "files").is_dir():
        root = root / "files"
    records = sorted(root.glob("ucddb*.rec"))
    if not records:
        raise FileNotFoundError(f"未找到 UCD PSG .rec: {root}")
    pairs = []
    for record in records:
        labels = record.with_name(record.stem + "_stage.txt")
        if not labels.is_file():
            raise FileNotFoundError(labels)
        pairs.append((record, labels))
    return pairs


def prepare_record(psg_path, label_path, output, missing=None, wake_minutes=None,
                   eeg_channel="C3A2", eog_channel="Lefteye", emg_channel="EMG"):
    channels = [eeg_channel, eog_channel, emg_channel]
    if len(set(channels)) != 3:
        raise ValueError("EEG、EOG、EMG 必须选择不同通道")
    codes = stage_codes(np.loadtxt(label_path, ndmin=1))
    labels = map_labels(codes)
    annotated_epochs = len(labels)
    # MNE 按扩展名拒绝 .rec；临时复制为 .edf，不更名或修改用户的原文件。
    with tempfile.TemporaryDirectory(prefix="sleepnet_ucd_") as folder:
        edf = Path(folder) / (Path(psg_path).stem + ".edf")
        shutil.copyfile(psg_path, edf)
        raw = mne.io.read_raw_edf(edf, include=channels, preload=True, verbose="ERROR")
        try:
            raw.reorder_channels(channels)
            header_units = [raw._orig_units.get(channel, "") for channel in channels]
            known_units = {"uV", "µV", "μV", "mV", "V"}
            if all(unit in known_units for unit in header_units):
                unit, factor = "uV", 1e6  # MNE 对已知电压单位返回伏特。
            elif all(unit == "NV" for unit in header_units):
                unit, factor = "EDF_NV", 1.0
            else:
                raise ValueError(f"无法统一 UCD 电压单位: {header_units}")
            duration = raw.n_times / raw.info["sfreq"]
            n_wave = int(np.floor((duration + 1e-6) / 30))
            # 部分整 30 秒记录未标注最后一段；只去掉尾部，不平移标签。
            if abs(n_wave - len(labels)) > 1:
                raise ValueError(f"PSG/标签长度相差超过一段: {n_wave}/{len(labels)}")
            n = min(n_wave, len(labels))
            original_rate = raw.info["sfreq"]
            raw.resample(100, verbose="ERROR")
            waveform = raw.get_data()[:, :n * 3000] * factor
        finally:
            raw.close()
    labels = labels[:n]
    indices = (np.flatnonzero(labels >= 0) if wake_minutes is None
               else selected_indices(labels, wake_minutes))
    waveform = waveform.reshape(3, n, 3000)
    signals = {key: waveform[i, indices, None, :] for i, key in enumerate(("eeg", "eog", "emg"))}
    record = save_record(output, signals, labels[indices], indices,
                         {key: 100 for key in signals}, {key: unit for key in signals},
                         CLASS_NAMES, missing, extra={"fs": np.array(100),
                         "signal_unit": np.array(unit), "channel_names": np.array(channels)})
    return {**record, "subject": Path(psg_path).stem,
            "channels": channels, "unit": unit, "original_fs": original_rate,
            "waveform_epochs": n_wave, "annotated_epochs": annotated_epochs,
            "excluded_invalid_epochs": int(np.sum(labels < 0)),
            "undefined_stage8_epochs": int(np.sum(codes == 8)),
            "unlabelled_tail_epochs": max(0, n_wave - annotated_epochs),
            "labels_without_complete_waveform": max(0, annotated_epochs - n_wave)}
