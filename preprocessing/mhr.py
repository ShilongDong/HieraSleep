"""MHR：按相对 PSG 起点的秒时间戳对齐运动和心率，生成三分类片段。

官方格式：https://physionet.org/content/sleep-accel/1.0.0/
只在足够近的实测点之间插值，不外推、不跨越长采集空档。
"""
from pathlib import Path
import numpy as np
from .common import save_record, stage_codes
from .sleep_edf import selected_indices

CLASS_NAMES = ("W", "NREM", "REM")


def map_labels(codes):
    codes = stage_codes(codes)
    if not np.isin(codes, (-1, 0, 1, 2, 3, 4, 5)).all():
        raise ValueError("MHR 原始标签必须属于 -1 或 0~5")
    # 三份本地标注含阶段4；三分类将全部非REM阶段1~4合并为NREM。
    return np.array([{-1: -100, 0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 2}[int(x)]
                     for x in codes], dtype=np.int64)


def find_records(raw_dir):
    root = Path(raw_dir)
    paths = sorted((root / "labels").glob("*_labeled_sleep.txt"))
    if not paths:
        raise FileNotFoundError(f"未找到 MHR labels: {root}")
    records = []
    for label in paths:
        subject = label.name.removesuffix("_labeled_sleep.txt")
        motion = root / "motion" / f"{subject}_acceleration.txt"
        hr = root / "heart_rate" / f"{subject}_heartrate.txt"
        for path in (motion, hr):
            if not path.is_file():
                raise FileNotFoundError(path)
        records.append((motion, hr, label))
    return records


def load_signal(path, columns, delimiter=None):
    values = np.loadtxt(path, delimiter=delimiter, ndmin=2)
    if values.shape[1] != columns or not np.isfinite(values).all():
        raise ValueError(f"{path} 需要 {columns} 列有限数值")
    values = values[np.argsort(values[:, 0], kind="stable")]
    # 重复时间戳取均值，避免插值位置依赖文件中重复行的顺序。
    times, inverse, counts = np.unique(values[:, 0], return_inverse=True, return_counts=True)
    result = np.zeros((len(times), columns - 1), dtype=np.float64)
    np.add.at(result, inverse, values[:, 1:])
    result /= counts[:, None]
    if len(times) < 2:
        raise ValueError(f"{path} 至少需要两个不同时间戳")
    return times, result


def resample_epochs(times, values, starts, fs, max_gap):
    """返回 [N,C,30*fs] 及逐采样点的真实覆盖标记。"""
    if type(fs) is not int or fs < 1 or not np.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("采样率必须是正整数，最大插值间隔必须是有限正数")
    targets = np.asarray(starts)[:, None] + np.arange(30 * fs)[None, :] / fs
    flat = targets.ravel()
    right = np.searchsorted(times, flat, side="left")
    clipped = np.clip(right, 0, len(times) - 1)
    exact = np.isclose(times[clipped], flat, rtol=0, atol=1e-7)
    left = np.clip(right - 1, 0, len(times) - 1)
    valid = exact | ((right > 0) & (right < len(times)) &
                     (times[clipped] - times[left] <= max_gap))
    interpolated = np.stack([np.interp(flat, times, values[:, channel])
                             for channel in range(values.shape[1])], axis=1)
    interpolated[~valid] = 0  # 无效占位只在随后被排除的片段中，不输出为完整数据。
    signals = interpolated.reshape(len(starts), 30 * fs, -1).transpose(0, 2, 1)
    return signals, valid.reshape(len(starts), 30 * fs)


def prepare_record(motion_path, hr_path, label_path, output, missing=None,
                   wake_minutes=None, motion_fs=50, hr_fs=1,
                   motion_max_gap=1.0, hr_max_gap=60.0):
    table = np.loadtxt(label_path, ndmin=2)
    if table.shape[1] != 2 or not np.isfinite(table).all():
        raise ValueError("MHR 标签需要时间戳、阶段两列")
    starts = table[:, 0]
    indices = stage_codes(starts / 30)
    if np.any(indices < 0) or np.any(np.diff(indices) <= 0):
        raise ValueError("MHR 标签必须按非负 30 秒边界严格递增")
    labels = map_labels(table[:, 1])
    mt, mv = load_signal(motion_path, 4)
    ht, hv = load_signal(hr_path, 2, delimiter=",")
    if np.any(hv <= 0):
        raise ValueError("MHR 心率必须为正数")
    motion, motion_valid = resample_epochs(mt, mv, starts, motion_fs, motion_max_gap)
    hr, hr_valid = resample_epochs(ht, hv, starts, hr_fs, hr_max_gap)
    # 完整模态基线仅输出两个模态均有可靠覆盖的整段。
    covered = motion_valid.all(1) & hr_valid.all(1)
    keep = (labels >= 0) & covered
    if wake_minutes is not None:
        # NREM 和 REM 都是非清醒；先按原始时间轴裁剪，再处理采集空档。
        bounded = np.zeros(len(labels), dtype=bool)
        full_labels = np.full(int(indices[-1]) + 1, -100, dtype=np.int64)
        full_labels[indices] = labels
        selected = selected_indices(full_labels, wake_minutes)
        bounded[:] = np.isin(indices, selected)
        keep &= bounded
    signals = {"motion": motion[keep], "heart_rate": hr[keep]}
    record = save_record(output, signals, labels[keep], indices[keep],
                         {"motion": motion_fs, "heart_rate": hr_fs},
                         {"motion": "g", "heart_rate": "bpm"}, CLASS_NAMES, missing,
                         extra={"motion_axes": np.array(["x", "y", "z"])})
    return {**record, "subject": Path(label_path).name.removesuffix("_labeled_sleep.txt"),
            "annotated_epochs": len(labels), "excluded_invalid_epochs": int(np.sum(labels < 0)),
            "excluded_uncovered_epochs": int(np.sum((labels >= 0) & ~covered)),
            "motion_fs": motion_fs, "heart_rate_fs": hr_fs,
            "motion_max_gap_seconds": motion_max_gap, "heart_rate_max_gap_seconds": hr_max_gap}
