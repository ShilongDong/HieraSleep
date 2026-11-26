"""校验记录格式，将新格式及显式标注尺度的 CIM 信号统一到微伏。"""
from pathlib import Path
import re
import numpy as np

UNITS = {"uV": 1., "µV": 1., "μV": 1., "mV": 1e3, "V": 1e6}

def subject_from_name(name):
    stem = Path(name).stem
    if re.fullmatch(r"ucddb\d{3}", stem):
        return stem
    if re.fullmatch(r"\d+", stem):
        return "mhr_" + stem
    isruc = re.fullmatch(r"isruc1_(\d{3})\.npz", Path(name).name)
    if isruc:
        return "isruc1_" + isruc.group(1)
    match = re.match(r"SC(\d{3})", Path(name).name)
    if not match:
        raise ValueError(f"无法识别 Sleep-EDF 受试者编号: {name}")
    return match.group(1)

def integer_array(values, name):
    values = np.asarray(values)
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{name} 必须是有限整数，不允许截断小数")
    if values.size and (values.min() < np.iinfo(np.int64).min or values.max() >= 2**63):
        raise ValueError(f"{name} 超出 int64 范围")
    return values.reshape(-1).astype(np.int64)

def array_shape(z, key):
    # 只读 NPY 头，避免建立序列索引时解压整晚波形。
    with z.zip.open(key + ".npy") as stream:
        version = np.lib.format.read_magic(stream)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = reader(stream)
    if dtype.kind not in "iuf":
        raise ValueError(f"{key} 必须是实数波形")
    return shape

def record_metadata(z, require_labels=True):
    legacy = "eeg" not in z and "x_EEG" in z
    keys = ("x_EEG", "x_EOG") if legacy else ("eeg", "eog")
    shapes = [array_shape(z, key) for key in keys]
    for shape in shapes:
        if len(shape) not in (2, 3, 4) or shape[-1] != 3000 or (len(shape) >= 3 and shape[-2] != 1):
            raise ValueError(f"不支持的波形形状 {shape}，需要 [N,3000]、[N,1,3000] 或 [N,T,1,3000]")
    if shapes[0] != shapes[1]:
        raise ValueError("EEG/EOG 形状不一致")
    n = int(np.prod(shapes[0]) // 3000)
    if n == 0 or "fs" not in z or float(z["fs"]) != 100:
        raise ValueError("记录必须非空且显式标注 fs=100")
    if legacy:
        if "signal_scale" not in z or not np.isfinite(float(z["signal_scale"])) or float(z["signal_scale"]) <= 0:
            raise ValueError("CIM 记录必须显式提供正的 signal_scale")
        factor = 1e6 / float(z["signal_scale"])
    else:
        if "signal_unit" not in z or str(z["signal_unit"].item()) not in UNITS:
            raise ValueError("必须提供支持的 signal_unit: uV、mV 或 V")
        factor = UNITS[str(z["signal_unit"].item())]
    if require_labels:
        if "y" not in z:
            raise ValueError("训练/评估记录必须提供 y；无标签记录请用于 predict.py")
        y = integer_array(z["y"], "标签")
        if len(y) != n or not np.isin(y, np.arange(5)).all():
            raise ValueError("标签数量必须与片段一致，且属于 0~4")
    else:
        y = np.full(n, -100, dtype=np.int64)
    idx = integer_array(z["epoch_indices"], "片段索引") if "epoch_indices" in z else np.arange(n)
    if len(idx) != n or np.any(idx < 0) or np.any(np.diff(idx) <= 0):
        raise ValueError("片段索引必须非负、严格递增且与波形长度一致")
    return keys, factor, y, idx

def read_record(path, require_labels=True):
    with np.load(path, allow_pickle=False) as z:
        keys, factor, y, idx = record_metadata(z, require_labels)
        signals = [z[key].reshape(-1, 1, 3000).astype(np.float32) * factor for key in keys]
        if not all(np.isfinite(x).all() for x in signals):
            raise ValueError(f"非有限信号或单位换算溢出: {path}")
        return signals[0], signals[1], y, idx


def multimodal_metadata(z, dataset=None, require_labels=True):
    """新增数据集严格按任务核对形状、单位和类别，EDF 路径保持兼容。"""
    from .tasks import task_spec
    import json
    shapes, classes = task_spec(dataset)
    if dataset not in ("ucd", "mhr"):
        _, _, y, idx = record_metadata(z, require_labels)
        return shapes, classes, y, idx
    if list(z["modalities"]) != list(shapes) or list(z["class_names"]) != classes:
        raise ValueError("记录的模态顺序或类别与任务不一致")
    units = json.loads(str(z["signal_units"].item()))
    n = None
    for key, shape in shapes.items():
        actual = array_shape(z, key)
        if len(actual) != 3 or tuple(actual[1:]) != shape or actual[0] < 1:
            raise ValueError(f"{key} 应为 [N,{shape[0]},{shape[1]}]，实际 {actual}")
        if n is not None and n != actual[0]:
            raise ValueError("各模态片段数不一致")
        n = actual[0]
        if float(z[f"{key}_fs"]) != shape[1] / 30 or float(z["epoch_seconds"]) != 30:
            raise ValueError("采样率或片段时长与任务不一致")
        allowed = (set(UNITS) | {"EDF_NV"}) if dataset == "ucd" else ({"g"} if key == "motion" else {"bpm"})
        if units.get(key) not in allowed:
            raise ValueError(f"{key} 单位不正确: {units.get(key)}")
    if dataset == "ucd" and len(set(units.values())) != 1:
        raise ValueError("UCD 三模态单位必须一致")
    y = integer_array(z["y"], "标签") if require_labels else np.full(n, -100, dtype=np.int64)
    idx = integer_array(z["epoch_indices"], "片段索引")
    if len(y) != n or (require_labels and not np.isin(y, range(len(classes))).all()):
        raise ValueError("标签数量或类别不正确")
    if len(idx) != n or np.any(idx < 0) or np.any(np.diff(idx) <= 0):
        raise ValueError("片段索引必须与波形数量一致且严格递增")
    return shapes, classes, y, idx


def read_signals(path, dataset=None, require_labels=True):
    if dataset not in ("ucd", "mhr"):
        eeg, eog, y, idx = read_record(path, require_labels)
        return {"eeg": eeg, "eog": eog}, y, idx
    import json
    with np.load(path, allow_pickle=False) as z:
        shapes, _, y, idx = multimodal_metadata(z, dataset, require_labels)
        units = json.loads(str(z["signal_units"].item()))
        signals = {key: z[key].astype(np.float32) * UNITS.get(units[key], 1.) for key in shapes}
        if not all(np.isfinite(x).all() for x in signals.values()):
            raise ValueError(f"记录包含非有限波形: {path}")
    return signals, y, idx
