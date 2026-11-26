"""EDF20/EDF78 分开实验；排列索引映射到按编号排序的受试者。"""
from pathlib import Path
import hashlib
import json
import numpy as np
from utils.project_paths import data_root, rebase_project_paths
from .records import subject_from_name

def data_fingerprints(files):
    """逐块计算数据文件的 SHA-256，不使用可能过期的时间戳缓存。"""
    result = {}
    for path in files:
        path = Path(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result[str(path.resolve())] = digest.hexdigest()
    return result



def verify_test_fingerprints(split):
    """评估前核对原测试记录，波形、标签和固定掩码均包含在文件哈希中。"""
    saved = split.get("data_sha256")
    if not saved:
        raise ValueError("检查点没有原始数据哈希，无法确认测试数据版本")
    files = split["test"]
    expected = {}
    for path in files:
        key = str(Path(path).resolve())
        if key not in saved:
            raise ValueError(f"检查点缺少测试文件哈希: {key}")
        if not Path(path).is_file():
            raise FileNotFoundError(f"原测试数据文件不存在: {path}")
        expected[key] = saved[key]
    current = data_fingerprints(files)
    changed = [path for path in expected if expected[path] != current[path]]
    if changed:
        raise ValueError(f"测试数据内容已改变，拒绝作为原实验重新评估: {changed}")
    return True


def verify_cv_versions(splits):
    """各折共用同一数据版本及受试者排列；不重复读取波形计算哈希。"""
    reference, *others = map(rebase_project_paths, splits)
    if not reference.get("data_sha256"):
        raise ValueError("交叉验证划分缺少数据哈希，无法核对数据版本")
    keys = ("dataset", "seed", "n_folds", "permutation_sha256", "subject_order")
    for split in others:
        if split.get("data_sha256") != reference["data_sha256"]:
            raise ValueError("交叉验证数据版本不一致，不能继续训练或合并不同版本的数据")
        if any(split.get(key) != reference.get(key) for key in keys):
            raise ValueError("交叉验证折数或受试者划分配置不一致")


def make_split(data_dir, fold=0, seed=2024, val_subjects=4, n_folds=None,
               permutation_path=None, dataset=None):
    pattern = {"isruc1": "isruc1_*.npz", "ucd": "ucddb*.npz", "mhr": "*.npz"}.get(dataset, "SC*.npz")
    files = sorted(Path(data_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"没有 {pattern} 数据: {data_dir}，请先预处理对应数据集")
    if dataset == "isruc1":
        expected_files = {f"isruc1_{i:03d}.npz" for i in range(1, 101)}
        actual_files = {p.name for p in files}
        all_files = {p.name for p in Path(data_dir).glob("*.npz")}
        if actual_files != expected_files or all_files != expected_files:
            raise ValueError("ISRUC-I 必须恰好有 100 名受试者的规范记录，不能混入副本或其他子集")
    if dataset in ("edf20", "edf78", "ucd", "mhr"):
        inventory = data_root() / "splits" / f"{dataset}_records.json"
        expected_files = set(json.loads(inventory.read_text(encoding="utf-8")))
        actual_files = {p.name for p in files}
        if dataset in ("ucd", "mhr") and {p.name for p in Path(data_dir).glob("*.npz")} != expected_files:
            raise ValueError(f"{dataset} 目录混入其他记录或缺少受试者")
        if actual_files != expected_files:
            raise ValueError(f"{dataset} 夜晚清单不完整或混入其他数据；缺少 {sorted(expected_files-actual_files)}；多出 {sorted(actual_files-expected_files)}")
    subjects = sorted({subject_from_name(p.name) for p in files})
    expected = {"edf20": 20, "edf78": 78, "isruc1": 100, "ucd": 25, "mhr": 31}.get(dataset)
    if expected is not None and len(subjects) != expected:
        raise ValueError(f"{dataset} 需要 {expected} 名受试者，当前目录有 {len(subjects)} 名")
    if dataset == "edf20" and subjects != [str(i) for i in range(400, 420)]:
        raise ValueError("EDF20 受试者必须为 SC400~SC419")
    n_folds = n_folds or len(subjects)
    if not 2 <= n_folds <= len(subjects) or not 0 <= fold < n_folds:
        raise ValueError(f"折数/折编号无效: folds={n_folds}, fold={fold}")
    digest = None
    if permutation_path is None:
        order = np.random.default_rng(seed).permutation(subjects).tolist()
    else:
        permutation = np.load(permutation_path, allow_pickle=False)
        if permutation.shape != (len(subjects),) or not np.issubdtype(permutation.dtype, np.integer) or not np.array_equal(np.sort(permutation), np.arange(len(subjects))):
            raise ValueError(f"受试者排列不是 0~{len(subjects)-1} 的完整置换: {permutation_path}")
        order = [subjects[int(i)] for i in permutation]
        digest = hashlib.sha256(Path(permutation_path).read_bytes()).hexdigest()
    metadata = {"dataset": dataset, "seed": seed, "n_folds": n_folds,
                "permutation_path": None if permutation_path is None else str(permutation_path),
                "permutation_sha256": digest, "subject_order": order}
    result = _assign_fold(files, metadata, fold, val_subjects)
    result["data_sha256"] = data_fingerprints(files)
    return result


def _assign_fold(files, metadata, fold, val_subjects):
    """在固定数据清单和受试者排列上构造一折，不重复读取波形。"""
    order = metadata["subject_order"]
    test = np.array_split(np.asarray(order), metadata["n_folds"])[fold].tolist()
    remaining = [s for s in order if s not in test]
    if not 1 <= val_subjects < len(remaining):
        raise ValueError("验证受试者数量必须为正且小于剩余受试者数量")
    val = np.random.default_rng(metadata["seed"] + 1000 + fold).choice(remaining, val_subjects, replace=False).tolist()
    train = [s for s in remaining if s not in val]
    result = {**metadata, "fold": fold, "subjects": {"train": train, "val": val, "test": test}}
    for key, group in result["subjects"].items():
        result[key] = [str(p.resolve()) for p in files if subject_from_name(p.name) in group]
    return result


def make_cv_splits(data_dir, seed=2024, val_subjects=4, n_folds=None,
                   permutation_path=None, dataset=None):
    """计算一次全部文件的哈希，以同一数据快照生成交叉验证划分。"""
    first = make_split(data_dir, 0, seed, val_subjects, n_folds, permutation_path, dataset)
    files = sorted(Path(path) for key in ("train", "val", "test") for path in first[key])
    metadata = {key: value for key, value in first.items()
                if key not in ("fold", "subjects", "train", "val", "test")}
    return [first] + [_assign_fold(files, metadata, fold, val_subjects)
                      for fold in range(1, first["n_folds"])]
