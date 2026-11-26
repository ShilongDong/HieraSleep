"""定位共享数据目录，并解析项目更名前的实验路径。"""
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = ROOT.parent / '00_SleepNet-TS-DKD-CAFD-Three-post-SKProto'
QUAN3_ROOT = ROOT.parent / 'HieraSleep-Prompt-Quan-3'


def data_root():
    if sys.platform == 'win32':
        default = Path(r'E:\ECG-EEG\HieraSleep\data')
    elif sys.platform == 'linux':
        default = Path('/mnt/data/EEG-ECG/data')
    else:
        default = ROOT / 'data'
    return Path(os.environ.get('HIERASLEEP_DATA_ROOT') or default).expanduser().resolve()


def project_path(value):
    path = Path(value)
    for previous_root in (LEGACY_ROOT, QUAN3_ROOT):
        if ROOT != previous_root and path.is_relative_to(previous_root):
            return ROOT / path.relative_to(previous_root)
    return path


def rebase_project_paths(value):
    """在内存中迁移配置、数据划分和原型库标识中的路径及哈希键。"""
    if isinstance(value, dict):
        return {rebase_project_paths(key): rebase_project_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rebase_project_paths(item) for item in value]
    if isinstance(value, str):
        path = Path(value)
        rebased = project_path(path)
        return str(rebased) if rebased != path else value
    return value
