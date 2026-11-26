"""连续片段组序列；夜间边界和未知标签断点不跨越，尾部填充不计入损失。"""
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import Dataset
from .records import read_signals, multimodal_metadata
from .tasks import task_spec
from .missing import read_missing_mask, validate_missing

def sequence_ranges(indices, length):
    cuts = np.r_[0, np.flatnonzero(np.diff(indices) != 1) + 1, len(indices)]
    return [(start, min(start + length, stop)) for left, stop in zip(cuts[:-1], cuts[1:])
            for start in range(int(left), int(stop), length)]

def fit_statistics(files, dataset=None, missing=None):
    shapes, classes = task_spec(dataset)
    counts = np.zeros(len(classes), dtype=np.int64)
    moments = {key: [0, 0., 0.] for key in shapes}
    for path in files:
        signals, y, _ = read_signals(path, dataset)
        counts += np.bincount(y, minlength=len(classes))
        mask = None
        if missing is not None:
            with np.load(path, allow_pickle=False) as z:
                mask = read_missing_mask(z, len(y), missing, list(shapes))
        for column, (key, x) in enumerate(signals.items()):
            if mask is not None:
                x = x[mask[:, column].astype(bool)]
            n, total, square = moments[key]
            moments[key] = [n + x.size, total + np.sum(x, dtype=np.float64),
                            square + np.sum(np.square(x, dtype=np.float64), dtype=np.float64)]
    stats = {}
    for key, (n, total, square) in moments.items():
        if n == 0:
            raise ValueError(f"训练集的 {key} 没有可用波形，无法拟合归一化")
        mean = float(total / n)
        stats[key] = {"mean": mean, "std": max(float(np.sqrt(max(square / n - mean * mean, 0))), 1e-8)}
    return stats, counts

class SleepDataset(Dataset):
    def __init__(self, files, stats, seq_len=25, cache_size=2, require_labels=True, missing=None, dataset=None):
        self.dataset = dataset
        self.shapes, self.class_names = task_spec(dataset)
        self.files, self.stats, self.seq_len = list(files), stats, seq_len
        self.cache_size = cache_size
        self.require_labels = require_labels
        self.cache = OrderedDict()
        self.items = []
        validate_missing(missing)
        self.missing_masks = []
        for file_id, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as z:
                _, _, _, idx = multimodal_metadata(z, dataset, require_labels)
                # 从预处理文件选择固定掩码，训练期间不再生成。
                self.missing_masks.append(None if missing is None else read_missing_mask(z, len(idx), missing, list(self.shapes)))
            self.items += [(file_id, a, b) for a, b in sequence_ranges(idx, seq_len)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, item):
        file_id, start, stop = self.items[item]
        if file_id not in self.cache:
            self.cache[file_id] = read_signals(self.files[file_id], self.dataset, self.require_labels)
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(file_id)
        signals, y, indices = self.cache[file_id]
        count = stop - start
        result = {}
        for key, x in signals.items():
            padded = np.zeros((self.seq_len, *self.shapes[key]), dtype=np.float32)
            padded[:count] = (x[start:stop] - self.stats[key]["mean"]) / self.stats[key]["std"]
            result[key] = torch.from_numpy(padded)
        labels = np.full(self.seq_len, -100, dtype=np.int64)
        labels[:count] = y[start:stop]
        result["labels"] = torch.from_numpy(labels)
        result["length"] = count
        epoch_indices = np.full(self.seq_len, -1, dtype=np.int64)
        epoch_indices[:count] = indices[start:stop]
        result['epoch_indices'] = torch.from_numpy(epoch_indices)
        if self.missing_masks[file_id] is not None:
            mask = np.zeros((self.seq_len, len(self.shapes)), dtype=np.float32)
            mask[:count] = self.missing_masks[file_id][start:stop]
            result["modality_mask"] = torch.from_numpy(mask)
        return result
