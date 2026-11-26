"""数据集输入形状和类别定义；采样率保持各模态实际预处理设置。"""
def task_spec(dataset=None):
    if dataset == "ucd":
        return {"eeg": (1, 3000), "eog": (1, 3000), "emg": (1, 3000)}, ["W", "N1", "N2", "N3", "REM"]
    if dataset == "mhr":
        return {"motion": (3, 1500), "heart_rate": (1, 30)}, ["W", "NREM", "REM"]
    if dataset not in (None, "edf20", "edf78", "isruc1"):
        raise ValueError(f"不支持的数据集: {dataset}")
    return {"eeg": (1, 3000), "eog": (1, 3000)}, ["W", "N1", "N2", "N3", "REM"]
