"""所有有效片段合并统计，避免对批次或折指标简单平均。"""
import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix, classification_report

CLASS_NAMES = ["W", "N1", "N2", "N3", "REM"]

def classification_metrics(y, pred, class_names=None):
    class_names = CLASS_NAMES if class_names is None else class_names
    labels = list(range(len(class_names)))
    if len(y) == 0:
        raise ValueError("没有有效片段可评估")
    if not np.isin(y, labels).all() or not np.isin(pred, labels).all():
        raise ValueError("评价标签超出当前任务类别范围")
    kappa = float(cohen_kappa_score(y, pred, labels=labels))
    return {"epochs": len(y), "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "kappa": kappa if np.isfinite(kappa) else None,
            "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
            "classification_report": json.loads(json.dumps(classification_report(y, pred, labels=labels,
                      target_names=class_names, output_dict=True, zero_division=0)))}
