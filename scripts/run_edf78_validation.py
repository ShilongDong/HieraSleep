"""按配置折数运行 EDF78 100 轮实验，保留日志并核验最终结果。"""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.config import read_config, save_json
from data_loader.records import read_record
from data_loader.splits import data_fingerprints
from evaluation.metrics import classification_metrics
from train import new_run_directory


def check_results(run, data_report):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    n_folds = cfg["n_folds"]
    expected_hashes = data_report["data_sha256"]
    combined_y, combined_pred, summaries = [], [], []
    directories = sorted(run.glob("fold_*"))
    assert len(directories) == n_folds, f"需要完整的 {n_folds} 折结果"
    tested = []
    for fold, directory in enumerate(directories):
        assert directory.name == f"fold_{fold:02d}"
        history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
        assert [item["epoch"] for item in history] == list(range(1,101)), "每折必须完成 100 轮"
        checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
        best = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        assert checkpoint["epoch"] == 100 and checkpoint["history"] == history
        assert not checkpoint["smoke_test"] and checkpoint["max_train_batches"] is None and checkpoint["max_eval_batches"] is None
        assert checkpoint["split"]["data_sha256"] == expected_hashes, "训练数据版本与预处理核对记录不同"
        split = checkpoint["split"]
        assert split["fold"] == fold and split["n_folds"] == n_folds, "检查点折数与实验配置不一致"
        counts = {key:sum(len(read_record(path)[2]) for path in split[key]) for key in ("train","val","test")}
        for item in history:
            for key in ("train","val"):
                assert item[key]["epochs"] == counts[key] and not item[key]["partial_evaluation"]
                assert all(math.isfinite(item[key][metric]) for metric in ("loss","accuracy","macro_f1"))
        best_item = max(history, key=lambda item:item["val"]["macro_f1"])
        assert best["epoch"] == checkpoint["best_epoch"] == best_item["epoch"]
        test = json.loads((directory / "test_metrics.json").read_text(encoding="utf-8"))
        assert test["epochs"] == counts["test"] and not test["partial_evaluation"] and not test["smoke_test"]
        with np.load(directory / "test_predictions.npz", allow_pickle=False) as z:
            y, pred = z["y"].copy(), z["pred"].copy()
        truth = np.concatenate([read_record(path)[2] for path in split["test"]])
        np.testing.assert_array_equal(y, truth)
        assert len(pred) == len(y) and np.isin(pred, np.arange(5)).all()
        measured = classification_metrics(y, pred)
        for key in ("accuracy", "macro_f1", "kappa"):
            assert test[key] == measured[key]
        combined_y.append(y); combined_pred.append(pred)
        tested.extend(split["subjects"]["test"])
        summaries.append({"fold":fold,"epochs_trained":100,"best_epoch":best["epoch"],"test":test})
    assert len(tested) == len(set(tested)) == 78
    assert sum(len(y) for y in combined_y) == data_report["epochs"]
    metrics = classification_metrics(np.concatenate(combined_y), np.concatenate(combined_pred))
    aggregate = json.loads((run / "cv_metrics.json").read_text(encoding="utf-8"))
    assert aggregate["smoke_test"] is False
    for key, value in metrics.items():
        assert aggregate[key] == value, f"汇总指标不一致: {key}"
    return {"status":"passed", "folds":n_folds, "epochs_per_fold":100, "data_epochs":data_report["epochs"],
            "metrics":metrics, "fold_results":summaries}


def main():
    report_path = ROOT / "outputs/edf78/preprocessing_validation.json"
    data_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert data_report["status"] == "passed"
    cfg = read_config(ROOT / "configs/edf78_teacher.json")
    assert cfg["epochs"] == 100 and cfg["early_stopping"] is False
    assert type(cfg["n_folds"]) is int and 2 <= cfg["n_folds"] <= 78, "EDF78 折数必须为 2~78 的整数"
    assert data_fingerprints(sorted(Path(cfg["data_dir"]).glob("SC*.npz"))) == data_report["data_sha256"], "数据已变化，请重新运行预处理验证"
    name = "full_validation_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run = new_run_directory(cfg, "both", name)
    status_path = ROOT / "outputs/edf78/validation_status.json"
    status = {"status":"running", "pid":os.getpid(), "run_dir":str(run),
              "started":datetime.now().isoformat(), "epochs_per_fold":100,"folds":cfg["n_folds"]}
    save_json(status_path, status)
    started = time.monotonic()
    log_path = ROOT / "outputs/edf78" / (name + ".log")
    command = [sys.executable,"-B","-u",str(ROOT/"train.py"),"--config",str(ROOT/"configs/edf78_teacher.json"),
               "--mode","both","--all-folds","--epochs","100","--run-name",name]
    process = None
    try:
        environment = {**os.environ,"PYTHONIOENCODING":"utf-8"}
        with log_path.open("w",encoding="utf-8",buffering=1) as log:
            process = subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                       text=True,encoding="utf-8",env=environment)
            status.update(training_pid=process.pid,log=str(log_path))
            save_json(status_path,status)
            for line in process.stdout:
                message = datetime.now().isoformat(timespec="seconds") + " " + line.rstrip()
                log.write(message+"\n")
                print(message,flush=True)
                match = re.search(r"fold=(\d+) epoch=(\d+)",line)
                if match:
                    status.update(current_fold=int(match[1]),completed_epochs_in_fold=int(match[2]),
                                  updated=datetime.now().isoformat(),elapsed_seconds=time.monotonic()-started)
                    save_json(status_path,status)
            code = process.wait()
        if code:
            raise RuntimeError(f"训练退出码 {code}；查看日志 {log_path}")
        status.update(status="checking_results",updated=datetime.now().isoformat())
        save_json(status_path,status)
        result = check_results(run,data_report)
        result["elapsed_seconds"] = time.monotonic()-started
        save_json(run/"full_validation.json",result)
        status.update(status="passed",finished=datetime.now().isoformat(),
                      elapsed_seconds=result["elapsed_seconds"],result=str(run/"full_validation.json"),metrics=result["metrics"])
        save_json(status_path,status)
        print("完整验证通过: "+str(run/"full_validation.json"),flush=True)
    except BaseException as error:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait()
        status.update(status="failed",error=str(error),updated=datetime.now().isoformat())
        save_json(status_path,status)
        raise


if __name__ == "__main__":
    main()
