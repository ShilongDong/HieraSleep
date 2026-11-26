"""只读规划交叉验证恢复：跳过完成折，恢复中断折，继续尚未开始的折。"""
from pathlib import Path
import json
import torch
from utils.config import validate_model_protocol
from utils.project_paths import project_path, rebase_project_paths
from data_loader.splits import make_cv_splits
from .completion import completion_reason


def unstarted_fold_metadata(directory, cfg=None, mode=None, max_train_batches=None, max_eval_batches=None):
    """只允许复用尚无已提交权重/历史的初始化目录，不删除或移动现有文件。"""
    directory = Path(directory)
    allowed = {'split.json', 'normalization.json', 'experiment.json', 'missing_masks.npz', 'last.pt.tmp'}
    if any(path.is_dir() or path.name not in allowed for path in directory.iterdir()):
        raise FileNotFoundError(f"已有折目录缺少 last.pt，但包含权重、历史或其他结果，不能自动重启: {directory}")
    path = directory / 'experiment.json'
    metadata = rebase_project_paths(json.loads(path.read_text(encoding='utf-8'))) if path.is_file() else None
    if metadata is not None and cfg is not None:
        saved_config = {key: value for key, value in metadata['config'].items() if key not in ('epochs', 'device')}
        current_config = {key: value for key, value in cfg.items() if key not in ('epochs', 'device')}
        if saved_config != current_config or metadata['model_args']['mode'] != mode:
            raise ValueError(f"首轮重启的配置或模式与初始化记录不一致: {directory}")
        if (metadata.get('max_train_batches'), metadata.get('max_eval_batches')) != (max_train_batches, max_eval_batches):
            raise ValueError(f"首轮重启的批次数限制必须与原实验一致: {directory}")
    return metadata


def plan_cv_resume(cfg, mode, run_dir, resume, max_train_batches=None, max_eval_batches=None):
    validate_model_protocol(cfg.get("model", {}))
    if cfg.get('distillation', {}).get('interaction_distillation'):
        raise ValueError('MID实验不能在当前版本切换目标续训；请使用当前配置新建实验')
    if (cfg.get('student_ema') or {}).get('enabled', False):
        raise ValueError('EMA已移除，旧EMA实验不能按普通学生续训；请使用当前配置新建实验')
    run_dir, resume = project_path(run_dir), project_path(resume)
    cfg = rebase_project_paths(cfg)
    if resume.name != "last.pt" or resume.parent.parent.resolve() != run_dir.resolve():
        raise ValueError("交叉验证续训请指定原实验 fold_XX/last.pt")
    plan, saved_splits = [], []
    resume_found = False
    for fold in range(cfg["n_folds"]):
        directory = run_dir / f"fold_{fold:02d}"
        checkpoint = directory / "last.pt"
        if not directory.exists():
            plan.append((fold, None, "new"))
            continue
        if not checkpoint.is_file():
            metadata = unstarted_fold_metadata(directory, cfg, mode, max_train_batches, max_eval_batches)
            split_path = directory / 'split.json'
            saved = metadata['split'] if metadata is not None else (
                rebase_project_paths(json.loads(split_path.read_text(encoding='utf-8'))) if split_path.is_file() else None)
            if saved is not None:
                if saved['fold'] != fold:
                    raise ValueError(f"初始化目录的折编号不一致: {directory}")
                saved_splits.append((fold, saved, split_path))
            resume_found |= checkpoint.resolve() == resume.resolve()
            plan.append((fold, None, 'restart'))
            continue
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        ck["config"] = rebase_project_paths(ck["config"])
        ck["split"] = rebase_project_paths(ck["split"])
        validate_model_protocol(ck["model_args"])
        required = ("optimizer_state", "scheduler_state", "rng", "history", "best_score", "best_epoch")
        if any(key not in ck for key in required):
            raise ValueError(f"检查点缺少完整续训状态: {checkpoint}")
        if ck["split"]["fold"] != fold or ck["model_args"]["mode"] != mode:
            raise ValueError(f"检查点的模式或折编号不一致: {checkpoint}")
        if ({k: v for k, v in ck["config"].items() if k not in ("epochs", "device")}
                != {k: v for k, v in cfg.items() if k not in ("epochs", "device")}):
            raise ValueError(f"续训配置不一致，只允许修改 epochs 和 device: {checkpoint}")
        if (ck.get("max_train_batches"), ck.get("max_eval_batches")) != (max_train_batches, max_eval_batches):
            raise ValueError(f"续训批次数限制必须与原实验一致: {checkpoint}")
        if cfg.get('model', {}).get('architecture') == 'resnet_perceiver_student' and 'teacher_snapshot' not in ck:
            raise ValueError(f"学生检查点缺少固定教师快照: {checkpoint}")
        if ck['epoch'] > 0 and not (directory / "best.pt").is_file():
            raise FileNotFoundError(f"原实验缺少 best.pt: {directory}")
        if ck["epoch"] > cfg["epochs"]:
            raise ValueError(f"目标轮数小于已完成轮数: {checkpoint}")
        if not ck["split"].get("data_sha256"):
            raise ValueError(f"检查点没有数据内容哈希，无法验证原实验数据，不能继续交叉验证: {checkpoint}")
        saved_splits.append((fold, ck["split"], checkpoint))
        resume_found |= checkpoint.resolve() == resume.resolve()
        complete = False
        metrics_path = directory / "test_metrics.json"
        if completion_reason(ck, cfg['epochs']) is not None and metrics_path.is_file() and (directory / "test_predictions.npz").is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            # 最佳轮次不变也可能是延长训练前的旧测试；此时应恢复并补做测试。
            complete = (metrics.get("epochs_trained") == ck["epoch"]
                        and metrics.get("best_epoch") == ck["best_epoch"]
                        and metrics.get("checkpoint_epoch") == ck["best_epoch"])
        plan.append((fold, checkpoint, "skip" if complete else "resume"))
    if not resume_found:
        raise ValueError("指定检查点不属于当前交叉验证折")
    # 完成折也必须核对；校验通过前不开始任何折、不改写实验记录。
    current_splits = make_cv_splits(cfg["data_dir"], cfg["seed"], cfg["val_subjects"],
                                    cfg["n_folds"], cfg["permutation_path"], cfg["dataset"])
    for fold, saved, checkpoint in saved_splits:
        current = current_splits[fold]
        if current["data_sha256"] != saved["data_sha256"]:
            changed = sorted(path for path in set(current["data_sha256"]) | set(saved["data_sha256"])
                             if current["data_sha256"].get(path) != saved["data_sha256"].get(path))
            raise ValueError(f"交叉验证续训数据文件内容或路径已改变: {changed}；检查点: {checkpoint}")
        if current != saved:
            raise ValueError(f"交叉验证续训数据划分或排列已改变: {checkpoint}")
    return plan
