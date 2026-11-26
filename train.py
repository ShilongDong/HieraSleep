"""训练入口；默认只训练一折，交叉验证由 --all-folds 显式启动。"""
import argparse
import json
from datetime import datetime
from pathlib import Path
import numpy as np
from utils.config import (ROOT, read_config, save_json, validate_model_protocol,
                          validate_training_config, SUPPORTED_ARCHITECTURES, PAIRED_TRAINING_VIEWS,
                          SCKD_DKD_GATE, DISTILLATION_MODULE_NAMES, BASELINE_ARCHITECTURE,
                          teacher_reliability_name)
from utils.project_paths import project_path, rebase_project_paths
from training.experiment import train_fold, resolve_device
from training.conditions import method_name, completion_name, distillation_names
from training.modal_distillation import modal_enabled, modal_prototype_name
from training.local_response import local_response_enabled
from evaluation.metrics import classification_metrics
import torch

DEFAULT_CONFIG = ROOT / "configs/edf20_teacher.json"

def override_missing(cfg, rate=None, chunk_epochs=None, seed=None):
    """命令行覆盖缺失参数；完整波形共用，掩码从预处理文件读取。"""
    if any(value is not None for value in (rate, chunk_epochs, seed)):
        missing = dict(cfg.get("missing") or {
            "strategy": "cim_nested_v1", "rate": 0.5,
            "chunk_epochs": 25, "seed": cfg["seed"]})
        for key, value in (("rate", rate), ("chunk_epochs", chunk_epochs), ("seed", seed)):
            if value is not None:
                missing[key] = value
        from data_loader.missing import validate_missing
        validate_missing(missing)
        cfg["missing"] = missing
    return cfg

def override_gpu(cfg, gpu=None):
    """命令行 GPU 编号覆盖配置，并提前检查设备可用性。"""
    if gpu is not None:
        cfg["device"] = str(resolve_device(f"cuda:{gpu}"))
    return cfg


def select_distillation_modules(cfg, modules):
    """none 转为独立基线，其余组合沿用学生训练并关闭未选损失。"""
    selected = set(modules)
    if 'none' in selected and len(selected) > 1:
        raise ValueError('--distill-modules none 必须单独使用')
    settings = cfg.get('distillation', {})
    semantic = settings.get('temporal_prototype_distillation')
    if (cfg['model'].get('architecture') != 'resnet_perceiver_student'
            or settings.get('module_names') != DISTILLATION_MODULE_NAMES or not semantic):
        raise ValueError('--distill-modules 仅用于带 FRD、CCD、DPD 的 HieraSleep 学生配置')
    if selected == {'none'}:
        cfg['model'].update(architecture=BASELINE_ARCHITECTURE, compensation=False,
                            auxiliary_classification=False)
        cfg['model'].pop('completion', None)
        cfg['model'].pop('local_readout', None)
        del cfg['distillation']
        cfg.pop('student_loss', None)
        return
    for module, section, key in (('frd', settings, 'feature_weight'),
                                 ('ccd', semantic, 'weight'),
                                 ('dpd', settings, 'prediction_weight')):
        if module not in selected:
            section[key] = 0.
        elif section[key] == 0:
            raise ValueError(f'{module.upper()} 在配置中的权重为 0，请使用带正权重的学生配置')


def new_run_name(cfg, mode, custom=None):
    """所有新实验带方法名；同名目录通过排他创建拒绝覆盖。"""
    if custom is not None and (Path(custom).name != custom or custom in (".", "..")):
        raise ValueError("run-name 必须是目录名")
    validate_model_protocol(cfg.get("model", {}))
    rate = (cfg.get("missing") or {}).get("rate", 0)
    enabled = cfg.get("model", {}).get("apply_modality_mask", False)
    label = mode
    if enabled:
        label = "CIMMask_" + label
    if enabled and rate == 0:
        label += "_rho0"
    suffix = custom or f"{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if 'selection_metric' in cfg:
        suffix += "_SelectF1"
    prefix = f"{rate:g}_" if enabled and rate > 0 else ""
    return f"{prefix}{method_name(cfg.get('model', {}), cfg)}_{suffix}"


def new_run_directory(cfg, mode, custom=None):
    """教师和学生分别保存；续训由检查点确定原目录。"""
    root = Path(cfg["output_dir"])
    if cfg.get("model", {}).get("architecture") == "resnet_perceiver_teacher":
        root = root / "teacher"
    if cfg.get("model", {}).get("architecture") == BASELINE_ARCHITECTURE:
        root = root / "baseline"
    if cfg.get("model", {}).get("architecture") == "resnet_perceiver_student":
        paired = cfg.get('distillation', {}).get('training_views') == PAIRED_TRAINING_VIEWS
        modal_proto = modal_prototype_name(cfg.get('distillation'))
        reliability = teacher_reliability_name(cfg.get('distillation'))
        root = root / ('student' + ('_PairedMask' if paired else '')
                       + ('_ClassReadout' if cfg['model'].get('local_readout', False) else '')
                       + (f"_{completion_name(cfg['model'], cfg)}" if cfg['model'].get('compensation', False) else '')
                       + ('_LocalResponse' if local_response_enabled(cfg.get('distillation')) else '')
                       + ('_MPCD' if modal_enabled(cfg.get('distillation')) else '')
                       + (f'_{modal_proto}' if modal_proto else '')
                       + '_' + '_'.join(name.replace('-', '_') for name in distillation_names(cfg))
                       + (f'_{reliability}' if reliability else ''))
    validate_model_protocol(cfg.get("model", {}))
    rate = (cfg.get("missing") or {}).get("rate", 0)
    if cfg.get("model", {}).get("apply_modality_mask", False) and rate > 0:
        root = root / "missing"
    return root / new_run_name(cfg, mode, custom)


def create_run_directory(cfg, mode, custom=None):
    """原子预留目录；自动名称碰撞时追加编号，显式run-name仍拒绝覆盖。"""
    base = new_run_directory(cfg, mode, custom)
    index = 0
    while True:
        directory = base if index == 0 else base.with_name(f'{base.name}_{index:02d}')
        try:
            directory.mkdir(parents=True, exist_ok=False)
            return directory
        except FileExistsError:
            if custom is not None:
                raise
            index += 1

def refresh_cv_metrics(run_dir, n_folds=None, require_complete=False):
    """只汇总训练已完成且测试对应当前最佳检查点的折。"""
    run_dir = project_path(run_dir)
    from data_loader.tasks import task_spec
    from data_loader.splits import verify_cv_versions
    from training.completion import completion_reason
    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if n_folds is not None and n_folds != config["n_folds"]:
        raise ValueError(f"汇总折数与实验配置不一致：配置为 {config['n_folds']} 折，传入 {n_folds} 折")
    n_folds = config["n_folds"]
    _, class_names = task_spec(config.get("dataset"))
    directories = [run_dir / f"fold_{fold:02d}" for fold in range(n_folds)]
    missing = [fold for fold, directory in enumerate(directories)
               if any(not (directory / name).is_file() for name in
                      ('last.pt', 'best.pt', 'test_predictions.npz', 'test_metrics.json', 'split.json'))]
    if missing:
        # 已有汇总失去完整性时清除旧指标，但保留明确的未完成状态。
        if (run_dir / "cv_metrics.json").exists():
            save_json(run_dir / "cv_metrics.json", {"status": "incomplete", "missing_folds": missing})
        if require_complete:
            raise ValueError(f"交叉验证测试结果不完整，缺少折: {missing}")
        print(f"交叉验证尚未完成，暂不汇总；缺少折: {missing}")
        return False
    splits = [json.loads((directory / "split.json").read_text(encoding="utf-8"))
              for directory in directories]
    verify_cv_versions(splits)
    if splits[0]["n_folds"] != n_folds:
        raise ValueError("保存的划分折数与实验配置不一致")
    infos, stale = [], {}
    for fold, directory in enumerate(directories):
        info = rebase_project_paths(json.loads((directory / "test_metrics.json").read_text(encoding="utf-8")))
        infos.append(info)
        checkpoint = torch.load(directory / 'last.pt', map_location='cpu', weights_only=True)
        saved_target = checkpoint.get('target_epochs', checkpoint['config']['epochs'])
        target = max(config.get('epochs', saved_target), saved_target)
        best_checkpoint_epoch = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)['epoch']
        if completion_reason(checkpoint, target) is None:
            stale[fold] = f"训练尚未完成：{checkpoint['epoch']}/{target}轮"
        elif best_checkpoint_epoch != checkpoint['best_epoch']:
            stale[fold] = 'best.pt与last.pt中的最佳轮次不一致'
        elif (info.get('epochs_trained') != checkpoint['epoch']
              or info.get('best_epoch') != checkpoint['best_epoch']
              or info.get('checkpoint_epoch') != best_checkpoint_epoch):
            stale[fold] = '测试结果尚未更新到当前训练检查点'
        del checkpoint
    if stale:
        save_json(run_dir / 'cv_metrics.json', dict(status='incomplete', stale_folds=list(stale), fold_reasons=stale))
        message = f'交叉验证训练或测试尚未更新，暂不汇总：{stale}'
        if require_complete:
            raise ValueError(message)
        print(message)
        return False
    truths, predictions, smoke_flags, conditions = [], [], [], []
    for directory, info in zip(directories, infos):
        with np.load(directory / "test_predictions.npz", allow_pickle=False) as array:
            y, pred = array["y"].copy(), array["pred"].copy()
        if y.ndim != 1 or pred.shape != y.shape or len(y) != info["epochs"]:
            raise ValueError(f"测试预测与片段数量不一致: {directory}")
        if not np.isin(y, range(len(class_names))).all() or not np.isin(pred, range(len(class_names))).all():
            raise ValueError(f"测试预测包含无效类别: {directory}")
        truths.append(y)
        predictions.append(pred)
        default_stage = "before_encoder" if info.get("mask_applied", False) else "none"
        conditions.append({key: info.get(key, default) for key, default in
                           (("method", "unknown"), ("compensation_enabled", False),
                            ("selection_metric", "macro_f1"), ("selection_mode", "max"),
                            ("network_role", None), ("epoch_pooling", None),
                            ("teacher_auxiliary_enabled", False), ("teacher_loss", None), ("lr_schedule", None),
                            ("student_auxiliary_enabled", False), ("student_loss", None), ("student_auxiliary_scope", None),
                            ("cnn_frontend", None), ("cnn_kernels", None),
                            ("cnn_output_stride", None), ("cnn_receptive_fields", None),
                            ("eeg_eog_delayed_pool", False),
                            ("perceiver_num_latents", None), ("perceiver_depth", None),
                            ("fusion_depth", None), ("local_readout", False),
                            ("temporal_module", "transformer"), ("local_kernel_size", None),
                            ("distillation_settings", None), ("distillation_feature_stage", None),
                            ("prediction_gate", None),
                            ("distillation_module_names", None),
                            ("teacher_reliability", None), ("teacher_reliability_scope", None),
                            ("teacher_reliability_reduction", None), ("teacher_reliability_cafd_reference", None),
                            ("modal_distillation", None), ("modal_distillation_stage", None),
                            ("modal_distillation_scope", None), ("modal_distillation_reference", None),
                            ("modal_distillation_positive", None), ("modal_distillation_negative", None),
                            ("modal_distillation_reduction", None),
                            ("modal_prototype_distillation", None), ("modal_prototype_stage", None),
                            ("modal_prototype_scope", None), ("modal_prototype_reference", None),
                            ("modal_prototype_reduction", None),
                            ("temporal_prototype_distillation", None), ("temporal_prototype_stage", None),
                            ("temporal_prototype_scope", None),
                            ("temporal_prototype_reference", None), ("temporal_prototype_loss", None),
                            ("temporal_prototype_cost", None), ("temporal_prototype_reduction", None),
                            ("distillation_scope", None), ("prediction_distillation", None),
                            ("prediction_geometry", None), ("prediction_transport", None),
                            ("prediction_geometry_stage", None), ("prediction_geometry_condition", None),
                            ("prediction_distillation_scope", None), ("geometry_scale", None),
                            ("prediction_grouping", None), ("prediction_group_reduction", None),
                            ("prediction_point_cost", None), ("prediction_target", None),
                            ("prediction_correction", None), ("prediction_correction_scope", None),
                            ("correction_temperature", None), ("correction_reduction", None),
                            ("correction_group_ce", None), ("correction_teacher_features", None),
                            ("correction_curriculum", None),
                            ("local_response", None),
                            ("cafd_variant", None), ("feature_variant", None), ("teacher_condition", None),
                            ("distillation_training_views", "single_mask_v1"), ("paired_mask_rule", None),
                            ("training_view_reduction", "single"), ("inference_view", "factual_mask_A"),
                            ("input_condition", "complete_modalities"), ("mask_applied", False), ("missing_rate", 0.0),
                            ("mask_stage", default_stage), ("complete_waveforms_encoded", False),
                            ("normalization_scope", "observed_training_signals" if info.get("mask_applied", False) else "complete_training_signals"))})
        smoke_flags.append(info.get("smoke_test") is not False or info.get("partial_evaluation", False))
    if any(condition != conditions[0] for condition in conditions):
        raise ValueError("各折输入条件、遮挡位置或缺失率不一致，不能合并交叉验证结果")
    metrics = classification_metrics(np.concatenate(truths), np.concatenate(predictions), class_names)
    metrics["class_names"] = class_names
    metrics.update(status="complete", n_folds=n_folds,
                   **conditions[0], missing_protocol=config.get("missing"),
                   smoke_test=any(smoke_flags))
    save_json(run_dir / "cv_metrics.json", metrics)
    return True


def main():
    parser = argparse.ArgumentParser(description="HieraSleep 多模态睡眠分期与层次知识蒸馏")
    parser.add_argument("--config")
    parser.add_argument("--teacher-run", help="学生使用的完整教师实验目录，按fold_XX/best.pt读取；续训无需提供")
    distillation_options = parser.add_mutually_exclusive_group()
    distillation_options.add_argument("--sckd-dkd", action="store_true",
                                     help="新学生实验：用LocalGlobal上的CE/DKD梯度相似度控制批次DKD")
    distillation_options.add_argument("--distill-modules", nargs="+", type=str.lower,
                                     choices=("frd", "ccd", "dpd", "none"),
                                     help="选择蒸馏模块，例如 frd ccd；none 随机初始化、仅用分类 CE")
    parser.add_argument("--mode", choices=["both"], default=None)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--selection-metric", choices=["macro_f1"],
                        help="本版固定按验证集Macro-F1选模；保留此参数以兼容已有F1命令")
    parser.add_argument("--gpu", type=int, help="指定可见 GPU 编号，例如 --gpu 0；覆盖配置中的 device")
    parser.add_argument("--missing-rate", type=float, help="选择已保存的嵌套掩码：0、0.1、0.2、0.3、0.4、0.5")
    parser.add_argument("--missing-chunk-epochs", type=int, help="连续缺失块长度，默认 25 个 30 秒片段")
    parser.add_argument("--missing-seed", type=int, help="掩码种子，必须与预处理文件中保存的种子一致")
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--resume", help="原实验 fold_XX/last.pt；配合 --all-folds 恢复整次交叉验证")
    parser.add_argument("--early-stop", action="store_true")
    args = parser.parse_args()
    if args.gpu is not None and args.gpu < 0:
        parser.error("gpu 编号必须为非负整数")
    for key in ("epochs", "max_train_batches", "max_eval_batches"):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error(f"{key} 必须大于 0")
    resume = None
    if args.resume:
        if args.run_name:
            parser.error("resume 恢复原实验，不接受 run-name")
        if args.sckd_dkd:
            parser.error("续训沿用检查点保存的开关设置，无需指定 --sckd-dkd")
        if args.distill_modules is not None:
            parser.error("续训沿用检查点保存的蒸馏组合，无需指定 --distill-modules")
        resume = project_path(args.resume).resolve()
        unstarted_resume = not resume.is_file()
        if unstarted_resume:
            from training.resume import unstarted_fold_metadata
            if resume.name != 'last.pt' or not resume.parent.is_dir():
                raise FileNotFoundError(resume)
            previous = unstarted_fold_metadata(resume.parent)
            if previous is None:
                raise FileNotFoundError("未找到last.pt或完整初始化记录，请从本次实验其他折的last.pt恢复交叉验证")
        else:
            previous = torch.load(resume, map_location="cpu", weights_only=True)
        validate_model_protocol(previous["model_args"])
        if args.early_stop and not previous["config"].get("early_stopping", False):
            # 续训只允许修改 epochs 和 device；早停改变停止规则，需新建实验。
            parser.error("--early-stop 只能在新实验中指定；续训沿用原实验的早停设置")
        if previous["model_args"].get("architecture") not in SUPPORTED_ARCHITECTURES:
            raise ValueError("不支持该检查点的模型架构")
        previous_config = rebase_project_paths(previous["config"])
        cfg = read_config(args.config) if args.config else previous_config.copy()
        if 'project_name' in previous_config:
            cfg['project_name'] = previous_config['project_name']
        else:
            cfg.pop('project_name', None)
        if args.teacher_run:
            cfg.setdefault('distillation', {})['teacher_run'] = str(project_path(args.teacher_run).resolve())
        validate_model_protocol(cfg.get("model", {}))
        override_gpu(cfg, args.gpu)
        override_missing(cfg, args.missing_rate, args.missing_chunk_epochs, args.missing_seed)
        args.mode = args.mode or previous["model_args"]["mode"]
        args.fold = args.fold if args.fold is not None else previous["split"]["fold"]
        if args.fold != previous["split"]["fold"]:
            parser.error("fold 必须与 resume 检查点的折编号一致")
        for key in ("max_train_batches", "max_eval_batches"):
            if getattr(args, key) is None:
                setattr(args, key, previous.get(key))
        run_dir = resume.parent.parent
    else:
        cfg = read_config(args.config or DEFAULT_CONFIG)
        if args.distill_modules is not None:
            try:
                select_distillation_modules(cfg, args.distill_modules)
            except ValueError as error:
                parser.error(str(error))
        if args.sckd_dkd:
            cfg.setdefault('distillation', {}).pop('teacher_reliability', None)
            cfg['distillation'].pop('module_names', None)
            cfg.setdefault('distillation', {})['prediction_gate'] = SCKD_DKD_GATE
        if args.teacher_run:
            if cfg['model'].get('architecture') != 'resnet_perceiver_student':
                parser.error("--teacher-run 仅用于学生配置 configs/*_student.json")
            cfg.setdefault('distillation', {})['teacher_run'] = str(project_path(args.teacher_run).resolve())
        validate_model_protocol(cfg.get("model", {}))
        override_gpu(cfg, args.gpu)
        override_missing(cfg, args.missing_rate, args.missing_chunk_epochs, args.missing_seed)
        args.mode = args.mode or "both"
        args.fold = args.fold if args.fold is not None else 0
        validate_training_config(cfg)
        validate_model_protocol({**cfg["model"], "mode": args.mode})
        if cfg['model'].get('architecture') == 'resnet_perceiver_student':
            from training.distillation import teacher_checkpoint_path
            for fold in (range(cfg['n_folds']) if args.all_folds else [args.fold]):
                teacher_checkpoint_path(cfg, fold)
        run_dir = create_run_directory(cfg, args.mode, args.run_name)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.early_stop:
        cfg["early_stopping"] = True
    if resume is not None and args.all_folds:
        from training.resume import plan_cv_resume
        plan = plan_cv_resume(cfg, args.mode, run_dir, resume, args.max_train_batches, args.max_eval_batches)
        for fold, checkpoint, action in plan:
            if action == "skip":
                print(f"fold={fold} 已完成训练和测试，跳过。", flush=True)
                continue
            if action == 'restart':
                print(f"fold={fold} 首轮尚无检查点，按原配置重新开始该折。", flush=True)
                train_fold(cfg, fold, args.mode, run_dir, args.epochs, args.max_train_batches, args.max_eval_batches,
                           restart_unstarted=True)
                continue
            print(f"fold={fold} {'恢复原检查点' if checkpoint else '开始尚未训练的折'}", flush=True)
            train_fold(cfg, fold, args.mode, run_dir, args.epochs, args.max_train_batches, args.max_eval_batches, checkpoint)
    else:
        folds = range(cfg["n_folds"]) if args.all_folds else [args.fold]
        for fold in folds:
            if resume is not None and unstarted_resume:
                train_fold(cfg, fold, args.mode, run_dir, args.epochs, args.max_train_batches, args.max_eval_batches,
                           restart_unstarted=True)
            else:
                train_fold(cfg, fold, args.mode, run_dir, args.epochs, args.max_train_batches, args.max_eval_batches, resume)
    if args.all_folds or resume is not None:
        refresh_cv_metrics(run_dir, cfg["n_folds"], require_complete=args.all_folds)
    print(f"结果目录: {run_dir}")

if __name__ == "__main__":
    main()
