"""训练编排：固定划分、最佳模型、完整轮次续训与独立测试。"""
from pathlib import Path
import json
import platform
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from data_loader.splits import make_split, verify_cv_versions
from data_loader.dataset import SleepDataset, fit_statistics
from models.hierasleep import HieraSleep
from utils.project_paths import project_path, rebase_project_paths
from utils.config import (BASELINE_ARCHITECTURE, seed_everything, save_json, validate_model_protocol, PAIRED_TRAINING_VIEWS,
                          PROTOTYPE_VARIANT, TRANSPORT_VARIANT, TDPD_VARIANT, temporal_prototype_enabled,
                          temporal_prototype_name, TEMPORAL_PROTOTYPE_SINKHORN)
from .engine import run_epoch
from .checkpoints import plain, save_checkpoint, capture_rng, restore_rng
from .conditions import input_metadata, prediction_name, feature_name
from .completion import stopped_early, completion_reason
from .schedulers import make_scheduler
from .modal_distillation import (modal_enabled, modal_prototype_enabled, modal_prototype_costs,
                                 modal_prototype_name, MODAL_PROTOTYPE_SINKHORN)
from .local_response import local_response_enabled, local_score_name
from .feature_completion import completion_enabled
from .task_completion import task_completion_enabled

def resolve_device(value):
    """使用配置指定的设备；默认 cuda 在不可用时回退到 CPU。"""
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError("device 必须为 cpu、cuda 或 cuda:GPU编号") from error
    if device.type not in ("cpu", "cuda") or (device.type == "cpu" and device.index is not None):
        raise ValueError("device 必须为 cpu、cuda 或 cuda:GPU编号")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            if device.index is not None:
                raise ValueError(f"指定了 {device}，但 CUDA 不可用")
            return torch.device("cpu")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"指定了 {device}，但只有 {torch.cuda.device_count()} 个可见 GPU")
    return device


def train_fold(cfg, fold, mode, run_dir, epochs=None, max_train_batches=None, max_eval_batches=None, resume=None,
               restart_unstarted=False):
    cfg = rebase_project_paths(cfg)
    from utils.config import validate_training_config
    validate_training_config(cfg)
    selection_metric = 'macro_f1'
    from data_loader.missing import validate_missing
    validate_missing(cfg.get("missing"))
    if cfg.get("model", {}).get("apply_modality_mask", False) and cfg.get("missing", {}).get("rate", 0) > 0 and mode != "both":
        raise ValueError("正缺失率实验请使用 --mode both；单模态可能在有效片段上完全不可用")
    seed_everything(cfg["seed"] + fold)
    device = resolve_device(cfg["device"])
    run_dir = project_path(run_dir)
    directory = run_dir / f"fold_{fold:02d}"
    previous = None
    final_epoch = epochs if epochs is not None else cfg["epochs"]
    start = 1
    if final_epoch < 1:
        raise ValueError("目标轮数必须大于 0")
    if resume:
        resume = project_path(resume)
        previous = torch.load(resume, map_location="cpu", weights_only=True)
        previous["config"] = rebase_project_paths(previous["config"])
        previous["split"] = rebase_project_paths(previous["split"])
        validate_model_protocol(previous["model_args"])
        required = ("optimizer_state", "scheduler_state", "rng", "history", "best_score", "best_epoch")
        if any(k not in previous for k in required):
            raise ValueError("此模型没有完整续训状态；请使用新版本 last.pt")
        if previous["model_args"]["mode"] != mode or previous["split"]["fold"] != fold:
            raise ValueError("续训模式或折编号不匹配")
        for key in sorted(set(previous["config"]) | set(cfg)):
            if key not in ("epochs", "device") and (key not in previous["config"] or key not in cfg
                                      or previous["config"][key] != cfg[key]):
                raise ValueError(f"续训配置 {key} 不一致；只允许修改 epochs 和 device")
        if (previous.get("max_train_batches"), previous.get("max_eval_batches")) != (max_train_batches, max_eval_batches):
            raise ValueError("续训批次数限制必须与原实验一致")
        start = previous["epoch"] + 1
        if previous["epoch"] > final_epoch:
            raise ValueError(f"已经完成 {start-1} 轮，目标轮数不能更小")
        if Path(resume).resolve().parent != directory.resolve():
            raise ValueError("续训只能恢复原实验目录")
        if previous['epoch'] > 0 and not (directory / "best.pt").is_file():
            raise FileNotFoundError("原实验缺少 best.pt，无法恢复最佳模型")
        split, stats = previous["split"], previous["normalization"]
        if "data_sha256" not in split:
            raise ValueError("旧检查点没有数据内容哈希，无法验证原训练数据；请重新开始实验，旧模型仍可用于评估和推理")
        current = make_split(cfg["data_dir"], fold, cfg["seed"], cfg["val_subjects"],
                             cfg["n_folds"], cfg["permutation_path"], cfg["dataset"])
        if current["data_sha256"] != split["data_sha256"]:
            changed = sorted(p for p in set(current["data_sha256"]) | set(split["data_sha256"])
                             if current["data_sha256"].get(p) != split["data_sha256"].get(p))
            raise ValueError(f"续训数据文件内容或路径已改变: {changed}")
        if current != split:
            raise ValueError("续训数据清单或排列已改变")
        counts = np.asarray(previous["train_class_counts"])
    else:
        split = make_split(cfg["data_dir"], fold, cfg["seed"], cfg["val_subjects"],
                           cfg["n_folds"], cfg["permutation_path"], cfg["dataset"])
        if directory.exists():
            if not restart_unstarted:
                raise FileExistsError(directory)
            from .resume import unstarted_fold_metadata
            initialized = unstarted_fold_metadata(directory, cfg, mode, max_train_batches, max_eval_batches)
            if initialized is not None and initialized['split'] != split:
                raise ValueError("首轮重启的数据划分或数据版本已改变")
    # 复用已经保存的划分，普通逐折训练和单折续训也不能混用数据版本。
    saved_splits = [json.loads(path.read_text(encoding="utf-8"))
                    for path in sorted(Path(run_dir).glob("fold_*/split.json"))]
    verify_cv_versions([split, *saved_splits])
    teacher_model, teacher_snapshot = None, None
    distillation_config = None
    if cfg['model'].get('architecture') == 'resnet_perceiver_student':
        from .distillation import load_frozen_teacher
        if previous and 'teacher_snapshot' not in previous:
            raise ValueError("学生last.pt缺少固定教师快照，无法保持原蒸馏目标续训")
        teacher_model, teacher_snapshot = load_frozen_teacher(
            cfg, split, device, previous['teacher_snapshot'] if previous else None)
        distillation_config = cfg['distillation']
        if previous and stats != teacher_snapshot['normalization']:
            raise ValueError("学生归一化参数与固定教师不一致")
        stats = teacher_snapshot['normalization']
        counts = np.asarray(teacher_snapshot['train_class_counts'])
    elif not previous:
        stats, counts = fit_statistics(split["train"], cfg["dataset"], missing=None)
    if cfg.get("missing"):
        print(f"固定缺失率={cfg['missing']['rate']}；模型应用掩码={cfg['model'].get('apply_modality_mask', False)}；遮挡位置={cfg['model'].get('mask_stage', 'after_encoder')}；训练/验证/测试使用同一缺失设置。", flush=True)
    loaders, generators = {}, {}
    for index, key in enumerate(("train", "val", "test")):
        dataset = SleepDataset(split[key], stats, cfg["sequence_length"], cache_size=cfg.get("cache_records", 39), missing=cfg.get("missing"), dataset=cfg["dataset"])
        generators[key] = torch.Generator().manual_seed(cfg["seed"] + fold * 10 + index)
        loaders[key] = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=key == "train",
                                  num_workers=cfg["num_workers"], pin_memory=device.type == "cuda", generator=generators[key])
    weights = None
    if cfg["class_weights"] == "inverse_sqrt":
        if (counts == 0).any():
            raise ValueError(f"训练集中存在缺失类别: {counts}")
        weights = torch.as_tensor(1. / np.sqrt(counts), dtype=torch.float32, device=device)
        weights = weights / weights.mean()
    elif cfg["class_weights"] != "none":
        raise ValueError("class_weights 必须为 none 或 inverse_sqrt")
    criterion = nn.CrossEntropyLoss(weight=weights)
    model_args = {**cfg["model"], "mode": mode}
    if cfg["dataset"] in ("ucd", "mhr"):
        model_args["dataset"] = cfg["dataset"]
    model = HieraSleep(**model_args).to(device)
    prototype_bank, geometry_bank = None, None
    use_modal_proto = modal_prototype_enabled(distillation_config)
    modal_proto = distillation_config['modal_prototype_distillation'] if use_modal_proto else None
    modal_proto_label = modal_prototype_name(distillation_config)
    use_modal_sinkhorn = use_modal_proto and modal_proto['variant'] == MODAL_PROTOTYPE_SINKHORN
    use_temporal_proto = temporal_prototype_enabled(distillation_config)
    temporal_proto_label = temporal_prototype_name(distillation_config)
    temporal_proto = distillation_config['temporal_prototype_distillation'] if use_temporal_proto else None
    use_temporal_sinkhorn = use_temporal_proto and temporal_proto['variant'] == TEMPORAL_PROTOTYPE_SINKHORN
    if model.is_student:
        prediction_label = prediction_name(cfg)
        use_prototype = distillation_config.get('feature_variant') == PROTOTYPE_VARIANT
        feature_label = feature_name(cfg)
        feature_metric = 'prototype_loss' if use_prototype else 'cafd_loss'
        if feature_label == 'FRD':
            feature_metric = 'frd_loss'
        target_label = 'DPD_target' if prediction_label == 'DPD' else 'TCKD'
        non_target_label = 'DPD_non_target' if prediction_label == 'DPD' else 'NCKD'
        if not previous and distillation_config['initialize_from_teacher']:
            from .distillation import initialize_student_from_teacher
            initialize_student_from_teacher(model, teacher_model)
        if use_prototype:
            from .prototypes import prepare_bank
            if previous and 'prototype_bank' not in previous:
                raise ValueError('原型学生检查点缺少固定原型库，无法保持原蒸馏参照续训')
            prototype_bank = prepare_bank(cfg, teacher_model, teacher_snapshot, split, device,
                                          previous['prototype_bank'] if previous else None)
        if use_modal_proto or distillation_config.get('prediction_variant') == TRANSPORT_VARIANT:
            from .modal_prototypes import prepare_geometry_bank
            if previous and 'geometry_bank' not in previous:
                raise ValueError('检查点缺少逐模态原型库，不能静默改变续训目标')
            bank_cfg = cfg
            if use_modal_proto:
                bank_cfg = dict(cfg, distillation=dict(distillation_config,
                    prototypes_per_class=modal_proto['prototypes_per_class']))
            geometry_bank = prepare_geometry_bank(bank_cfg, teacher_model, teacher_snapshot, split, device,
                                                 previous['geometry_bank'] if previous else None)
        elif use_temporal_proto or distillation_config.get('prediction_variant') == TDPD_VARIANT:
            from .temporal_geometry import prepare_temporal_geometry_bank
            if previous and 'geometry_bank' not in previous:
                raise ValueError('检查点缺少时序原型库，不能改变续训目标')
            bank_cfg = cfg
            if use_temporal_proto:
                temporal_proto = distillation_config['temporal_prototype_distillation']
                bank_cfg = dict(cfg, distillation=dict(distillation_config,
                    prototypes_per_class=temporal_proto['prototypes_per_class']))
            geometry_bank = prepare_temporal_geometry_bank(
                bank_cfg, teacher_model, teacher_snapshot, split, device,
                previous['geometry_bank'] if previous else None)
            if use_temporal_proto:
                print(f"  时序原型蒸馏：LocalGlobal后、分类头前；每类{temporal_proto['prototypes_per_class']}个固定教师原型，"
                      f"温度={temporal_proto['temperature']}，权重={temporal_proto['weight']}；"
                      f"{'全部' if use_temporal_sinkhorn else '缺失'}有效片段等权，A/B共用库。", flush=True)
                if use_temporal_sinkhorn:
                    print(f"  去偏Sinkhorn：时序后原型平方距离归一化，跨类代价={temporal_proto['cross_class_cost']}，"
                          f"epsilon={temporal_proto['sinkhorn_epsilon']}。", flush=True)
        modal_term = f" + {modal_proto['weight']} * {modal_proto_label}" if use_modal_proto else ""
        temporal_term = f" + {temporal_proto['weight']} * {temporal_proto_label}" if use_temporal_proto else ""
        print(f"固定完整教师 -> 可训练缺失学生；编码后遮挡，"
              f"模态融合{model.fusion_depth}层，保留时序模块；"
              f"分类CE + {distillation_config['prediction_weight']} * {prediction_label} + "
              f"{distillation_config['feature_weight']} * {feature_label}{modal_term}{temporal_term}。", flush=True)
        if prediction_label in ('DPD', 'DKD', 'CorrectedDKD', 'SCKD-DKD'):
            print(f"  {prediction_label}={distillation_config['dkd_alpha']} * {target_label} + "
                  f"{distillation_config['dkd_beta']} * {non_target_label}；"
                  f"使用真实类别划分，温度={distillation_config['temperature']}。", flush=True)
        if prediction_label == 'SCKD-DKD':
            print("  SCKD-DKD：A/B平均后的CE与原DKD在LocalGlobal参数上比较梯度，"
                  "余弦非负时开启；同一批次共用开关。", flush=True)
        if prediction_label == 'CorrectedDKD':
            print('  教师概率纠错：仅校正原教师误判片段的真实类/原错误类，保持两类总质量；'
                  'TCKD与NCKD共用同一校正分布，A/B共用一次完整教师目标；'
                  '固定权重、无动态课程；CAFD和原型SK仍用原教师特征。', flush=True)
        if completion_enabled(distillation_config):
            print(f"  MLP补全：同片段可用特征＋掩码，条件分支detach；共享"
                  f"{model_args['completion']['hidden_dim']}维隐藏层＋各模态独立输出头。"
                  f"补回后一次融合，无门控；权重={distillation_config['feature_completion']['weight']}。", flush=True)
            if task_completion_enabled(distillation_config):
                print('  任务引导：预测缺失特征＋教师真实可用特征 -> 固定教师融合/时序/分类 -> 缺失有效片段CE；'
                      '保留对生成输入的梯度，教师参数冻结；SmoothL1和余弦相似度仅作诊断。', flush=True)
        if local_response_enabled(distillation_config):
            print(f"  第一级LocalResponse：CNN后、位置编码及Perceiver前；权重={distillation_config['local_response']['weight']}；"
                  f"teacher_score={local_score_name(distillation_config)}；"
                  "分类分数梯度产生通道重要性，师生局部加权能量L2归一化后匹配；"
                  "仅当前可用有效模态，含完整样本；教师固定，无学生二阶梯度。", flush=True)
        if use_modal_proto:
            reduction = '训练集inverse_sqrt类别加权' if modal_proto.get('class_weighted') else '查询等权'
            print(f"  模态原型蒸馏：Perceiver后、融合前；每模态每类{modal_proto['prototypes_per_class']}个固定教师原型，"
                  f"温度={modal_proto['temperature']}，权重={modal_proto['weight']}；{reduction}；"
                  "仅当前可用有效模态，A/B共用库。", flush=True)
            if use_modal_sinkhorn:
                print(f"  去偏Sinkhorn：同模态原型平方距离归一化，跨类代价={modal_proto['cross_class_cost']}，"
                      f"epsilon={modal_proto['sinkhorn_epsilon']}。", flush=True)
        if modal_enabled(distillation_config):
            modal = distillation_config['modal_distillation']
            print(f"  第一级MPCD：权重={modal['weight']}，归一化特征距离间隔={modal['margin']}；"
                  "Perceiver后、融合前，同模态同片段为正样本，同模态异类为负样本，同类异片段忽略；"
                  "仅可用有效学生查询，教师参照为本批同模态全部有效片段；各模态均值后等权平均。", flush=True)
        if prediction_label == 'CGTD':
            print(f"  CGTD={distillation_config['dkd_alpha']} * 原TCKD + "
                  f"{distillation_config['transport_beta']} * 非目标Sinkhorn散度；"
                  f"温度={distillation_config['temperature']}，两项均含T²，不叠加原NCKD。", flush=True)
            print(f"  几何仅使用可用模态的固定教师特征和训练集原型；"
                  f"库={tuple(geometry_bank['prototypes'].shape)}；先对完整类别代价统一尺度再删除真实类别。"
                  f"Sinkhorn正则={distillation_config['sinkhorn_epsilon']}；"
                  f"最多{distillation_config['sinkhorn_iterations']}轮，误差目标={distillation_config['sinkhorn_tolerance']}。", flush=True)
        if prediction_label in ('CGTD-PostTemporal', 'TDPD'):
            print(f"  {prediction_label}（目标解耦预测蒸馏）= 原TCKD * {distillation_config['dkd_alpha']} + "
                  f"逐片段非目标Sinkhorn * {distillation_config['transport_beta']}；"
                  f"温度={distillation_config['temperature']}，两项均含T²，无批次点集匹配。", flush=True)
            print(f"  几何来自完整教师LocalGlobal后、分类器前的特征和同层训练集原型；"
                  f"库={tuple(geometry_bank['prototypes'].shape)}；A/B共享同片段距离表。"
                  f"完整类别非对角均值归一化后删除真实类别；"
                  f"Sinkhorn正则={distillation_config['sinkhorn_epsilon']}，"
                  f"最多{distillation_config['sinkhorn_iterations']}轮。", flush=True)
        if prediction_label == 'CDPD':
            print(f"  CDPD={distillation_config['target_weight']} * 原TCKD + "
                  f"{distillation_config['distribution_weight']} * 条件批次非目标Sinkhorn；"
                  f"温度={distillation_config['temperature']}，两项均含T²。", flush=True)
            print("  按真实类别、当前可用模态分组；均匀片段质量，组按有效片段数加权；"
                  "单片段组照常监督。不建立或读取逐模态几何原型库。"
                  f"Sinkhorn正则={distillation_config['sinkhorn_epsilon']}；"
                  f"最多{distillation_config['sinkhorn_iterations']}轮。", flush=True)
        if use_prototype:
            print(f"  固定教师多原型：每类{distillation_config['prototypes_per_class']}个，"
                  f"共{len(prototype_bank['prototypes'])}个，温度={distillation_config['prototype_temperature']}；"
                  f"融合后、LocalGlobal前；类别加权KL(qT||qS)，无特征MSE。", flush=True)
            print(f"  原型来源训练片段数={prototype_bank['class_counts']}；bank={prototype_bank['key']}", flush=True)
        else:
            print(f"  {feature_label}={distillation_config['cafd_variant']}: 平均MSE + "
                  f"{distillation_config['relation_weight']} * 平均对称关系KL；"
                  f"融合后、LocalGlobal前，关系温度={distillation_config['relation_temperature']}；"
                  "仅统计有效片段，不建立PGFD原型库。", flush=True)
        if distillation_config.get('training_views') == PAIRED_TRAINING_VIEWS:
            modal_view = f'/{modal_proto_label}' if use_modal_proto else ''
            print("  配对缺失干预：A为原始掩码，B将模态掩码列循环移位；共享一次编码。"
                  f"两路CE/预测蒸馏/{feature_label}{modal_view}{('/'+temporal_proto_label) if use_temporal_proto else ''}分别计算后平均，"
                  "完整教师编码一次；验证测试仅用A。", flush=True)
            if task_completion_enabled(distillation_config):
                print('  A/B各自增加一次固定教师下游判断，不再次编码波形、不读取另一视图的可用真值。', flush=True)
        if model.local_readout is not None:
            print("  ClassReadout：每个类别查询当前片段可用CNN token，修正LocalGlobal后的分类分数；"
                  "CE和预测蒸馏使用修正分数。", flush=True)
        print(f"  teacher={teacher_snapshot['provenance']}", flush=True)
    if model.architecture == BASELINE_ARCHITECTURE:
        print("纯 CE 基线：随机初始化，仅使用原始固定掩码和真实标签训练。", flush=True)
    if model.is_teacher:
        print(f"完整模态多尺度残差 Perceiver 教师：重叠卷积 + 3/5/7核残差分支；"
              f"每模态 {model_args.get('perceiver_num_latents', 5)} 个查询，"
              f"Perceiver {model_args.get('perceiver_depth', 2)} 层，"
              f"模态融合 {model.fusion_depth} 层，编码器可训练。", flush=True)
        if model.auxiliary_classification:
            print(f"  教师损失：融合CE + {cfg['teacher_loss']['auxiliary_weight']} * 各模态辅助CE之和；"
                  f"辅助头={list(model.auxiliary_heads)}，验证/测试仅使用融合主分类。", flush=True)
    elif model.auxiliary_classification:
        print(f"学生辅助分类：每视图增加 {cfg['student_loss']['auxiliary_weight']} * 可用模态辅助CE之和；"
              "A/B分别计算后平均，只统计本视图可用且有效的片段；验证/测试不运行辅助头。", flush=True)
    if model_args.get('eeg_eog_delayed_pool', False):
        print("EEG/EOG CNN：首个 MaxPool 延后到各分支的第一个残差块之后；总降采样步幅仍为 32。", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    if model.temporal_module == 'local_global':
        print(f"时序模块：局部深度可分离卷积（核={cfg['model'].get('local_kernel_size', 3)}个片段）"
              f" + 1层全局Transformer；逐片段逐通道门控，保留两路内部残差。", flush=True)
    scheduler = make_scheduler(optimizer, cfg)
    print(f"最佳模型选择：验证集{selection_metric}最高；分数持平时保留较早权重。", flush=True)
    if cfg.get('lr_schedule'):
        print(f"学习率计划：{cfg['lr_schedule']}，峰值={cfg['learning_rate']}；按每轮开始时的学习率记录。", flush=True)
    common = plain({"config": cfg, "model_args": model_args, "normalization": stats, "split": split,
                    **input_metadata(cfg, model_args),
                    "signal_unit": ("EDF_NV" if cfg["dataset"] == "ucd" else
                                    {"motion": "g", "heart_rate": "bpm"} if cfg["dataset"] == "mhr" else "uV"),
                    "class_names": model.class_names, "train_class_counts": counts.tolist(),
                    "class_weights": None if weights is None else weights.cpu().tolist(),
                    "smoke_test": (max_train_batches is not None or max_eval_batches is not None
                                   or bool(teacher_snapshot and teacher_snapshot.get('smoke_test', True))),
                    "max_train_batches": max_train_batches, "max_eval_batches": max_eval_batches})
    if teacher_snapshot is not None:
        common['teacher_provenance'] = teacher_snapshot['provenance']
        common['teacher_selection_metric'] = teacher_snapshot['config'].get('selection_metric', 'macro_f1')
    if prototype_bank is not None:
        common['prototype_bank_info'] = dict(key=prototype_bank['key'],
                                            feature_stage=prototype_bank['identity']['feature_stage'],
                                            prototypes_per_class=distillation_config['prototypes_per_class'],
                                            class_counts=prototype_bank['class_counts'],
                                            class_names=model.class_names)
    if geometry_bank is not None:
        common['geometry_bank_info'] = dict(key=geometry_bank['key'],
            feature_stage=geometry_bank['identity']['feature_stage'],
            query_condition=('all_valid_student_post_temporal_epochs' if use_temporal_sinkhorn
                             else 'student_missing_epochs' if use_temporal_proto else 'complete_modalities_shared_by_views'
                             if distillation_config['prediction_variant'] == TDPD_VARIANT
                             else 'observed_modalities'),
            class_counts=geometry_bank['class_counts'], shape=list(geometry_bank['prototypes'].shape))
        if use_modal_proto or distillation_config['prediction_variant'] == TRANSPORT_VARIANT:
            common['geometry_bank_info']['modalities'] = list(model.input_shapes)
    training_targets = {} if teacher_snapshot is None else {'teacher_snapshot': teacher_snapshot}
    if geometry_bank is not None:
        training_targets['geometry_bank'] = geometry_bank
        device_geometry = {key: value.to(device) if torch.is_tensor(value) else value for key, value in geometry_bank.items()}
        if use_modal_sinkhorn:
            device_geometry['prototype_costs'] = modal_prototype_costs(
                device_geometry['prototypes'], modal_proto['cross_class_cost'])
        if use_temporal_sinkhorn:
            # 单个同层共享原型库[C*K,D]，不能复用融合前的[M,C,K,D]模态库。
            centers = device_geometry['prototypes'].reshape(
                1, len(model.class_names), temporal_proto['prototypes_per_class'], -1)
            device_geometry['prototype_costs'] = modal_prototype_costs(
                centers, temporal_proto['cross_class_cost'])[0]
    else:
        device_geometry = None
    if prototype_bank is not None:
        training_targets['prototype_bank'] = prototype_bank
        # 训练时只搬运小型固定参照；检查点仍保存CPU库，独立推理不需要原型。
        device_bank = {key: value.to(device) if torch.is_tensor(value) else value
                       for key, value in prototype_bank.items()}
    else:
        device_bank = None
    metadata = {**common, "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                                          "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}}
    best_score, best_epoch, history = -1., 0, []
    if previous:
        model.load_state_dict(previous["model_state"])
        optimizer.load_state_dict(previous["optimizer_state"])
        scheduler.load_state_dict(previous["scheduler_state"])
        best_score, best_epoch, history = previous["best_score"], previous["best_epoch"], previous["history"]
        restore_rng(previous["rng"], generators, source_device=previous["config"]["device"], target_device=device)
    # 所有续训校验及状态恢复成功后，才更新原实验记录。
    if not previous and not directory.exists():
        directory.mkdir(parents=True, exist_ok=False)
    save_json(Path(run_dir) / "config.json", cfg)
    save_json(directory / "split.json", split)
    save_json(directory / "normalization.json", stats)
    save_json(directory / "experiment.json", metadata)
    if cfg.get("missing") and not previous:
        masks = {f"{key}__{Path(path).stem}": mask for key, loader in loaders.items()
                 for path, mask in zip(loader.dataset.files, loader.dataset.missing_masks)}
        np.savez_compressed(directory / "missing_masks.npz", **masks)
    if not previous:
        # 首次取批次之前提交第0轮状态；首轮中断后可重放相同初始化及随机状态。
        save_checkpoint(directory / 'last.pt', {
            **common, **training_targets, 'model_state': model.state_dict(), 'epoch': 0,
            'optimizer_state': optimizer.state_dict(), 'scheduler_state': scheduler.state_dict(),
            'rng': capture_rng(generators), 'history': [], 'best_score': best_score, 'best_epoch': 0,
            'stop_reason': None, 'target_epochs': final_epoch})
    stop_reason = completion_reason(previous, final_epoch) if previous else None
    epochs_to_run = () if previous and stopped_early(previous) else range(start, final_epoch + 1)
    for epoch in epochs_to_run:
        train_metrics, _, _ = run_epoch(model, loaders["train"], criterion, device, optimizer, max_train_batches,
                                        teacher_model=teacher_model, distillation_config=distillation_config,
                                        teacher_loss_config=cfg.get('teacher_loss'), prototype_bank=device_bank,
                                        geometry_bank=device_geometry, student_loss_config=cfg.get('student_loss'))
        val_metrics, _, _ = run_epoch(model, loaders["val"], criterion, device, max_batches=max_eval_batches)
        history.append({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train": train_metrics, "val": val_metrics,
                        "selection_metric": selection_metric, "selection_score": val_metrics[selection_metric]})
        print(f"fold={fold} epoch={epoch} train_loss={train_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} val_mf1={val_metrics['macro_f1']:.4f}", flush=True)
        if model.auxiliary_classification:
            terms = ' '.join(f"{key}_CE={train_metrics[f'{key}_classification_loss']:.4f}" for key in model.auxiliary_heads)
            print(f"  lr={optimizer.param_groups[0]['lr']:.8g} fusion_CE={train_metrics['classification_loss']:.4f} "
                  f"{terms} weighted_auxiliary={train_metrics['weighted_auxiliary_loss']:.4f}", flush=True)
        if model.is_student:
            reliability = distillation_config.get('teacher_reliability')
            if reliability:
                print(f"  三级共享教师权重：正确=1，错误={reliability['wrong_weight']:g}；"
                      f"教师错误率={train_metrics['reliability_error_rate']:.2%}，"
                      f"平均权重={train_metrics['reliability_mean_weight']:.4f}；按有效片段数归一化。", flush=True)
                for i, name in enumerate(model.class_names):
                    prefix = f'reliability_class_{i}_'
                    print(f"    {name}: 教师错误={train_metrics[prefix+'wrong_count']}/"
                          f"{train_metrics[prefix+'count']}，平均权重={train_metrics[prefix+'mean_weight']:.4f}", flush=True)
            print(f"  CE={train_metrics['classification_loss']:.4f} "
                  f"{prediction_label}={train_metrics['prediction_distillation_loss']:.4f} "
                  f"{feature_label}={train_metrics[feature_metric]:.4f} "
                  f"weighted_prediction={train_metrics['weighted_prediction_distillation_loss']:.4f} "
                  f"weighted_{feature_label}={train_metrics[f'weighted_{feature_metric}']:.4f}", flush=True)
            if prediction_label in ('DPD', 'DKD', 'CorrectedDKD', 'SCKD-DKD'):
                print(f"  {target_label}={train_metrics['tckd_loss']:.4f} "
                      f"{non_target_label}={train_metrics['nckd_loss']:.4f}", flush=True)
            if prediction_label == 'SCKD-DKD':
                rates = [train_metrics[f'sckd_dkd_{state}_teacher_error_rate'] for state in ('open', 'closed')]
                open_rate, closed_rate = ('-' if rate is None else f'{rate:.2%}' for rate in rates)
                print(f"  DKD开关：开启={train_metrics['sckd_dkd_open_batches']}批，"
                      f"关闭={train_metrics['sckd_dkd_closed_batches']}批，"
                      f"开启比例={train_metrics['sckd_dkd_open_fraction']:.2%}，"
                      f"平均余弦={train_metrics['sckd_dkd_mean_cosine']:.4f}，"
                      f"教师错误率（开启/关闭）={open_rate}/{closed_rate}", flush=True)
            if prediction_label == 'CorrectedDKD':
                print(f"  原教师错误={train_metrics['correction_wrong_count']:.0f}/"
                      f"{train_metrics['correction_count']:.0f} "
                      f"({train_metrics['correction_teacher_error_rate']:.2%})；"
                      f"错误组校正后仍错={train_metrics['correction_still_wrong_count']:.0f} "
                      f"({train_metrics['correction_remaining_error_rate']:.2%})；"
                      f"错误组真实类概率(T={distillation_config['temperature']})="
                      f"{train_metrics['correction_wrong_gt_prob_before']:.4f}->"
                      f"{train_metrics['correction_wrong_gt_prob_after']:.4f}", flush=True)
                for group in ('correct', 'wrong'):
                    p = f'correction_{group}_'
                    print(f"    教师{group}组（A/B平均诊断）: n={train_metrics[p+'count']:.0f} "
                          f"unweighted_CE={train_metrics[p+'student_ce']:.4f} "
                          f"student_acc={train_metrics[p+'student_accuracy']:.4f} "
                          f"DKD={train_metrics[p+'dkd']:.4f} "
                          f"CAFD={train_metrics.get(p+'cafd', 0.):.4f} "
                          f"SK={train_metrics[p+'sk']:.4f}", flush=True)
                classes = []
                for i, name in enumerate(model.class_names):
                    total = train_metrics[f'correction_class_{i}_count']
                    errors = train_metrics[f'correction_class_{i}_wrong_count']
                    classes.append(f"{name}={errors:.0f}/{total:.0f}({errors/max(total, 1):.1%})")
                print('    教师分类别错误: '+' '.join(classes), flush=True)
            if local_response_enabled(distillation_config):
                print(f"  LocalResponse={train_metrics['local_response_loss']:.6f} "
                      f"weighted_local={train_metrics['weighted_local_response_loss']:.6f} "
                      f"targets={train_metrics['local_response_count']:.0f} "
                      f"teacher_skipped={train_metrics['local_response_teacher_skipped']:.0f}", flush=True)
                for column, key in enumerate(model.encoders):
                    print(f"    {key}: local={train_metrics[f'local_m{column}_loss']:.6f} "
                          f"targets={train_metrics[f'local_m{column}_count']:.0f} "
                          f"observed={train_metrics[f'local_m{column}_observed_count']:.0f}", flush=True)
            if completion_enabled(distillation_config):
                task = task_completion_enabled(distillation_config)
                print(f"  completion={train_metrics['completion_loss']:.4f} "
                      f"weighted_completion={train_metrics['weighted_completion_loss']:.4f} "
                      f"missing_targets={train_metrics['completion_count']:.0f} "
                      f"cosine={train_metrics['completion_cosine']:.4f}; target=fixed_teacher", flush=True)
                if task:
                    print(f"    teacher_task_CE={train_metrics['completion_task_ce']:.4f} "
                          f"teacher_task_acc={train_metrics['completion_task_accuracy']:.4f} "
                          f"incomplete_epochs={train_metrics['completion_task_count']:.0f} "
                          f"diagnostic_SmoothL1={train_metrics['completion_smooth_l1']:.4f}", flush=True)
                for column, key in enumerate(model.encoders):
                    metric = f'completion_m{column}_smooth_l1' if task else f'completion_m{column}_loss'
                    print(f"    {key}: SmoothL1={train_metrics[metric]:.4f} "
                          f"cosine={train_metrics[f'completion_m{column}_cosine']:.4f} "
                          f"targets={train_metrics[f'completion_m{column}_count']:.0f}", flush=True)
            if use_modal_proto:
                divergence = 'Sinkhorn' if use_modal_sinkhorn else 'KL'
                print(f"  {modal_proto_label}={train_metrics['modal_proto_loss']:.4f} "
                      f"weighted_{modal_proto_label}={train_metrics['weighted_modal_proto_loss']:.4f}", flush=True)
                prefix = 'factual_' if distillation_config.get('training_views') == PAIRED_TRAINING_VIEWS else ''
                for column, key in enumerate(model.input_shapes):
                    name = f'{prefix}modal_proto_m{column}_'
                    print(f"    A/{key}: {divergence}={train_metrics[name+'loss']:.4f} "
                          f"queries={train_metrics[name+'count']} "
                          f"true_class_mass(T/S)={train_metrics[name+'teacher_class_mass']:.3f}/"
                          f"{train_metrics[name+'student_class_mass']:.3f}", flush=True)
            if use_temporal_proto:
                print(f"  {temporal_proto_label}={train_metrics['temporal_proto_loss']:.4f} "
                      f"weighted_{temporal_proto_label}={train_metrics['weighted_temporal_proto_loss']:.4f} "
                      f"{'valid' if use_temporal_sinkhorn else 'missing'}_epochs={train_metrics['temporal_proto_epochs']:.0f}", flush=True)
            if modal_enabled(distillation_config):
                print(f"  MPCD={train_metrics['modal_loss']:.4f} "
                      f"weighted_MPCD={train_metrics['weighted_modal_loss']:.4f} "
                      f"positive={train_metrics['modal_positive_loss']:.4f} "
                      f"negative={train_metrics['modal_negative_loss']:.4f} "
                      f"negative_active={train_metrics['modal_negative_active_fraction']:.3f} "
                      f"observed_queries={train_metrics['modal_query_count']:.0f}", flush=True)
                for column, key in enumerate(model.encoders):
                    prefix = 'factual_' if distillation_config.get('training_views') == PAIRED_TRAINING_VIEWS else ''
                    print(f"    A/{key}: positive={train_metrics[f'{prefix}modal_m{column}_positive_loss']:.4f} "
                          f"negative={train_metrics[f'{prefix}modal_m{column}_negative_loss']:.4f} "
                          f"queries={train_metrics[f'{prefix}modal_m{column}_query_count']:.0f}", flush=True)
                if distillation_config.get('training_views') == PAIRED_TRAINING_VIEWS:
                    print(f"    A/MPCD={train_metrics['factual_modal_loss']:.4f} "
                          f"B/MPCD={train_metrics['paired_modal_loss']:.4f}", flush=True)
            if prediction_label in ('CGTD', 'CGTD-PostTemporal', 'TDPD'):
                print(f"  TCKD={train_metrics['tckd_loss']:.4f} transport_NT={train_metrics['transport_loss']:.4f}; "
                      f"边缘误差均值={train_metrics['transport_marginal_error']:.2g} "
                      f"未达目标比例={train_metrics['transport_unconverged_fraction']:.3f} "
                      f"平均迭代={train_metrics['transport_iterations']:.1f}; "
                      f"非目标代价={train_metrics['geometry_non_target_cost']:.3f} "
                      f"几何回退比例={train_metrics['geometry_fallback_fraction']:.3f}", flush=True)
            if prediction_label == 'CDPD':
                print(f"  TCKD={train_metrics['tckd_loss']:.4f} "
                      f"conditional_NT={train_metrics['conditional_distribution_loss']:.4f}; "
                      f"条件组数(批次均值)={train_metrics['conditional_group_count']:.1f} "
                      f"单片段组比例={train_metrics['conditional_singleton_fraction']:.3f}; "
                      f"边缘误差={train_metrics['transport_marginal_error']:.2g} "
                      f"未达目标比例={train_metrics['transport_unconverged_fraction']:.3f} "
                      f"平均迭代={train_metrics['transport_iterations']:.1f}", flush=True)
            if use_prototype:
                print(f"  原型分布熵: teacher={train_metrics['prototype_teacher_entropy']:.4f} "
                      f"student={train_metrics['prototype_student_entropy']:.4f}; "
                      f"真实类别原型概率和: teacher={train_metrics['prototype_teacher_class_mass']:.4f} "
                      f"student={train_metrics['prototype_student_class_mass']:.4f}; teacher/bank=fixed", flush=True)
            else:
                print(f"  feature_MSE={train_metrics['feature_mse']:.4f} "
                      f"relation_KL={train_metrics['relation_kl']:.4f} "
                      f"weighted_relation_KL={train_metrics['weighted_relation_kl']:.4f}; teacher=fixed", flush=True)
            if distillation_config.get('training_views') == PAIRED_TRAINING_VIEWS:
                print(f"  A: CE={train_metrics['factual_classification_loss']:.4f} "
                      f"{prediction_label}={train_metrics['factual_prediction_distillation_loss']:.4f} "
                      f"{feature_label}={train_metrics[f'factual_{feature_metric}']:.4f}; "
                      f"B: CE={train_metrics['paired_classification_loss']:.4f} "
                      f"{prediction_label}={train_metrics['paired_prediction_distillation_loss']:.4f} "
                      f"{feature_label}={train_metrics[f'paired_{feature_metric}']:.4f}; "
                      f"paired_active={train_metrics['paired_branch_active']:.3f}; 训练指标仅统计A。", flush=True)
        if val_metrics[selection_metric] > best_score:
            best_score, best_epoch = val_metrics[selection_metric], epoch
            save_checkpoint(directory / "best.pt", {**common, "model_state": model.state_dict(), "epoch": epoch,
                                                   "best_score": best_score, "best_epoch": best_epoch,
                                                   "val_metrics": plain(val_metrics)})
        scheduler.step()
        save_json(directory / "history.json", history)
        stop_reason = completion_reason({'config': cfg, 'epoch': epoch, 'best_epoch': best_epoch}, final_epoch)
        save_checkpoint(directory / "last.pt", {**common, **training_targets, "model_state": model.state_dict(), "epoch": epoch,
                         "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                         "rng": capture_rng(generators), "history": plain(history), "best_score": best_score, "best_epoch": best_epoch,
                         "stop_reason": stop_reason, "target_epochs": final_epoch})
        if stop_reason == 'early_stopping':
            break
    checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics, y, pred = run_epoch(model, loaders["test"], criterion, device, max_batches=max_eval_batches)
    test_metrics.update(input_metadata(cfg, model_args))
    if prototype_bank is not None:
        test_metrics['prototype_bank_info'] = common['prototype_bank_info']
    if geometry_bank is not None:
        test_metrics['geometry_bank_info'] = common['geometry_bank_info']
    test_metrics.update(best_epoch=best_epoch, best_val_score=best_score,
                        smoke_test=common["smoke_test"], checkpoint_epoch=checkpoint["epoch"])
    if teacher_snapshot is not None:
        test_metrics['teacher_selection_metric'] = common['teacher_selection_metric']
        test_metrics['teacher_provenance'] = common['teacher_provenance']
    test_metrics.update(training_stop_reason=stop_reason, epochs_trained=history[-1]['epoch'])
    # 先原子提交预测，再写带检查点轮次的测试记录；预测写入中断时不能提前宣告测试已更新。
    prediction_path = directory / 'test_predictions.npz'
    temporary_predictions = directory / 'test_predictions.npz.tmp'
    try:
        with temporary_predictions.open('wb') as stream:
            np.savez(stream, y=y, pred=pred)
        temporary_predictions.replace(prediction_path)
    finally:
        temporary_predictions.unlink(missing_ok=True)
    save_json(directory / "test_metrics.json", test_metrics)
    print(f"test: acc={test_metrics['accuracy']:.4f} MF1={test_metrics['macro_f1']:.4f}, best_epoch={best_epoch}; "
          f"selected_by=val_{selection_metric}, best_val_score={best_score:.4f}", flush=True)
    return test_metrics
