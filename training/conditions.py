"""记录编码后特征遮挡及完整训练监督条件。"""
from utils.config import (BASELINE_ARCHITECTURE, SUPPORTED_ARCHITECTURES, validate_model_protocol, PAIRED_TRAINING_VIEWS, PROTOTYPE_VARIANT,
                          TRANSPORT_VARIANT, TDPD_VARIANT, CDPD_VARIANT, temporal_prototype_enabled,
                          temporal_prototype_name, TEMPORAL_PROTOTYPE_SINKHORN, CORRECTED_DKD_VARIANT,
                          SCKD_DKD_GATE, DPD_ERROR_GRADIENT)
from utils.config import teacher_reliability_name
from models.resnet_frontend import MultiScaleResidualFrontend
from .modal_distillation import modal_enabled, modal_prototype_name
from .local_response import local_response_enabled, local_score_name
from .task_completion import task_completion_enabled


def completion_name(model_args, config=None):
    if not model_args.get('compensation', False):
        return ''
    return 'TaskMLPCompletion' if task_completion_enabled((config or {}).get('distillation')) else 'MLPCompletion'


def _historical_mid(config):
    """仅保留历史MID权重的推理身份；训练仍由当前MPCD配置校验。"""
    section = (config or {}).get('distillation', {}).get('interaction_distillation')
    if not section or section.get('weight', 0.) <= 0:
        return None
    variants = {
        'missing_observed_first_fusion_token_l2_v1': (
            'MID', 'after_first_fusion_layer_modal_tokens',
            'observed_valid_nodes_in_incomplete_epochs',
            'same_epoch_same_modality_complete_teacher_token', 'per_view_per_modality_query_mean'),
        'missing_first_fusion_cls_l2_v1': (
            'MIDCLS', 'after_first_fusion_layer_cls', 'valid_incomplete_epochs',
            'same_epoch_complete_teacher_first_fusion_cls', 'per_view_epoch_query_mean'),
    }
    variant = section.get('variant')
    if variant not in variants:
        raise ValueError(f'无法识别历史MID协议，不能确定实验身份: {variant}')
    return variants[variant]


def prediction_name(config):
    settings = (config or {}).get('distillation', {})
    variant = settings.get('prediction_variant', 'temperature_kl')
    if settings.get('prediction_gate') == SCKD_DKD_GATE:
        return 'SCKD-DKD'
    if settings.get('prediction_gradient') == DPD_ERROR_GRADIENT:
        return 'DPD-ErrorGrad'
    if variant == CORRECTED_DKD_VARIANT:
        return 'CorrectedDKD'
    if variant == TDPD_VARIANT:
        # 旧配置不带新名称，恢复旧实验时沿用原名称，避免交叉验证混合两种标签。
        return 'TDPD' if settings.get('prediction_name') == 'TDPD' else 'CGTD-PostTemporal'
    if variant == 'dkd_v1':
        return settings.get('module_names', {}).get('decision', 'DKD')
    return 'CDPD' if variant == CDPD_VARIANT else 'CGTD' if variant == TRANSPORT_VARIANT else '预测KL'


def feature_name(config):
    settings = (config or {}).get('distillation', {})
    if settings.get('feature_variant') == PROTOTYPE_VARIANT:
        return 'PGFD' if prediction_name(config) in ('CGTD', 'CDPD', 'CGTD-PostTemporal', 'TDPD') else 'CPD'
    return settings.get('module_names', {}).get('fusion', 'CAFD')


def distillation_names(config):
    """新实验按融合、语义、决策排列；旧检查点沿用其保存的名称顺序。"""
    settings = (config or {}).get('distillation', {})
    fusion, semantic, decision = feature_name(config), temporal_prototype_name(settings), prediction_name(config)
    if settings.get('module_names'):
        names = (fusion if settings.get('feature_weight', 1.) else '', semantic,
                 decision if settings.get('prediction_weight', 1.) else '')
        return tuple(name for name in names if name and name != '预测KL') or ('CEOnly',)
    return tuple(name for name in (semantic, decision, fusion) if name and name != '预测KL')


def method_name(model_args, config=None):
    # 未标记的历史实验续训和重新评估时沿用原名。
    prefix = (config or {}).get('project_name', 'MSResNet-Perceiver')
    if model_args.get("architecture", "resnet_perceiver_teacher") == "resnet_perceiver_teacher":
        name = prefix + ('-Teacher-Aux' if model_args.get('auxiliary_classification', False) else '-Teacher')
    elif model_args.get("architecture") == BASELINE_ARCHITECTURE:
        name = prefix + '-Baseline-CE'
    elif model_args.get("architecture") == "resnet_perceiver_student":
        paired = (config or {}).get('distillation', {}).get('training_views') == PAIRED_TRAINING_VIEWS
        historical = _historical_mid(config)
        modal_proto = modal_prototype_name((config or {}).get('distillation'))
        modules = list(distillation_names(config))
        if historical:
            index = 1 if temporal_prototype_name((config or {}).get('distillation')) else 0
            modules.insert(index, historical[0])
        name = (prefix + ('-PairedMask' if paired else '')
                + ('-ClassReadout' if model_args.get('local_readout', False) else '')
                + (f'-{completion_name(model_args, config)}' if model_args.get('compensation', False) else '')
                + ('-LocalResponse' if local_response_enabled((config or {}).get('distillation')) else '')
                + ('-MPCD' if modal_enabled((config or {}).get('distillation')) else '')
                + (f'-{modal_proto}' if modal_proto else '')
                + '-' + '-'.join(modules)
                + ('-StudentAux' if model_args.get('auxiliary_classification', False) else ''))
        reliability = teacher_reliability_name((config or {}).get('distillation'))
        if reliability:
            name += f'-{reliability}'
    else:
        raise ValueError("不支持的模型架构")
    if model_args.get('eeg_eog_delayed_pool', False):
        name += '-DelayedPool'
    return name + ('-LocalGlobal' if model_args.get('temporal_module') == 'local_global' else '')


def input_metadata(config, model_args):
    validate_model_protocol(model_args)
    enabled = bool(model_args.get("apply_modality_mask", False))
    missing = config.get("missing")
    rate = float(missing["rate"]) if enabled and missing else 0.0
    stage = model_args.get("mask_stage", "after_encoder") if enabled else "none"
    complete_encoding = stage == "after_encoder"
    metadata = {"method": method_name(model_args, config),
            "selection_metric": config.get('selection_metric', 'macro_f1'),
            "selection_mode": "max",
            "input_condition": "missing_modalities" if rate > 0 else "complete_modalities",
            "mask_applied": enabled and missing is not None,
            "missing_rate": rate,
            "missing_protocol": missing,
            "mask_stage": stage,
            "complete_waveforms_encoded": complete_encoding,
            "normalization_scope": "observed_training_signals" if enabled and not complete_encoding else "complete_training_signals"}
    if model_args.get("architecture") in SUPPORTED_ARCHITECTURES:
        student = model_args['architecture'] == 'resnet_perceiver_student'
        baseline = model_args['architecture'] == BASELINE_ARCHITECTURE
        role = ("missing_modality_baseline" if baseline else
                "missing_modality_student" if student else "complete_modality_teacher")
        delayed_pool = model_args.get('eeg_eog_delayed_pool', False)
        frontend = MultiScaleResidualFrontend
        receptive_fields = frontend.delayed_pool_receptive_fields if delayed_pool else frontend.receptive_fields
        metadata.update(network_role=role, epoch_pooling="perceiver",
                        cnn_frontend=("overlap_multiscale_resnet_delayed_pool_v1"
                                      if delayed_pool else "overlap_multiscale_resnet_v1"),
                        eeg_eog_delayed_pool=delayed_pool,
                        cnn_kernels=list(frontend.kernel_sizes), cnn_output_stride=frontend.output_stride,
                        cnn_receptive_fields=list(receptive_fields),
                        perceiver_num_latents=model_args.get("perceiver_num_latents", 5),
                        perceiver_depth=model_args.get("perceiver_depth", 2),
                        fusion_depth=model_args.get("fusion_depth", 2),
                        temporal_module=model_args.get('temporal_module', 'transformer'),
                        local_kernel_size=(model_args.get('local_kernel_size', 3)
                                           if model_args.get('temporal_module') == 'local_global' else None))
        if baseline:
            metadata.update(initialization='random', training_views='single_mask_v1')
        if student:
            module_names = config.get('distillation', {}).get('module_names')
            if module_names:
                metadata['distillation_module_names'] = dict(module_names)
            reliability = config.get('distillation', {}).get('teacher_reliability')
            if reliability:
                metadata.update(teacher_reliability=reliability,
                                teacher_reliability_scope='valid_training_epochs_shared_by_A_B',
                                teacher_reliability_reduction='all_valid_epoch_mean',
                                teacher_reliability_cafd_reference='shared_soft_weighted_teacher_columns')
            if config.get('distillation', {}).get('prediction_gate') == SCKD_DKD_GATE:
                metadata['prediction_gate'] = SCKD_DKD_GATE
            if config.get('distillation', {}).get('prediction_gradient') == DPD_ERROR_GRADIENT:
                metadata['prediction_gradient'] = DPD_ERROR_GRADIENT
            if config.get('distillation', {}).get('prediction_variant') == CORRECTED_DKD_VARIANT:
                metadata.update(prediction_correction='proportional_true_and_wrong_class_probability_mass_v1',
                                prediction_correction_scope='teacher_wrong_valid_training_epochs',
                                prediction_target='shared_rectified_complete_teacher_distribution_for_tckd_and_nckd',
                                correction_temperature=config['distillation']['temperature'],
                                correction_reduction='all_valid_epoch_mean_without_group_reweighting',
                                correction_group_ce='unweighted_diagnostic',
                                correction_teacher_features='original_frozen_teacher_features',
                                correction_curriculum=False)
            views = config.get('distillation', {}).get('training_views', 'single_mask_v1')
            paired = views == PAIRED_TRAINING_VIEWS
            metadata.update(distillation_settings=config.get('distillation'),
                            local_readout=model_args.get('local_readout', False),
                            distillation_feature_stage='after_fusion_before_temporal',
                            distillation_scope='all_valid_epochs',
                            prediction_distillation=config.get('distillation', {}).get('prediction_variant', 'temperature_kl'),
                            cafd_variant=(None if config.get('distillation', {}).get('feature_variant') == PROTOTYPE_VARIANT
                                          else config.get('distillation', {}).get('cafd_variant', 'cmad_weighted_mse_stable_v1')),
                            feature_variant=config.get('distillation', {}).get('feature_variant'),
                            teacher_condition='frozen_complete_modalities',
                            distillation_training_views=views,
                            paired_mask_rule='roll_modality_columns_by_one' if paired else None,
                            training_view_reduction='mean' if paired else 'single',
                            inference_view='factual_mask_A')
            if model_args.get('compensation', False):
                metadata.update(feature_completion=model_args['completion'],
                                completion_stage='after_perceiver_before_fusion',
                                completion_target='frozen_teacher_same_epoch_same_modality',
                                completion_condition='observed_valid_features_in_same_epoch',
                                completion_shared_trunk=True,
                                completion_independent_modal_heads=True,
                                completion_temporal_context=False,
                                completion_hidden_dim=model_args['completion']['hidden_dim'],
                                completion_condition_detached=True,
                                completion_scope='missing_valid_nodes',
                                completion_reduction='per_view_per_modality_missing_mean',
                                generated_tokens_participate_in_fusion=True,
                                completion_gating=False)
                if task_completion_enabled(config.get('distillation')):
                    metadata.update(completion_objective='teacher_task_ce_v1',
                                    completion_target='true_stage_via_frozen_teacher_decoder',
                                    completion_task_scope='valid_incomplete_epochs',
                                    completion_task_reduction='per_view_class_weighted_ce',
                                    completion_task_input='teacher_observed_features_and_student_predicted_missing_features',
                                    completion_task_decoder='frozen_teacher_fusion_temporal_classifier',
                                    completion_reconstruction_is_diagnostic=True)
            if modal_enabled(config.get('distillation')):
                metadata.update(modal_distillation=config['distillation']['modal_distillation'],
                                modal_distillation_stage='after_perceiver_before_fusion',
                                modal_distillation_scope='observed_valid_student_queries',
                                modal_distillation_reference='same_modality_all_valid_complete_teacher_epochs',
                                modal_distillation_positive='same_modality_same_epoch',
                                modal_distillation_negative='same_modality_different_class',
                                modal_distillation_reduction='per_view_per_modality_query_mean')
            if temporal_prototype_enabled(config.get('distillation')):
                section = config['distillation']['temporal_prototype_distillation']
                sinkhorn = section['variant'] == TEMPORAL_PROTOTYPE_SINKHORN
                metadata.update(temporal_prototype_distillation=config['distillation']['temporal_prototype_distillation'],
                                temporal_prototype_stage='after_temporal_before_classifier',
                                temporal_prototype_scope='all_valid_epochs' if sinkhorn else 'valid_incomplete_epochs')
                if sinkhorn:
                    metadata.update(temporal_prototype_reference='complete_teacher_post_temporal_training_prototypes',
                                    temporal_prototype_loss='per_epoch_debiased_sinkhorn',
                                    temporal_prototype_cost='normalized_squared_distance_plus_cross_class_penalty',
                                    temporal_prototype_reduction='per_view_valid_epoch_mean')
            if modal_prototype_name(config.get('distillation')):
                modal_proto = config['distillation']['modal_prototype_distillation']
                reduction = ('per_view_per_modality_class_weighted_query_mean' if modal_proto.get('class_weighted')
                             else 'per_view_per_modality_query_mean')
                metadata.update(modal_prototype_distillation=modal_proto,
                                modal_prototype_stage='after_perceiver_before_fusion',
                                modal_prototype_scope='observed_valid_student_queries',
                                modal_prototype_reference='same_modality_fixed_complete_teacher_training_prototypes',
                                modal_prototype_reduction=reduction)
            if local_response_enabled(config.get('distillation')):
                metadata.update(local_response=config['distillation']['local_response'],
                                local_response_stage='cnn_output_before_position_and_perceiver',
                                local_response_scope='observed_valid_nodes_including_complete_epochs',
                                local_response_teacher_score=local_score_name(config.get('distillation')),
                                local_response_channel_weights='mean_absolute_teacher_task_gradient_over_local_positions',
                                local_response_attention='channel_weighted_squared_energy_l2_normalized',
                                local_response_loss='squared_l2_distance',
                                local_response_reduction='per_view_per_modality_usable_epoch_mean',
                                local_response_teacher_frozen=True,
                                local_response_student_second_order=False,
                                local_response_inference=False)
            historical = _historical_mid(config)
            if historical:
                _, stage, scope, reference, reduction = historical
                metadata.update(interaction_distillation=config['distillation']['interaction_distillation'],
                                interaction_distillation_stage=stage,
                                interaction_distillation_scope=scope,
                                interaction_distillation_reference=reference,
                                interaction_distillation_loss='normalized_squared_l2',
                                interaction_distillation_reduction=reduction)
            if config.get('distillation', {}).get('prediction_variant') == TRANSPORT_VARIANT:
                metadata.update(prediction_geometry='observed_teacher_local_modal_prototypes_v1',
                                prediction_transport='debiased_sinkhorn_non_target_v1',
                                prediction_distillation_scope='all_valid_epochs',
                                geometry_scale='full_class_offdiagonal_mean_before_target_removal')
            if config.get('distillation', {}).get('prediction_variant') == TDPD_VARIANT:
                metadata.update(prediction_geometry='complete_teacher_post_temporal_prototypes_v1',
                                prediction_geometry_stage='after_temporal_before_classifier',
                                prediction_geometry_condition='complete_modalities_shared_by_views',
                                prediction_transport='per_epoch_debiased_sinkhorn_non_target_v1',
                                prediction_distillation_scope='all_valid_epochs',
                                prediction_target='original_tckd',
                                geometry_scale='full_class_offdiagonal_mean_before_target_removal')
            if config.get('distillation', {}).get('prediction_variant') == CDPD_VARIANT:
                metadata.update(prediction_geometry='student_teacher_non_target_probability_points',
                                prediction_transport='conditional_batch_debiased_sinkhorn_v1',
                                prediction_distillation_scope='all_valid_epochs',
                                prediction_grouping='true_class_and_available_modalities',
                                prediction_group_reduction='valid_epoch_count_weighted',
                                prediction_point_cost='squared_euclidean',
                                prediction_target='original_tckd',
                                geometry_scale=None)
    completion = bool(model_args.get('compensation', False))
    metadata.update(compensation_enabled=completion,
                    compensation_stage='after_perceiver_before_fusion' if completion else 'none',
                    compensation_training=('fixed_teacher_task_ce' if task_completion_enabled(config.get('distillation'))
                                           else 'fixed_teacher_missing_feature_smooth_l1') if completion else None)
    auxiliary = bool(model_args.get('auxiliary_classification', False))
    student = model_args.get('architecture') == 'resnet_perceiver_student'
    metadata.update(teacher_auxiliary_enabled=auxiliary and not student,
                    teacher_loss=config.get('teacher_loss') if auxiliary and not student else None,
                    student_auxiliary_enabled=auxiliary and student,
                    student_loss=config.get('student_loss') if auxiliary and student else None,
                    student_auxiliary_scope='observed_valid_epochs' if auxiliary and student else None,
                    lr_schedule=config.get('lr_schedule'))
    return metadata
