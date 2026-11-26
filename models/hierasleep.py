"""多尺度残差CNN与Perceiver完整教师，以及编码后遮挡、可选特征补全的学生。
各模态独立编码，保留片段级融合和窗口内时序分类。
"""
import torch
from torch import nn
from .transformer_blocks import PositionEncoding, AttentionBlock, AttentionStack, ModalEpochEncoder, HeartRateEpochEncoder
from .local_global import LocalGlobalTemporal
from .local_readout import ClassLocalReadout
from .feature_completion import FeatureCompletion
from data_loader.tasks import task_spec
from utils.config import BASELINE_ARCHITECTURE, validate_model_protocol, SUPPORTED_ARCHITECTURES


class HieraSleep(nn.Module):
    def __init__(self, mode="both", feature_dim=128, dropout=0.3, num_heads=8,
                 feedforward_dim=512, architecture="resnet_perceiver_teacher", dataset=None, apply_modality_mask=False, mask_stage="after_encoder",
                 compensation=False, auxiliary_classification=False,
                 perceiver_num_latents=5, perceiver_depth=2, fusion_depth=None,
                 temporal_module='transformer', local_kernel_size=3, completion=None, local_readout=False,
                 eeg_eog_delayed_pool=False):
        super().__init__()
        if architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError("不支持的模型架构")
        self.architecture = architecture
        self.is_teacher = architecture == "resnet_perceiver_teacher"
        self.is_student = architecture == "resnet_perceiver_student"
        self.fusion_depth = 2 if fusion_depth is None else fusion_depth
        if type(self.fusion_depth) is not int or self.fusion_depth < 1:
            raise ValueError("fusion_depth 必须为正整数")
        validate_model_protocol(dict(architecture=architecture, mode=mode,
                                     compensation=compensation, apply_modality_mask=apply_modality_mask,
                                     mask_stage=mask_stage, auxiliary_classification=auxiliary_classification,
                                     temporal_module=temporal_module, local_kernel_size=local_kernel_size,
                                     completion=completion, feature_dim=feature_dim, local_readout=local_readout,
                                     eeg_eog_delayed_pool=eeg_eog_delayed_pool, dataset=dataset))
        self.input_shapes, self.class_names = task_spec(dataset)
        self.num_classes = len(self.class_names)
        if mode != "both" and mode not in self.input_shapes:
            raise ValueError(f"mode 必须是 both 或 {list(self.input_shapes)} 中的一个模态")
        if type(feature_dim) is not int or feature_dim < 8 or feature_dim % 8:
            raise ValueError("feature_dim 必须为至少 8 的 8 倍数")
        if type(num_heads) is not int or num_heads < 1 or feature_dim % num_heads:
            raise ValueError("num_heads 必须为正整数且整除 feature_dim")
        if type(feedforward_dim) is not int or feedforward_dim < 1:
            raise ValueError("feedforward_dim 必须为正整数")
        self.mode, self.width = mode, feature_dim
        validate_model_protocol({"mask_stage": mask_stage})
        self.apply_modality_mask = apply_modality_mask
        self.mask_stage = mask_stage
        keys = tuple(self.input_shapes) if mode == "both" else (mode,)
        pooling_args = dict(num_latents=perceiver_num_latents, perceiver_depth=perceiver_depth)
        self.encoders = nn.ModuleDict({key: (HeartRateEpochEncoder(feature_dim, num_heads, feedforward_dim, dropout, **pooling_args)
            if key == "heart_rate" else ModalEpochEncoder(feature_dim, num_heads, feedforward_dim, dropout,
                                                         in_channels=self.input_shapes[key][0],
                                                         input_samples=self.input_shapes[key][1],
                                                         delayed_pool=eeg_eog_delayed_pool and key in ("eeg", "eog"),
                                                         **pooling_args)) for key in keys})
        self.fusion_cls = nn.Parameter(torch.empty(1, 1, feature_dim))
        self.modal_embedding = nn.Parameter(torch.empty(1, len(keys), feature_dim))
        nn.init.normal_(self.fusion_cls, std=0.02)
        nn.init.normal_(self.modal_embedding, std=0.02)
        self.cross = (AttentionStack(feature_dim, num_heads, feedforward_dim, dropout, self.fusion_depth)
                      if self.fusion_depth > 1 else AttentionBlock(feature_dim, num_heads, feedforward_dim, dropout))
        self.temporal_module = temporal_module
        if temporal_module == 'local_global':
            self.temporal = LocalGlobalTemporal(feature_dim, num_heads, feedforward_dim, dropout, local_kernel_size)
        else:
            # 未显式记录新结构的旧检查点仍按原参数名构建，可严格加载和续训。
            self.sequence_position = PositionEncoding(feature_dim, 5000, dropout)
            self.temporal = AttentionBlock(feature_dim, num_heads, feedforward_dim, dropout)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, self.num_classes))
        self.compensation_enabled = compensation
        if compensation:
            self.completion = FeatureCompletion(keys, feature_dim, **completion)
            self.generated_embedding = nn.Parameter(torch.zeros(1, 1, len(keys), feature_dim))
        self.auxiliary_classification = auxiliary_classification
        self.auxiliary_heads = nn.ModuleDict({
            key: nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, self.num_classes))
            for key in keys} if auxiliary_classification else {})
        self.local_readout = ClassLocalReadout(feature_dim, self.num_classes, dropout) if local_readout else None

    def encode_modalities(self, eeg, eog=None, lengths=None, modality_mask=None, force_complete=False,
                          return_local_tokens=False):
        """返回汇聚特征、掩码，可选保留有效片段在汇聚前的局部 token。"""
        if (self.is_student or self.architecture == BASELINE_ARCHITECTURE) and modality_mask is None and not force_complete:
            raise ValueError("缺失分期模型需要显式提供modality_mask，不能静默使用完整模态")
        signals = eeg if isinstance(eeg, dict) else {"eeg": eeg, "eog": eog}
        first = signals[next(iter(self.encoders))]
        batch, time = first.shape[:2]
        for key in self.encoders:
            x = signals.get(key)
            if x is None or x.ndim != 4 or tuple(x.shape) != (batch, time, *self.input_shapes[key]):
                raise ValueError(f"{key} 必须为 [B,T,{self.input_shapes[key]}]")
        if lengths is None:
            lengths = torch.full((batch,), time, device=first.device, dtype=torch.long)
        lengths = torch.as_tensor(lengths, device=first.device)
        if lengths.shape != (batch,) or lengths.is_floating_point() or torch.any((lengths < 1) | (lengths > time)):
            raise ValueError("lengths 必须为每条序列的有效整数片段数，范围为 1 到 T")
        valid = torch.arange(time, device=first.device)[None, :] < lengths[:, None]
        keys = tuple(self.encoders)
        available = valid[:, :, None].expand(batch, time, len(keys))
        if self.apply_modality_mask and modality_mask is not None and not force_complete:
            modality_mask = torch.as_tensor(modality_mask, device=first.device)
            all_keys = tuple(self.input_shapes)
            if modality_mask.shape != (batch, time, len(all_keys)) or not torch.all((modality_mask == 0) | (modality_mask == 1)):
                raise ValueError("modality_mask 必须为 [B,T,模态数] 的 0/1 数组")
            columns = [all_keys.index(key) for key in keys]
            available = available & modality_mask[:, :, columns].bool()
        if torch.any(valid & ~available.any(-1)):
            raise ValueError("每个有效片段必须至少有一个所选模态可用")
        complete_modalities, local_tokens = [], []
        for key, encoder in self.encoders.items():
            # 所有有效完整波形先编码；编码后才应用缺失掩码，填充不进入编码器。
            if valid.any():
                if return_local_tokens:
                    encoded, local = encoder(signals[key][valid], return_local_tokens=True)
                    local_tokens.append(local)
                else:
                    encoded = encoder(signals[key][valid])
                features = encoded.new_zeros((batch, time, self.width))
                features[valid] = encoded
            else:
                features = first.new_zeros((batch, time, self.width))
            complete_modalities.append(features)
        result = torch.stack(complete_modalities, dim=2), valid, available
        return (*result, local_tokens) if return_local_tokens else result

    def fuse_modalities(self, features, valid, available=None):
        """对每个有效片段融合，缺失模态在每层注意力中屏蔽。"""
        tokens = features[valid] + self.modal_embedding
        tokens = torch.cat([self.fusion_cls.expand(tokens.shape[0], -1, -1), tokens], dim=1)
        fusion_mask = None
        if available is not None:
            fusion_mask = torch.cat([torch.zeros((tokens.shape[0], 1), dtype=torch.bool, device=tokens.device),
                                     ~available[valid]], dim=1)
        # 所有模态 token 经过完整融合层后，才读取最终 CLS。
        epoch_features = self.cross(tokens, padding_mask=fusion_mask)[:, 0]
        sequence = epoch_features.new_zeros((*valid.shape, self.width))
        sequence[valid] = epoch_features
        return sequence

    def encode_fused(self, eeg, eog=None, lengths=None, modality_mask=None, force_complete=False):
        """先编码、后遮挡，再执行片段内模态融合。"""
        full, valid, available = self.encode_modalities(eeg, eog, lengths, modality_mask, force_complete)
        sequence, _ = self.complete_and_fuse(full, valid, available)
        missing = valid & ~available.all(-1)
        return sequence, valid, available, missing

    def encode_temporal(self, sequence, valid):
        """保留每个片段的位置，返回分类器之前的时序上下文特征。"""
        if self.temporal_module == 'local_global':
            sequence = self.temporal(sequence, valid)
        else:
            sequence = self.temporal(self.sequence_position(sequence), padding_mask=~valid)
        return sequence.masked_fill(~valid[:, :, None], 0.)

    def classify_features(self, sequence, valid, return_temporal_features=False):
        temporal = self.encode_temporal(sequence, valid)
        logits = self.classifier(temporal).masked_fill(~valid[:, :, None], 0.)
        return (logits, temporal) if return_temporal_features else logits

    def complete_and_fuse(self, full, valid, available):
        observed = full.masked_fill(~available[..., None], 0.)
        predictions = None
        fusion_available = available if self.apply_modality_mask else None
        if self.compensation_enabled:
            predictions = self.completion(full, valid, available)
            missing = valid[..., None] & ~available
            observed = torch.where(missing[..., None], predictions + self.generated_embedding, observed)
            # 生成节点参与融合；原始available仍在details中作为来源/监督掩码。
            fusion_available = valid[..., None].expand_as(available)
        return self.fuse_modalities(observed, valid, fusion_available), predictions

    def predict_encoded(self, full, valid, available, return_temporal_features=False, return_auxiliary=False,
                        local_tokens=None):
        """按指定掩码融合和分类，配对路径共享一次CNN/Perceiver编码。"""
        sequence, predictions = self.complete_and_fuse(full, valid, available)
        need_temporal = return_temporal_features or self.local_readout is not None
        logits = self.classify_features(sequence, valid, return_temporal_features=need_temporal)
        if need_temporal:
            logits, temporal = logits
        if self.local_readout is not None:
            correction = self.local_readout(temporal[valid], local_tokens, available[valid], self.modal_embedding)
            delta = torch.zeros_like(logits)
            delta[valid] = correction.to(dtype=logits.dtype)
            logits = logits + delta
        details = {"logits": logits, "features": sequence,
                   "available": available, "missing": valid & ~available.all(-1), "valid": valid}
        if predictions is not None:
            details['completion_predictions'] = predictions
        if return_temporal_features:
            details['temporal_features'] = temporal
        if return_auxiliary:
            outputs = {}
            for column, (key, head) in enumerate(self.auxiliary_heads.items()):
                selected = valid & available[:, :, column]
                prediction = logits.new_zeros(logits.shape)
                if selected.any():
                    prediction[selected] = head(full[:, :, column][selected])
                outputs[key] = prediction
            details['auxiliary_logits'] = outputs
        return details

    def forward(self, eeg, eog=None, lengths=None, modality_mask=None, return_details=False,
                return_auxiliary=False, paired_views=False, return_modal_features=False,
                return_temporal_features=False):
        if return_auxiliary and not self.auxiliary_classification:
            raise ValueError('当前模型未启用辅助分类头')
        if paired_views and not self.is_student:
            raise ValueError('配对缺失视图仅用于学生训练')
        readout_enabled = self.local_readout is not None
        encoded = self.encode_modalities(eeg, eog, lengths, modality_mask, return_local_tokens=readout_enabled)
        full, valid, available = encoded[:3]
        local_tokens = encoded[3] if readout_enabled else None
        details = self.predict_encoded(full, valid, available, return_temporal_features, return_auxiliary, local_tokens)
        logits = details['logits']
        if paired_views:
            # EEG/EOG交换可用性；三模态循环移位，保持每片段缺失数和连续块位置。
            paired_available = available.roll(1, dims=-1)
            details['paired'] = (self.predict_encoded(full, valid, paired_available, return_temporal_features,
                                                      return_auxiliary, local_tokens)
                                 if not torch.equal(available, paired_available) else None)
        if return_details or return_auxiliary or paired_views or return_modal_features or return_temporal_features:
            if return_modal_features:
                details['modal_features'] = full
                if details.get('paired') is not None:
                    details['paired']['modal_features'] = full
            return details
        return logits
