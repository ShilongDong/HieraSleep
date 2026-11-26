"""共享逐片段条件MLP：按模态独立输出缺失的Perceiver层特征。"""
import torch
from torch import nn


COMPLETION_VARIANT = 'observed_epoch_shared_mlp_v1'


class FeatureCompletion(nn.Module):
    """输入[B,T,M,D]；仅使用同一片段的可用特征和掩码，条件分支detach。

    一个共享隐藏层、各目标模态独立线性输出头。A/B调用同一个实例，输出
    只在缺失有效位置非零；没有片段间/样本间通信或生成特征递归反馈。
    """
    def __init__(self, keys, width, hidden_dim=128, dropout=0.1,
                 variant=COMPLETION_VARIANT, detach_condition=True):
        super().__init__()
        self.keys, self.width = tuple(keys), width
        count = len(self.keys)
        self.trunk = nn.Sequential(nn.Linear(count * width + count, hidden_dim),
                                   nn.GELU(), nn.Dropout(dropout))
        # 各输出头等价于一个Linear(hidden_dim, count*width)按模态拆行。
        self.output_heads = nn.ModuleDict({key: nn.Linear(hidden_dim, width) for key in self.keys})

    def forward(self, features, valid, available):
        observed = valid[..., None] & available
        missing = valid[..., None] & ~available
        selected = missing.any(-1)
        # 没有缺失时不运行MLP，不消耗dropout随机数；零损失可安全反向。
        prediction = features.new_zeros(features.shape) + self.trunk[0].weight.sum() * 0.
        if not selected.any():
            return prediction
        if ((observed.sum(-1) == 0) & valid).any():
            raise ValueError('补全要求每个有效片段至少有一个可用模态')
        visible = observed[selected]
        condition = features[selected].detach().masked_fill(~visible[..., None], 0.)
        inputs = torch.cat([condition.flatten(1), visible.to(features.dtype)], dim=-1)
        hidden = self.trunk(inputs)
        generated = torch.stack([self.output_heads[key](hidden) for key in self.keys], dim=1)
        prediction[selected] = generated.masked_fill(~missing[selected].unsqueeze(-1), 0.)
        return prediction
