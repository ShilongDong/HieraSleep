"""融合后在片段时间轴上并行建模局部邻域与整个窗口。"""
import torch
from torch import nn

from .transformer_blocks import AttentionBlock, PositionEncoding


class LocalGlobalTemporal(nn.Module):
    """局部残差卷积与单层全局Transformer，由逐片段、逐通道门控组合。"""
    def __init__(self, width, heads, feedforward_dim, dropout, kernel_size=3):
        super().__init__()
        if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError('local_kernel_size 必须为正奇数')
        self.local_norm = nn.LayerNorm(width)
        self.depthwise = nn.Conv1d(width, width, kernel_size,
                                   padding=kernel_size // 2, groups=width, bias=False)
        self.activation = nn.GELU()
        self.pointwise = nn.Conv1d(width, width, 1, bias=False)
        self.position = PositionEncoding(width, 5000, dropout)
        self.global_attention = AttentionBlock(width, heads, feedforward_dim, dropout)
        self.gate = nn.Linear(2 * width, width)
        # 初始两条路径各占一半，不预先偏向局部或全局路径。
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.output_norm = nn.LayerNorm(width)

    def local_features(self, sequence, valid):
        padding = ~valid[..., None]
        sequence = sequence.masked_fill(padding, 0.)
        # LayerNorm可学习偏置，必须在归一化之后再次清零，再进行时间卷积。
        local = self.local_norm(sequence).masked_fill(padding, 0.).transpose(1, 2)
        local = self.pointwise(self.activation(self.depthwise(local))).transpose(1, 2)
        return (sequence + local).masked_fill(padding, 0.)

    def forward(self, sequence, valid):
        padding = ~valid[..., None]
        sequence = sequence.masked_fill(padding, 0.)
        local = self.local_features(sequence, valid)
        global_input = self.position(sequence).masked_fill(padding, 0.)
        global_features = self.global_attention(global_input, padding_mask=~valid).masked_fill(padding, 0.)
        gate = self.gate(torch.cat((local, global_features), dim=-1)).sigmoid()
        # 两条路径各自已有残差，此处不重复叠加原输入。
        output = self.output_norm(gate * local + (1. - gate) * global_features)
        return output.masked_fill(padding, 0.)
