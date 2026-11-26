"""多尺度残差波形编码、片段内汇聚和注意力模块。"""
import math
import torch
from torch import nn
from .perceiver import PerceiverPooling
from .resnet_frontend import MultiScaleResidualFrontend


class PositionEncoding(nn.Module):
    """片段内部和片段之间分别使用正弦位置编码。"""
    def __init__(self, width, max_length, dropout):
        super().__init__()
        position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.) / width))
        encoding = torch.zeros(max_length, width)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("encoding", encoding.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if x.shape[1] > self.encoding.shape[1]:
            raise ValueError("序列长度超过位置编码上限")
        return self.dropout(x + self.encoding[:, :x.shape[1]].to(dtype=x.dtype))


class AttentionBlock(nn.Module):
    """多头自注意力、前馈网络、残差和归一化。"""
    def __init__(self, width, heads, feedforward_dim, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, feedforward_dim), nn.GELU(),
                                         nn.Dropout(dropout), nn.Linear(feedforward_dim, width), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x, padding_mask=None):
        attended = self.attention(x, x, x, key_padding_mask=padding_mask, need_weights=False)[0]
        x = self.norm1(x + self.dropout(attended))
        return self.norm2(x + self.feedforward(x))


class AttentionStack(nn.Module):
    """保留全部 token 逐层交互，最后再由调用方读取融合 CLS。"""
    def __init__(self, width, heads, feedforward_dim, dropout, depth):
        super().__init__()
        self.layers = nn.ModuleList([
            AttentionBlock(width, heads, feedforward_dim, dropout) for _ in range(depth)])

    def forward(self, x, padding_mask=None):
        for layer in self.layers:
            x = layer(x, padding_mask=padding_mask)
        return x


class ModalEpochEncoder(nn.Module):
    """重叠卷积、多尺度残差编码后，以Perceiver汇聚片段内信息。"""
    def __init__(self, width, heads, feedforward_dim, dropout, in_channels=1,
                 num_latents=5, perceiver_depth=2, input_samples=3000, delayed_pool=False):
        super().__init__()
        self.frontend = MultiScaleResidualFrontend(in_channels, width, delayed_pool=delayed_pool)
        token_count = self.frontend.output_length(input_samples)
        self.pooling = "perceiver"
        self.position = PositionEncoding(width, token_count, dropout)
        self.perceiver = PerceiverPooling(width, heads, feedforward_dim, dropout, num_latents, perceiver_depth)

    def forward(self, x, return_local_tokens=False):
        tokens = self.position(self.frontend(x))
        pooled = self.perceiver(tokens)
        return (pooled, tokens) if return_local_tokens else pooled


class HeartRateEpochEncoder(nn.Module):
    """心率每段只有30点，使用小卷积核，不伪造为3000点波形。"""
    def __init__(self, width, heads, feedforward_dim, dropout,
                 num_latents=5, perceiver_depth=2):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, width // 2, 3, padding=1), nn.GELU(),
                                  nn.Conv1d(width // 2, width, 3, padding=1), nn.GELU(),
                                  nn.BatchNorm1d(width))
        self.pooling = "perceiver"
        self.position = PositionEncoding(width, 30, dropout)
        self.perceiver = PerceiverPooling(width, heads, feedforward_dim, dropout, num_latents, perceiver_depth)

    def forward(self, x, return_local_tokens=False):
        tokens = self.position(self.conv(x).transpose(1, 2))
        pooled = self.perceiver(tokens)
        return (pooled, tokens) if return_local_tokens else pooled
