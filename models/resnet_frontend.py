"""重叠卷积与多尺度残差前端，输出保留时间顺序的局部 token。

借鉴 NeuroNet 的3/5/7卷积核残差分支；采用同尺寸填充与投影捷径，
不使用原短窗骨干的固定平均池化、裁剪或展平操作。
"""
import torch
from torch import nn


class ResidualConvBlock(nn.Module):
    """两层卷积构成的残差块；降采样时同步投影捷径。"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, pool_after=False):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride,
                               padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.activation = nn.GELU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = (nn.Identity() if stride == 1 and in_channels == out_channels else
                         nn.Sequential(nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                                       nn.BatchNorm1d(out_channels)))
        self.post_pool = nn.MaxPool1d(3, stride=2, padding=1) if pool_after else nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.activation(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.post_pool(self.activation(x + residual))


class MultiScaleResidualFrontend(nn.Module):
    """3000 点输出 94 个时间 token，首个池化可放到各分支的首个残差块之后。"""
    kernel_sizes = (3, 5, 7)
    output_stride = 32
    receptive_fields = (195, 379, 563)
    delayed_pool_receptive_fields = (187, 363, 539)

    def __init__(self, in_channels, width, delayed_pool=False):
        super().__init__()
        stem_width = max(width // 4, 8)
        middle_width = max(width * 3 // 8, 8)
        branch_width = max(width // 2, 8)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_width, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(stem_width), nn.GELU(),
            nn.Identity() if delayed_pool else nn.MaxPool1d(3, stride=2, padding=1))
        if delayed_pool:
            self.receptive_fields = self.delayed_pool_receptive_fields
        self.branches = nn.ModuleList([
            nn.Sequential(
                ResidualConvBlock(stem_width, stem_width, kernel, pool_after=delayed_pool),
                ResidualConvBlock(stem_width, stem_width, kernel, stride=2),
                ResidualConvBlock(stem_width, middle_width, kernel, stride=2),
                ResidualConvBlock(middle_width, branch_width, kernel, stride=2))
            for kernel in self.kernel_sizes])
        # 同一输出位置对应相同时间网格，在通道维融合不同范围的信息。
        self.projection = nn.Sequential(
            nn.Conv1d(branch_width * len(self.kernel_sizes), width, 1, bias=False),
            nn.BatchNorm1d(width), nn.GELU())

    @classmethod
    def output_length(cls, samples):
        return (samples + cls.output_stride - 1) // cls.output_stride

    def forward(self, x):
        x = self.stem(x)
        features = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.projection(features).transpose(1, 2)
