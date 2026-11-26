"""借鉴 CMAD 的可学习查询汇聚，使用原生 PyTorch 注意力实现。

只处理一个30秒片段内的 token；不同片段之间的关系由后续时序模块建模。
"""
import torch
from torch import nn


class GatedFeedForward(nn.Module):
    """Perceiver 使用带 GELU 门控的前馈网络。"""
    def __init__(self, width, hidden_dim, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.input = nn.Linear(width, hidden_dim * 2)
        self.output = nn.Sequential(nn.Linear(hidden_dim, width), nn.Dropout(dropout))

    def forward(self, x):
        value, gate = self.input(self.norm(x)).chunk(2, dim=-1)
        return self.output(value * torch.nn.functional.gelu(gate))


class PerceiverLayer(nn.Module):
    """查询读取模态序列，再通过查询之间的自注意力整合信息。"""
    def __init__(self, width, heads, feedforward_dim, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross_feedforward = GatedFeedForward(width, feedforward_dim, dropout)
        self.latent_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.latent_feedforward = GatedFeedForward(width, feedforward_dim, dropout)

    def forward(self, latents, tokens):
        context = self.context_norm(tokens)
        latents = latents + self.cross_attention(
            self.query_norm(latents), context, context, need_weights=False)[0]
        latents = latents + self.cross_feedforward(latents)
        normalized = self.latent_norm(latents)
        latents = latents + self.self_attention(normalized, normalized, normalized, need_weights=False)[0]
        return latents + self.latent_feedforward(latents)


class PerceiverPooling(nn.Module):
    """[有效片段数,局部位置数,D] → K个查询 → 均值与LayerNorm → [有效片段数,D]。"""
    def __init__(self, width, heads, feedforward_dim, dropout, num_latents=5, depth=2):
        super().__init__()
        if type(num_latents) is not int or num_latents < 1 or type(depth) is not int or depth < 1:
            raise ValueError("Perceiver 的查询数量和层数必须为正整数")
        self.latents = nn.Parameter(torch.empty(1, num_latents, width))
        nn.init.normal_(self.latents, std=0.02)
        self.layers = nn.ModuleList([
            PerceiverLayer(width, heads, feedforward_dim, dropout) for _ in range(depth)])
        self.output_norm = nn.LayerNorm(width)

    def forward(self, tokens):
        latents = self.latents.expand(tokens.shape[0], -1, -1)
        for layer in self.layers:
            latents = layer(latents, tokens)
        return self.output_norm(latents.mean(dim=1))
