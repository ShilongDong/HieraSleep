"""用每个类别的查询回读当前片段可用的局部信号。"""
import torch
from torch import nn


class ClassLocalReadout(nn.Module):
    def __init__(self, feature_dim, num_classes, dropout, width=32, heads=4):
        super().__init__()
        self.context_projection = nn.Linear(feature_dim, width)
        self.class_queries = nn.Parameter(torch.empty(num_classes, width))
        nn.init.normal_(self.class_queries, std=0.02)
        self.token_norm = nn.LayerNorm(feature_dim)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True,
                                               kdim=feature_dim, vdim=feature_dim)
        self.correction = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.correction.weight)

    def forward(self, temporal, local_tokens, available, modal_embedding):
        """只处理有效片段，按本视图掩码读取每段自己的局部 token。"""
        queries = self.context_projection(temporal)[:, None, :] + self.class_queries
        tokens, masks = [], []
        for column, local in enumerate(local_tokens):
            tokens.append(local + modal_embedding[:, column:column + 1])
            masks.append(~available[:, column:column + 1].expand(-1, local.shape[1]))
        missing = torch.cat(masks, dim=1)
        context = torch.cat(tokens, dim=1).masked_fill(missing[..., None], 0.)
        context = self.token_norm(context)
        evidence, _ = self.attention(queries, context, context, key_padding_mask=missing, need_weights=False)
        return self.correction(evidence).squeeze(-1)
