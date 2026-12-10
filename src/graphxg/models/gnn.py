"""GATv2 graph xG model.

encoder (Linear+BN) -> 2x GATv2Conv (heads, edge_dim) with residual+BN
-> readout = concat(shooter-node embedding, mean pool, graph features) -> MLP -> logit.
Returns a logit; apply sigmoid for probability (BCEWithLogitsLoss in training).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, global_mean_pool

from graphxg.data.build_graphs import EDGE_DIM, SHOOTER_COL


class GraphXG(nn.Module):
    def __init__(
        self, in_dim: int = 12, graph_dim: int = 33, hidden: int = 48,
        heads: int = 4, layers: int = 2, dropout: float = 0.3,
        edge_dim: int = EDGE_DIM, shooter_col: int = SHOOTER_COL,
    ):
        super().__init__()
        assert hidden % heads == 0, "hidden must be divisible by heads"
        self.shooter_col = shooter_col
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU())
        self.convs = nn.ModuleList(
            GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim)
            for _ in range(layers)
        )
        self.bns = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(layers))
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + graph_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, data) -> torch.Tensor:
        x, ei, ea, batch = data.x, data.edge_index, data.edge_attr, data.batch
        h = self.enc(x)
        for conv, bn in zip(self.convs, self.bns):
            h = bn(torch.relu(conv(h, ei, ea)) + h)  # residual
        shooter_emb = h[x[:, self.shooter_col] == 1]   # one shooter per graph -> [B, hidden]
        pooled = global_mean_pool(h, batch)            # [B, hidden]
        z = torch.cat([shooter_emb, pooled, data.u], dim=1)
        return self.head(z).squeeze(-1)                # [B] logits
