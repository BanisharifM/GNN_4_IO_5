"""
Drop-in baseline GNN models for I/O performance prediction at the same
architectural shape as the production GAT.

Cluster 2026 reviewers asked whether GAT's message-passing operator adds
value over other graph layers. This module supplies SAGE, GIN, GINE,
TransformerConv, GAT, and GCN controls for a shared graph and training
driver. Output widths follow the GAT layout, but parameter counts vary
by operator and must be reported separately.

These are GNN controls. No graph-augmented tabular baseline is implemented.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GINConv,
    GINEConv,
    SAGEConv,
    TransformerConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.nn.norm import LayerNorm


def _build_conv_layer(arch: str, in_dim: int, out_dim: int, heads: int,
                      dropout: float, edge_dim: int):
    """Construct one PyG message-passing layer matching the chosen arch.

    Returns the layer plus the OUTPUT channel count after that layer.
    Multi-head architectures use heads * out_dim for compatibility with
    the existing GAT layer dimensioning.
    """
    arch = arch.lower()
    if arch == 'sage':
        # GraphSAGE has no heads; match the GAT layer's output width.
        return SAGEConv(in_dim, out_dim * heads, normalize=False), out_dim * heads
    if arch == 'gin':
        # GIN ignores edge attributes; we still feed edges via the graph
        # but the layer applies a sum aggregation only.
        mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim * heads),
            nn.ReLU(),
            nn.Linear(out_dim * heads, out_dim * heads),
        )
        return GINConv(mlp, train_eps=True), out_dim * heads
    if arch == 'gine':
        # GIN with edge features. Edges are projected to hidden_dim then
        # added to neighbor messages.
        mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim * heads),
            nn.ReLU(),
            nn.Linear(out_dim * heads, out_dim * heads),
        )
        return GINEConv(mlp, train_eps=True, edge_dim=edge_dim), out_dim * heads
    if arch == 'gt':
        # TransformerConv with multiple heads and edge attributes.
        return TransformerConv(in_dim, out_dim, heads=heads,
                               dropout=dropout, edge_dim=edge_dim,
                               concat=True, beta=False), out_dim * heads
    if arch == 'gat':
        return GATConv(in_dim, out_dim, heads=heads, dropout=dropout,
                       edge_dim=edge_dim, add_self_loops=True,
                       concat=True), out_dim * heads
    if arch == 'gcn':
        # GCN has no heads; match the other layers' output width. GCNConv consumes edge_weight
        # (scalar per edge) rather than edge_attr (tensor); the forward
        # path strips the unsqueezed last dim before calling.
        return GCNConv(in_dim, out_dim * heads, normalize=True,
                       add_self_loops=True), out_dim * heads
    raise ValueError(f'unknown arch: {arch}')


class GraphBaselineNetwork(nn.Module):
    """A GNN whose per-layer operator is chosen by `arch`.

    Shape contract (matching production-arch GAT for fair comparison):
      input -> Linear(num_features [+4 aug] -> hidden) ->
        L conv layers, each with `heads` heads ->
      Linear predictor (-> hidden -> hidden/2 -> 1)
    """

    def __init__(
        self,
        num_features: int,
        arch: str = 'sage',
        hidden_channels: int = 512,
        num_layers: int = 2,
        heads: list[int] | tuple[int, ...] = (8, 1),
        dropout: float = 0.05,
        edge_dim: int = 1,
        pool_type: str = 'mean',
        residual: bool = True,
        layer_norm: bool = True,
        feature_augmentation: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.arch = arch.lower()
        self.num_features = num_features
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        if isinstance(heads, int):
            heads = [heads] * num_layers
        self.heads = list(heads)
        if len(self.heads) != num_layers:
            self.heads = [self.heads[0]] * num_layers
        self.dropout = dropout
        self.residual = residual
        self.layer_norm = layer_norm
        self.feature_augmentation = feature_augmentation
        self.dtype = dtype

        aug_features = num_features + (4 if feature_augmentation else 0)
        self.input_proj = nn.Linear(aug_features, hidden_channels)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList() if layer_norm else None
        self.res_projs = nn.ModuleList() if residual else None
        in_dim = hidden_channels
        for i in range(num_layers):
            conv, out_total = _build_conv_layer(
                self.arch, in_dim, hidden_channels, self.heads[i],
                dropout if i < num_layers - 1 else 0.0, edge_dim,
            )
            self.convs.append(conv)
            if layer_norm:
                self.norms.append(LayerNorm(out_total))
            if residual:
                if in_dim != out_total:
                    self.res_projs.append(nn.Linear(in_dim, out_total))
                else:
                    self.res_projs.append(nn.Identity())
            in_dim = out_total

        if pool_type == 'mean':
            self.pool = global_mean_pool
        elif pool_type == 'max':
            self.pool = global_max_pool
        elif pool_type == 'add':
            self.pool = global_add_pool
        else:
            raise ValueError(f'unknown pool: {pool_type}')

        final_channels = in_dim
        self.predictor = nn.Sequential(
            nn.Linear(final_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, 1),
        )

        self.reset_parameters()
        self.to(dtype=dtype)

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def augment(self, x: torch.Tensor) -> torch.Tensor:
        if not self.feature_augmentation:
            return x
        return torch.cat([
            x, x.mean(1, keepdim=True), x.std(1, keepdim=True),
            x.min(1, keepdim=True)[0], x.max(1, keepdim=True)[0],
        ], dim=1)

    def _conv_forward(self, conv, x, edge_index, edge_attr):
        # GIN ignores edge_attr; GINE / GAT / GT / SAGE / GCN accept it
        # in different shapes.
        if isinstance(conv, GINConv):
            return conv(x, edge_index)
        if isinstance(conv, SAGEConv):
            return conv(x, edge_index)
        if isinstance(conv, GCNConv):
            # GCN takes edge_weight as a 1-D tensor of scalars, not an
            # edge_attr tensor. Squeeze if we got an (E,1) tensor.
            ew = edge_attr
            if ew is not None and ew.ndim == 2 and ew.shape[1] == 1:
                ew = ew.squeeze(-1)
            return conv(x, edge_index, ew)
        # GINEConv, TransformerConv, GATConv accept edge_attr (E, edge_dim).
        if edge_attr is not None and edge_attr.ndim == 1:
            edge_attr = edge_attr.unsqueeze(-1)
        return conv(x, edge_index, edge_attr)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        return_attention: bool = False,
    ):
        x = self.augment(x.to(dtype=self.dtype))
        if edge_attr is not None:
            edge_attr = edge_attr.to(dtype=self.dtype)
        x = self.input_proj(x)
        x = F.relu(x)

        for i, conv in enumerate(self.convs):
            identity = x
            x = self._conv_forward(conv, x, edge_index, edge_attr)
            if i < self.num_layers - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            if self.layer_norm:
                x = self.norms[i](x)
            if self.residual:
                x = x + self.res_projs[i](identity)

        if batch is not None:
            graph_x = self.pool(x, batch)
        else:
            graph_x = x

        out = self.predictor(graph_x)
        if return_attention:
            return out, None
        return out


def create_baseline_model(
    num_features: int,
    arch: str,
    hidden_channels: int = 512,
    num_layers: int = 2,
    heads=(8, 1),
    dropout: float = 0.05,
    edge_dim: int = 1,
    residual: bool = True,
    layer_norm: bool = True,
    feature_augmentation: bool = True,
    dtype: torch.dtype = torch.float32,
):
    """Factory matching create_gat_model's signature for swap-in use."""
    return GraphBaselineNetwork(
        num_features=num_features,
        arch=arch,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        heads=list(heads),
        dropout=dropout,
        edge_dim=edge_dim,
        residual=residual,
        layer_norm=layer_norm,
        feature_augmentation=feature_augmentation,
        dtype=dtype,
    )
