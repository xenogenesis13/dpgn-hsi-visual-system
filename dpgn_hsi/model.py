"""Two-layer Distribution Propagation Graph Network (DPGN) and MMD loss."""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGraphConv(nn.Module):
    """Symmetric normalized graph convolution layer.

    Supports both raw adjacency matrices (automatically adds self-loops and
    computes ``D^-1/2 (A + I) D^-1/2``) and pre-normalized sparse/dense
    propagation matrices when ``adj_is_normalized=True``.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        adj_is_normalized: bool = False,
    ) -> torch.Tensor:
        if adj.device != x.device:
            adj = adj.to(x.device)

        if adj_is_normalized:
            propagated = torch.sparse.mm(adj, x) if adj.is_sparse else adj @ x
            return self.linear(propagated)

        eye = torch.eye(adj.size(0), device=x.device, dtype=adj.dtype)
        a_hat = adj + eye
        degree = a_hat.sum(dim=1)
        d_inv_sqrt = torch.pow(degree + 1e-8, -0.5)
        a_norm = d_inv_sqrt.view(-1, 1) * a_hat * d_inv_sqrt.view(1, -1)
        return self.linear(a_norm @ x)


class DPGN(nn.Module):
    """Two-layer Distribution Propagation Graph Network for HSI classification."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_classes: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout = dropout

        self.gc1 = SimpleGraphConv(input_dim, hidden_dim)
        self.gc2 = SimpleGraphConv(hidden_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        return_features: bool = False,
        adj_is_normalized: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        hidden = F.relu(self.gc1(x, adj, adj_is_normalized=adj_is_normalized))
        if self.dropout > 0.0:
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        logits = self.gc2(hidden, adj, adj_is_normalized=adj_is_normalized)
        if return_features:
            return logits, hidden
        return logits


def compute_mmd_loss(source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
    """Linear-time first-order Maximum Mean Discrepancy (MMD) domain alignment loss."""
    mean_diff = source_features.mean(dim=0) - target_features.mean(dim=0)
    return torch.sum(mean_diff * mean_diff)
