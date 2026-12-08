"""Spectral-spatial sparse KNN graph construction for HSI transductive propagation."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def build_graph_features(
    x_processed: np.ndarray,
    valid_rows: np.ndarray,
    valid_cols: np.ndarray,
    height: int,
    width: int,
    spatial_weight: float = 3.0,
) -> np.ndarray:
    """Combine standardized spectral embeddings with normalized 2D spatial coordinates."""
    spectral_scaler = StandardScaler()
    x_graph = spectral_scaler.fit_transform(x_processed).astype(np.float32)

    row_norm = valid_rows.astype(np.float32) / max(height - 1, 1)
    col_norm = valid_cols.astype(np.float32) / max(width - 1, 1)
    coords = np.stack([row_norm, col_norm], axis=1) * float(spatial_weight)
    return np.concatenate([x_graph, coords.astype(np.float32)], axis=1).astype(np.float32)


def build_sparse_knn_adj_normalized(graph_features: np.ndarray, k: int = 10) -> sp.csr_matrix:
    """Construct symmetric normalized sparse adjacency ``D^-1/2 (A + I) D^-1/2``."""
    n = int(graph_features.shape[0])
    if n <= 1:
        return sp.eye(n, dtype=np.float32, format="csr")

    k_eff = max(1, min(int(k), n - 1))
    nbrs = NearestNeighbors(n_neighbors=k_eff + 1, algorithm="auto", metric="euclidean", n_jobs=-1)
    nbrs.fit(graph_features)
    _, indices = nbrs.kneighbors(graph_features)

    neighbor_indices = indices[:, 1:]
    rows = np.repeat(np.arange(n), k_eff)
    cols = neighbor_indices.reshape(-1)
    data = np.ones(len(rows), dtype=np.float32)

    adj = sp.coo_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float32).tocsr()
    adj = adj.maximum(adj.T)
    adj = adj + sp.eye(n, dtype=np.float32, format="csr")

    degree = np.asarray(adj.sum(axis=1)).reshape(-1)
    d_inv_sqrt = np.power(degree + 1e-8, -0.5).astype(np.float32)
    deg_mat = sp.diags(d_inv_sqrt, format="csr")
    return (deg_mat @ adj @ deg_mat).tocsr()
