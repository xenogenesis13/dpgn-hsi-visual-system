"""Consistent training/inference StandardScaler and PCA preprocessing helpers."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


def add_preprocess_to_checkpoint(
    checkpoint: Dict[str, Any],
    scaler: Any,
    pca: Optional[Any] = None,
    use_pca: bool = False,
) -> Dict[str, Any]:
    """Persist fitted scaler & PCA parameters into a model checkpoint."""
    if scaler is None:
        raise ValueError("scaler must not be None when saving preprocessing parameters.")

    checkpoint["scaler_mean"] = scaler.mean_.astype(np.float32).tolist()
    checkpoint["scaler_scale"] = scaler.scale_.astype(np.float32).tolist()
    checkpoint["use_pca"] = bool(use_pca)

    if use_pca:
        if pca is None:
            raise ValueError("pca must not be None when use_pca=True.")
        checkpoint["pca_mean"] = pca.mean_.astype(np.float32).tolist()
        checkpoint["pca_components"] = pca.components_.astype(np.float32).tolist()
    else:
        checkpoint["pca_mean"] = None
        checkpoint["pca_components"] = None

    return checkpoint


def apply_saved_preprocess(
    x_raw: np.ndarray,
    checkpoint: Dict[str, Any],
    bands: int,
) -> Tuple[np.ndarray, bool]:
    """Apply saved StandardScaler and optional PCA projection without refitting."""
    scaler_mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
    scaler_scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float32)

    if scaler_mean.shape[0] != bands:
        raise ValueError(
            f"Checkpoint scaler expects {scaler_mean.shape[0]} spectral bands, got {bands}."
        )

    x_std = (x_raw.astype(np.float32) - scaler_mean) / (scaler_scale + 1e-8)
    use_pca = bool(checkpoint.get("use_pca", False))

    if use_pca:
        pca_mean = np.asarray(checkpoint["pca_mean"], dtype=np.float32)
        pca_components = np.asarray(checkpoint["pca_components"], dtype=np.float32)
        x_processed = (x_std - pca_mean) @ pca_components.T
    else:
        x_processed = x_std

    return x_processed.astype(np.float32), use_pca
