"""Synthetic hyperspectral cube generator for zero-download demo & CI testing."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def generate_synthetic_hsi(
    height: int = 48,
    width: int = 48,
    bands: int = 32,
    num_classes: int = 5,
    noise_std: float = 0.35,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a spatially structured synthetic HSI cube and 1-indexed ground truth map."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((height, width), dtype=np.int32)

    # Create clean diagonal / block parcels leaving label 0 as background border
    for r in range(2, height - 2):
        for c in range(2, width - 2):
            band_id = ((r + c) * num_classes) // max(height + width - 4, 1)
            labels[r, c] = min(num_classes, band_id + 1)

    signatures = rng.normal(loc=0.0, scale=1.5, size=(num_classes + 1, bands)).astype(np.float32)
    signatures[0] = 0.0

    cube = signatures[labels] + rng.normal(0.0, noise_std, size=(height, width, bands)).astype(np.float32)
    cube[labels == 0] = 0.0
    return cube.astype(np.float32), labels
