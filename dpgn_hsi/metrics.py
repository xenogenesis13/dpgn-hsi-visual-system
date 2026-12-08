"""Zero-dependency NumPy classification metrics & confusion matrix auditing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass(frozen=True)
class EvaluationSummary:
    oa: float
    aa: float
    kappa: float
    total_samples: int
    class_accuracy: List[float]
    confusion_matrix: np.ndarray


def metrics_from_confusion_matrix(cm: np.ndarray) -> EvaluationSummary:
    """Compute OA, AA, Cohen's Kappa, and per-class accuracy directly from a confusion matrix."""
    mat = np.asarray(cm, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Confusion matrix must be square 2D array, got shape={mat.shape}")

    total = float(mat.sum())
    if total <= 0:
        raise ValueError("Confusion matrix sum must be positive.")

    diag = np.diag(mat)
    oa = float(diag.sum() / total)

    row_sums = mat.sum(axis=1)
    col_sums = mat.sum(axis=0)

    class_acc = [
        0.0 if row_sums[i] == 0 else float(diag[i] / row_sums[i])
        for i in range(mat.shape[0])
    ]
    aa = float(np.mean(class_acc))

    pe = float(np.dot(row_sums, col_sums) / (total * total))
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else float((oa - pe) / (1.0 - pe))

    return EvaluationSummary(
        oa=oa,
        aa=aa,
        kappa=kappa,
        total_samples=int(round(total)),
        class_accuracy=class_acc,
        confusion_matrix=mat.astype(np.int64),
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> EvaluationSummary:
    """Build a ``[num_classes, num_classes]`` confusion matrix and compute OA / AA / Kappa."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}")

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)
    return metrics_from_confusion_matrix(cm)
