"""Inference pipeline, visualization rendering, and privacy-safe CSV export."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import scipy.io as sio
from PIL import Image
import torch

from .demo_data import generate_synthetic_hsi
from .graph import build_graph_features, build_sparse_knn_adj_normalized
from .metrics import EvaluationSummary, evaluate_predictions
from .model import DPGN
from .preprocess import apply_saved_preprocess


def load_mat_array(path: Path, expected_dim: int, fixed_key: Optional[str] = None) -> Tuple[np.ndarray, str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path.name}")

    mat_data = sio.loadmat(path)
    if fixed_key and fixed_key in mat_data:
        arr = mat_data[fixed_key]
        if isinstance(arr, np.ndarray) and arr.ndim == expected_dim:
            return arr, fixed_key

    for key, arr in mat_data.items():
        if key.startswith("__"):
            continue
        if isinstance(arr, np.ndarray) and arr.ndim == expected_dim:
            return arr, key

    raise ValueError(f"No {expected_dim}D ndarray found inside {path.name}.")


def load_checkpoint(model_path: Path) -> Dict[str, Any]:
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path.name}")

    try:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(model_path, map_location="cpu")

    required = ["model_state_dict", "input_dim", "hidden_dim", "num_classes", "original_labels", "scaler_mean", "scaler_scale"]
    missing = [k for k in required if not isinstance(ckpt, dict) or k not in ckpt]
    if missing:
        raise ValueError(f"Invalid checkpoint structure; missing keys: {missing}")
    return ckpt


def clean_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        name = k.replace("module.", "")
        if name.startswith("bn1."):
            continue
        cleaned[name] = v
    return cleaned


def sparse_transductive_predict(
    checkpoint: Dict[str, Any],
    x_processed: np.ndarray,
    valid_rows: np.ndarray,
    valid_cols: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Sparse full-graph KNN propagation inference."""
    graph_feats = build_graph_features(
        x_processed,
        valid_rows,
        valid_cols,
        height,
        width,
        spatial_weight=float(checkpoint.get("spatial_weight", 3.0)),
    )
    a_hat = build_sparse_knn_adj_normalized(graph_feats, k=int(checkpoint.get("k_neighbors", 10)))

    state = clean_state_dict(checkpoint["model_state_dict"])
    w1 = state["gc1.linear.weight"].detach().cpu().numpy().astype(np.float32)
    b1 = state["gc1.linear.bias"].detach().cpu().numpy().astype(np.float32)
    w2 = state["gc2.linear.weight"].detach().cpu().numpy().astype(np.float32)
    b2 = state["gc2.linear.bias"].detach().cpu().numpy().astype(np.float32)

    hidden = np.maximum(a_hat.dot(x_processed).astype(np.float32) @ w1.T + b1, 0.0)
    logits = a_hat.dot(hidden).astype(np.float32) @ w2.T + b2
    return np.argmax(logits, axis=1).astype(np.int64)


def fast_batch_predict(checkpoint: Dict[str, Any], x_processed: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Mini-batch inference fallback for large scenes without full-graph checkpoints."""
    model = DPGN(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        num_classes=int(checkpoint["num_classes"]),
    )
    model.load_state_dict(clean_state_dict(checkpoint["model_state_dict"]), strict=False)
    model.eval()

    x_tensor = torch.tensor(x_processed, dtype=torch.float32)
    preds_all: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_tensor.shape[0], batch_size):
            xb = x_tensor[start : start + batch_size]
            ab = torch.eye(xb.shape[0], dtype=torch.float32)
            logits = model(xb, ab, adj_is_normalized=True)
            preds_all.append(torch.argmax(logits, dim=1).cpu().numpy())
    return np.concatenate(preds_all).astype(np.int64)


def get_cmap(num_classes: int) -> ListedColormap:
    base = plt.get_cmap("tab20", max(num_classes + 1, 20))
    colors = [(0, 0, 0, 1)] + [base(i) for i in range(1, num_classes + 1)]
    return ListedColormap(colors)


def save_classification_map(map_data: np.ndarray, path: Path, title: str, num_classes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.imshow(map_data, cmap=get_cmap(num_classes), vmin=0, vmax=num_classes, interpolation="nearest")
    plt.title(title)
    plt.axis("off")
    plt.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close()


def save_metrics_csv(path: Path, info: Dict[str, Any], summary: EvaluationSummary, original_labels: List[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["指标", "数值"])
        for k, v in info.items():
            writer.writerow([k, v])
        writer.writerow([])
        writer.writerow(["类别显示编号", "原始标签编号", "类别精度"])
        for idx, acc in enumerate(summary.class_accuracy):
            raw_lbl = original_labels[idx] if idx < len(original_labels) else idx + 1
            writer.writerow([idx + 1, raw_lbl, f"{acc:.6f}"])


def run_synthetic_demo(out_dir: Path, seed: int = 42) -> Dict[str, Any]:
    """Train & run a lightweight end-to-end DPGN graph inference on synthetic HSI data."""
    t0 = time.perf_counter()
    cube, labels = generate_synthetic_hsi(height=48, width=48, bands=32, num_classes=5, seed=seed)
    h, w, bands = cube.shape
    mask = labels.reshape(-1) > 0
    x_valid = cube.reshape(-1, bands)[mask]
    y_valid = labels.reshape(-1)[mask] - 1
    num_classes = 5

    valid_pos = np.where(mask)[0]
    rows, cols = valid_pos // w, valid_pos % w
    g_feats = build_graph_features(x_valid, rows, cols, h, w, spatial_weight=2.0)
    a_hat_sp = build_sparse_knn_adj_normalized(g_feats, k=8)

    # Convert sparse CSR to torch sparse COO for fast 25-epoch demo training
    coo = a_hat_sp.tocoo()
    indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    values = torch.tensor(coo.data, dtype=torch.float32)
    a_torch = torch.sparse_coo_tensor(indices, values, size=coo.shape).coalesce()

    torch.manual_seed(seed)
    x_t = torch.tensor(x_valid, dtype=torch.float32)
    y_t = torch.tensor(y_valid, dtype=torch.long)

    rng = np.random.default_rng(seed)
    train_mask = torch.zeros(len(y_valid), dtype=torch.bool)
    for c in range(num_classes):
        idx_c = np.where(y_valid == c)[0]
        chosen = rng.choice(idx_c, size=max(1, int(len(idx_c) * 0.15)), replace=False)
        train_mask[chosen] = True

    model = DPGN(input_dim=bands, hidden_dim=32, num_classes=num_classes)
    opt = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()

    model.train()
    for _ in range(35):
        opt.zero_grad()
        logits = model(x_t, a_torch, adj_is_normalized=True)
        loss = loss_fn(logits[train_mask], y_t[train_mask])
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(x_t, a_torch, adj_is_normalized=True), dim=1).numpy()

    summary = evaluate_predictions(y_valid, preds, num_classes)
    pred_map = np.zeros(h * w, dtype=np.int32)
    pred_map[mask] = preds + 1
    pred_map = pred_map.reshape(h, w)

    out_dir.mkdir(parents=True, exist_ok=True)
    gt_png = out_dir / "synthetic_ground_truth.png"
    pred_png = out_dir / "synthetic_dpgn_prediction.png"
    metrics_csv = out_dir / "synthetic_metrics.csv"
    cm_csv = out_dir / "synthetic_confusion_matrix.csv"

    save_classification_map(labels, gt_png, "Synthetic HSI Ground Truth", num_classes)
    save_classification_map(pred_map, pred_png, "DPGN Prediction Map (Synthetic Demo)", num_classes)
    np.savetxt(cm_csv, summary.confusion_matrix, delimiter=",", fmt="%d")

    elapsed = time.perf_counter() - t0
    info = {
        "数据集/模型": "Synthetic HSI Demo (5-Class)",
        "模型文件": "in-memory demo DPGN",
        "影像尺寸": str(cube.shape),
        "有效像素数": summary.total_samples,
        "推理模式": "全图 KNN 稀疏图传播推理（离线合成演示）",
        "OA": f"{summary.oa:.6f}",
        "AA": f"{summary.aa:.6f}",
        "Kappa": f"{summary.kappa:.6f}",
        "耗时/秒": f"{elapsed:.2f}",
    }
    save_metrics_csv(metrics_csv, info, summary, list(range(1, num_classes + 1)))

    return {
        "gt_image": Image.open(gt_png),
        "pred_image": Image.open(pred_png),
        "summary": summary,
        "info": info,
        "pred_path": str(pred_png),
        "metrics_path": str(metrics_csv),
        "cm_path": str(cm_csv),
    }


def run_checkpoint_inference(
    dataset_label: str,
    model_path: Path,
    data_path: Path,
    gt_path: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """Run checkpoint-backed inference using relative/file names only (zero local path leaks)."""
    t0 = time.perf_counter()
    ckpt = load_checkpoint(model_path)
    image, used_data_key = load_mat_array(data_path, expected_dim=3, fixed_key=ckpt.get("data_key"))
    labels, used_gt_key = load_mat_array(gt_path, expected_dim=2, fixed_key=ckpt.get("gt_key"))

    image = image.astype(np.float32)
    labels = labels.astype(np.int32)
    h, w, bands = image.shape
    if labels.shape != (h, w):
        raise ValueError(f"Image/label shape mismatch: image={image.shape}, labels={labels.shape}")

    mask = labels.reshape(-1) > 0
    if int(mask.sum()) == 0:
        raise ValueError("No valid foreground labels (>0) found.")

    x_valid_raw = image.reshape(-1, bands)[mask]
    y_valid_raw = labels.reshape(-1)[mask]
    original_labels = [int(x) for x in ckpt["original_labels"]]
    label_to_idx = {lbl: idx for idx, lbl in enumerate(original_labels)}
    y_valid = np.array([label_to_idx[int(v)] for v in y_valid_raw], dtype=np.int64)

    x_processed, use_pca = apply_saved_preprocess(x_valid_raw, ckpt, bands)
    if x_processed.shape[1] != int(ckpt["input_dim"]):
        raise ValueError(f"Feature dim {x_processed.shape[1]} != checkpoint input_dim {ckpt['input_dim']}.")

    valid_pos = np.where(mask)[0]
    valid_rows, valid_cols = valid_pos // w, valid_pos % w

    if "k_neighbors" in ckpt and "spatial_weight" in ckpt:
        infer_mode = "全图 KNN 稀疏图传播推理"
        preds = sparse_transductive_predict(ckpt, x_processed, valid_rows, valid_cols, h, w)
    else:
        infer_mode = "快速分块推理"
        preds = fast_batch_predict(ckpt, x_processed)

    num_classes = int(ckpt["num_classes"])
    summary = evaluate_predictions(y_valid, preds, num_classes)

    gt_display = np.zeros_like(labels, dtype=np.int32)
    for raw_lbl, idx in label_to_idx.items():
        gt_display[labels == raw_lbl] = idx + 1
    pred_map = np.zeros(h * w, dtype=np.int32)
    pred_map[mask] = preds + 1
    pred_map = pred_map.reshape(h, w)

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_png = out_dir / f"ground_truth_{ts}.png"
    pred_png = out_dir / f"dpgn_prediction_{ts}.png"
    metrics_csv = out_dir / f"metrics_{ts}.csv"
    cm_csv = out_dir / f"confusion_matrix_{ts}.csv"

    save_classification_map(gt_display, gt_png, "Ground Truth", num_classes)
    save_classification_map(pred_map, pred_png, "DPGN Prediction Map", num_classes)
    np.savetxt(cm_csv, summary.confusion_matrix, delimiter=",", fmt="%d")

    elapsed = time.perf_counter() - t0
    info = {
        "数据集/模型": dataset_label,
        "模型文件": model_path.name,
        "高光谱文件": data_path.name,
        "标签文件": gt_path.name,
        "高光谱 key": used_data_key,
        "标签 key": used_gt_key,
        "影像尺寸": str(image.shape),
        "有效像素数": summary.total_samples,
        "原始波段数": bands,
        "模型输入维度": int(ckpt["input_dim"]),
        "隐藏层维度": int(ckpt["hidden_dim"]),
        "类别数": num_classes,
        "是否使用 PCA": "是" if use_pca else "否",
        "推理模式": infer_mode,
        "OA": f"{summary.oa:.6f}",
        "AA": f"{summary.aa:.6f}",
        "Kappa": f"{summary.kappa:.6f}",
        "推理时间/秒": f"{elapsed:.2f}",
    }
    save_metrics_csv(metrics_csv, info, summary, original_labels)

    return {
        "gt_image": Image.open(gt_png),
        "pred_image": Image.open(pred_png),
        "summary": summary,
        "info": info,
        "pred_path": str(pred_png),
        "metrics_path": str(metrics_csv),
        "cm_path": str(cm_csv),
    }
