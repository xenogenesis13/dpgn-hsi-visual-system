#!/usr/bin/env python3
"""Gradio Web Dashboard for DPGN Hyperspectral Image Classification.

Supports both:
1. Built-in Synthetic HSI Demo Mode (zero external dataset downloads required)
2. Local standard HSI `.mat` datasets + trained `.pth` checkpoints (Indian Pines / Salinas-A / PaviaU)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import gradio as gr

from dpgn_hsi.pipeline import run_checkpoint_inference, run_synthetic_demo

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"

DATASETS = {
    "Synthetic HSI Demo（内置5类合成高光谱 · 无需下载数据）": {"mode": "synthetic"},
    "Indian Pines（16类农田作物场景 · 需本地 data/ 与 saved_models/）": {
        "mode": "checkpoint",
        "key": "indian",
        "model_path": ROOT / "saved_models" / "dpgn_indian_transductive.pth",
        "data_path": ROOT / "data" / "Indian_pines_corrected.mat",
        "gt_path": ROOT / "data" / "Indian_pines_gt.mat",
    },
    "Salinas-A（6类农田作物小区域 · 需本地 data/ 与 saved_models/）": {
        "mode": "checkpoint",
        "key": "salinas_a",
        "model_path": ROOT / "saved_models" / "dpgn_salinas_a_transductive.pth",
        "data_path": ROOT / "data" / "SalinasA_corrected.mat",
        "gt_path": ROOT / "data" / "SalinasA_gt.mat",
    },
    "Pavia University（9类城市场景 · 需本地 data/ 与 saved_models/）": {
        "mode": "checkpoint",
        "key": "pavia_u",
        "model_path": ROOT / "saved_models" / "dpgn_pavia_u.pth",
        "data_path": ROOT / "data" / "PaviaU.mat",
        "gt_path": ROOT / "data" / "PaviaU_gt.mat",
    },
}


def _resolve_upload(file_obj: Optional[object]) -> Optional[Path]:
    if file_obj is None:
        return None
    if isinstance(file_obj, str):
        return Path(file_obj)
    if hasattr(file_obj, "name"):
        return Path(file_obj.name)
    return None


def run_dashboard(dataset_name: str, hsi_file: Optional[object], gt_file: Optional[object]):
    cfg = DATASETS[dataset_name]
    if cfg["mode"] == "synthetic":
        res = run_synthetic_demo(OUTPUT_DIR / "synthetic_demo")
    else:
        data_path = _resolve_upload(hsi_file) or cfg["data_path"]
        gt_path = _resolve_upload(gt_file) or cfg["gt_path"]
        res = run_checkpoint_inference(
            dataset_label=dataset_name,
            model_path=cfg["model_path"],
            data_path=data_path,
            gt_path=gt_path,
            out_dir=OUTPUT_DIR / cfg["key"],
        )

    info = res["info"]
    lines = ["分类推理与指标核算完成：", ""]
    for k, v in info.items():
        lines.append(f"- {k}：{v}")
    summary_text = "\n".join(lines)

    return (
        res["gt_image"],
        res["pred_image"],
        summary_text,
        res["pred_path"],
        res["metrics_path"],
        res["cm_path"],
    )


def build_app() -> gr.Blocks:
    with gr.Blocks(title="DPGN 高光谱图像分类与指标可视化系统") as demo:
        gr.Markdown("# 基于分布传播图网络（DPGN）的高光谱图像分类与可视化系统")
        gr.Markdown(
            "支持**内置合成高光谱一键体验（零数据下载）**与标准高光谱数据集（Indian Pines / Salinas-A / Pavia University）"
            "稀疏图传播推理，自动输出 Ground Truth、预测分类图、OA / AA / Kappa 指标表与混淆矩阵 CSV。"
        )

        dataset_select = gr.Dropdown(
            choices=list(DATASETS.keys()),
            value=list(DATASETS.keys())[0],
            label="选择数据集 / 模式",
        )
        with gr.Row():
            hsi_file = gr.File(label="上传高光谱数据（可选，.mat）", file_types=[".mat"])
            gt_file = gr.File(label="上传标签文件 Ground Truth（可选，.mat）", file_types=[".mat"])

        run_btn = gr.Button("开始推理与指标核算", variant="primary")

        with gr.Row():
            gt_out = gr.Image(label="Ground Truth 真实标签图", type="pil")
            pred_out = gr.Image(label="DPGN Prediction Map 分类结果图", type="pil")

        metrics_out = gr.Textbox(label="运行参数与 OA / AA / Kappa 核算摘要", lines=16)

        with gr.Row():
            pred_dl = gr.File(label="下载预测分类图 (.png)")
            metrics_dl = gr.File(label="下载评价指标 (.csv)")
            cm_dl = gr.File(label="下载混淆矩阵 (.csv)")

        run_btn.click(
            fn=run_dashboard,
            inputs=[dataset_select, hsi_file, gt_file],
            outputs=[gt_out, pred_out, metrics_out, pred_dl, metrics_dl, cm_dl],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch DPGN HSI Classification Dashboard")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    build_app().launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
