# DPGN-HSI Visual System · 高光谱图像图网络分类与指标核验可视化平台

[![Unit Tests & Benchmark Audit](https://github.com/xenogenesis13/dpgn-hsi-visual-system/actions/workflows/ci.yml/badge.svg)](https://github.com/xenogenesis13/dpgn-hsi-visual-system/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

基于 **PyTorch + SciPy Sparse + Gradio** 构建的高光谱图像（Hyperspectral Image, HSI）双传播图网络（DPGN）分类推理、实验可视化与**指标-混淆矩阵自动交叉勾稽**系统。

---

## 核心工程特性

- **模块化图神经网络架构 (`dpgn_hsi/model.py`, `dpgn_hsi/graph.py`)**：实现光谱-空间融合 KNN 稀疏对称归一化构图 $D^{-1/2}(A+I)D^{-1/2}$、两层分布传播图卷积（`SimpleGraphConv` / `DPGN`）与线性时间 MMD 跨域分布对齐损失。
- **训练/推理零泄露预处理 (`dpgn_hsi/preprocess.py`)**：推理阶段严格复用 Checkpoint 固化的 `StandardScaler` 与 PCA 投影参数，杜绝测试集重新拟合造成的数据泄露。
- **可复核的指标与混淆矩阵自动勾稽门禁 (`scripts/audit_metrics.py`)**：零外部框架依赖，直接从全部 10 份原始混淆矩阵 CSV 反算 OA、AA、Kappa、总样本数与每类精度，与实验汇总表逐行比对（容差 `1e-5`），确保前端展示、统计口径与原始实验数据 100% 一致可溯源。
- **零数据下载一键演示模式 (`dpgn_hsi/demo_data.py`)**：内置合成高光谱数据生成与轻量全图传播演示模式，克隆仓库后无需下载原始 `.mat` 数据集即可一键启动 Gradio 交互面板。

---

## 实测基准对比（已全部通过 `scripts/audit_metrics.py` 10/10 数学勾稽）

| Dataset | Method | Test Samples | OA | AA | Kappa |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Indian Pines (16 类) | Linear SVM | 4,100 | 68.54% | 71.40% | 0.6428 |
| Indian Pines (16 类) | KNN Classifier | 4,100 | 74.93% | 62.32% | 0.7110 |
| Indian Pines (16 类) | Random Forest | 4,100 | 78.34% | 69.92% | 0.7487 |
| **Indian Pines (16 类)** | **DPGN (Final Visualization)** | **4,100** | **85.05%** | **87.21%** | **0.8311** |
| Salinas-A (6 类) | KNN Classifier | 3,744 | 98.85% | 98.76% | 0.9856 |
| Salinas-A (6 类) | Random Forest | 3,744 | 99.25% | 99.05% | 0.9906 |
| Salinas-A (6 类) | Linear SVM | 3,744 | 99.63% | 99.56% | 0.9953 |
| **Salinas-A (6 类)** | **DPGN (Final Visualization)** | **3,744** | **99.87%** | **99.85%** | **0.9983** |

### 分类效果横向可视化对比

**Indian Pines（16 类农田场景）**
![Indian Pines Comparison](docs/indian_compare.png)

**Salinas-A（6 类农田小区域）**
![Salinas-A Comparison](docs/salinas_a_compare.png)

---

## 目录结构

```text
dpgn-hsi-visual-system/
├── app.py                        # Gradio 可视化 Web 应用（支持内置合成 Demo 与本地 .mat 推理）
├── dpgn_hsi/
│   ├── model.py                  # SimpleGraphConv、DPGN 与 MMD 域对齐损失
│   ├── graph.py                  # 光谱-空间融合 KNN 稀疏对称归一化图构建
│   ├── preprocess.py             # 训练/推理一致性 StandardScaler & PCA 预处理
│   ├── metrics.py                # 零依赖 NumPy OA / AA / Kappa 与混淆矩阵计算器
│   ├── demo_data.py              # 离线合成高光谱立方体生成器
│   └── pipeline.py               # 推理管线、伪彩色分类图渲染与脱敏 CSV 导出
├── scripts/
│   └── audit_metrics.py          # 基准指标 CSV vs 原始混淆矩阵自动勾稽门禁 CLI
├── benchmarks/
│   ├── dpgn_final_metrics.csv
│   ├── baseline_comparison.csv
│   └── confusion_matrices/       # 10 份原始实验混淆矩阵 CSV
├── tests/
│   └── test_dpgn_system.py       # 单元测试与全量数据勾稽回归套件
└── .github/workflows/ci.yml      # GitHub Actions Python 3.10–3.12 自动化 CI
```

---

## 快速上手

```bash
# 1. 运行单元测试与 10/10 混淆矩阵数据勾稽门禁（仅需 NumPy）
python -m unittest discover -s tests -v
python scripts/audit_metrics.py

# 2. 启动 Gradio 交互可视化平台（内置 Synthetic Demo，开箱即用）
pip install -r requirements.txt
python app.py
```

如需运行标准公开高光谱数据集（Indian Pines / Salinas-A / Pavia University），将 `.mat` 文件置于 `data/`、对应训练权重 `.pth` 置于 `saved_models/` 后在下拉框切换即可。

## License

MIT License
