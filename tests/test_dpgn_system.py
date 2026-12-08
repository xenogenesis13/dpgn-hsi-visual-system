import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpgn_hsi.demo_data import generate_synthetic_hsi
from dpgn_hsi.metrics import evaluate_predictions, metrics_from_confusion_matrix
from dpgn_hsi.preprocess import apply_saved_preprocess


class TestDPGNMetricsAndAudit(unittest.TestCase):
    def test_perfect_confusion_matrix(self):
        cm = np.diag([10, 20, 30])
        res = metrics_from_confusion_matrix(cm)
        self.assertAlmostEqual(res.oa, 1.0)
        self.assertAlmostEqual(res.aa, 1.0)
        self.assertAlmostEqual(res.kappa, 1.0)
        self.assertEqual(res.total_samples, 60)

    def test_evaluate_predictions_matches_manual_math(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 0])
        res = evaluate_predictions(y_true, y_pred, num_classes=3)
        self.assertAlmostEqual(res.oa, 4 / 6, places=6)
        self.assertAlmostEqual(res.aa, (0.5 + 1.0 + 0.5) / 3, places=6)
        self.assertEqual(res.total_samples, 6)

    def test_saved_preprocess_reuses_training_stats(self):
        x = np.array([[2.0, 4.0], [4.0, 8.0]], dtype=np.float32)
        ckpt = {
            "scaler_mean": [2.0, 4.0],
            "scaler_scale": [2.0, 4.0],
            "use_pca": False,
        }
        out, use_pca = apply_saved_preprocess(x, ckpt, bands=2)
        self.assertFalse(use_pca)
        np.testing.assert_allclose(out, np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32), atol=1e-5)

    def test_synthetic_hsi_generator(self):
        cube, labels = generate_synthetic_hsi(height=24, width=24, bands=16, num_classes=4, seed=7)
        self.assertEqual(cube.shape, (24, 24, 16))
        self.assertEqual(labels.shape, (24, 24))
        self.assertEqual(set(np.unique(labels).tolist()), {0, 1, 2, 3, 4})

    def test_all_10_benchmark_confusion_matrices_reconcile(self):
        script = ROOT / "scripts" / "audit_metrics.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["checked"], 10)
        self.assertEqual(payload["passed"], 10)
        self.assertEqual(payload["failed"], 0)

    def test_optional_sparse_graph_properties(self):
        try:
            from dpgn_hsi.graph import build_graph_features, build_sparse_knn_adj_normalized
        except ImportError:
            self.skipTest("scipy / scikit-learn not installed in this environment")

        cube, labels = generate_synthetic_hsi(height=16, width=16, bands=12, num_classes=3, seed=1)
        mask = labels.reshape(-1) > 0
        pos = np.where(mask)[0]
        feats = build_graph_features(cube.reshape(-1, 12)[mask], pos // 16, pos % 16, 16, 16)
        a_hat = build_sparse_knn_adj_normalized(feats, k=6)
        diff = abs(a_hat - a_hat.T).max()
        self.assertLess(diff, 1e-6)
        self.assertTrue(np.all(a_hat.diagonal() > 0))

    def test_optional_torch_dpgn_forward_and_mmd(self):
        try:
            import torch
            from dpgn_hsi.model import DPGN, compute_mmd_loss
        except ImportError:
            self.skipTest("torch not installed in this environment")

        torch.manual_seed(0)
        model = DPGN(input_dim=16, hidden_dim=32, num_classes=5)
        x = torch.randn(20, 16)
        adj = torch.eye(20)
        logits, hidden = model(x, adj, return_features=True)
        self.assertEqual(tuple(logits.shape), (20, 5))
        self.assertEqual(tuple(hidden.shape), (20, 32))
        mmd = compute_mmd_loss(hidden[:10], hidden[10:])
        self.assertGreaterEqual(float(mmd.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
