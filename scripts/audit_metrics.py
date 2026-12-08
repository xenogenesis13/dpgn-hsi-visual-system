#!/usr/bin/env python3
"""Cross-check benchmark CSV metrics against raw confusion matrices (OA / AA / Kappa / N).

Recomputes every reported indicator directly from the ground-truth confusion
matrix CSVs and verifies exact mathematical reconciliation within tolerance.
Exit code: 0 if all checks pass, 1 if any discrepancy is detected.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpgn_hsi.metrics import metrics_from_confusion_matrix  # noqa: E402

CM_INDEX = {
    ("Indian Pines", "DPGN"): "indian_dpgn.csv",
    ("Indian Pines", "DPGN final visualization"): "indian_dpgn_final.csv",
    ("Salinas-A", "DPGN"): "salinas_a_dpgn.csv",
    ("Salinas-A", "DPGN final visualization"): "salinas_a_dpgn_final.csv",
    ("Indian Pines", "Linear SVM"): "indian_linear_svm.csv",
    ("Indian Pines", "Random Forest"): "indian_random_forest.csv",
    ("Indian Pines", "KNN Classifier"): "indian_knn.csv",
    ("Salinas-A", "Linear SVM"): "salinas_a_linear_svm.csv",
    ("Salinas-A", "Random Forest"): "salinas_a_random_forest.csv",
    ("Salinas-A", "KNN Classifier"): "salinas_a_knn.csv",
}


def audit_benchmarks(bench_dir: Path, tol: float = 1e-5) -> Dict[str, Any]:
    cm_dir = bench_dir / "confusion_matrices"
    records: List[Dict[str, Any]] = []
    failures: List[str] = []

    for csv_name in ("dpgn_final_metrics.csv", "baseline_comparison.csv"):
        csv_path = bench_dir / csv_name
        with csv_path.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                key = (row["Dataset"].strip(), row["Method"].strip())
                cm_file = CM_INDEX.get(key)
                if not cm_file:
                    failures.append(f"Missing confusion matrix mapping for {key}")
                    continue

                cm = np.loadtxt(cm_dir / cm_file, delimiter=",", dtype=np.int64)
                calc = metrics_from_confusion_matrix(cm)

                rep_n = int(row["Test Samples"])
                rep_oa = float(row["OA"])
                rep_aa = float(row["AA"])
                rep_kappa = float(row["Kappa"])

                diffs = {
                    "samples": calc.total_samples - rep_n,
                    "oa": abs(calc.oa - rep_oa),
                    "aa": abs(calc.aa - rep_aa),
                    "kappa": abs(calc.kappa - rep_kappa),
                }
                ok = (
                    diffs["samples"] == 0
                    and diffs["oa"] <= tol
                    and diffs["aa"] <= tol
                    and diffs["kappa"] <= tol
                )

                # Also verify per-class accuracy columns when present in baseline CSV
                max_class_diff = 0.0
                for idx, c_acc in enumerate(calc.class_accuracy, 1):
                    col = f"Class_{idx}_Acc"
                    if col in row and row[col].strip() != "":
                        d = abs(c_acc - float(row[col]))
                        max_class_diff = max(max_class_diff, d)
                        if d > tol:
                            ok = False

                if not ok:
                    failures.append(f"{key} mismatch: diffs={diffs}, max_class_diff={max_class_diff:.2e}")

                records.append({
                    "source": csv_name,
                    "dataset": key[0],
                    "method": key[1],
                    "cm_file": cm_file,
                    "test_samples": calc.total_samples,
                    "oa_reported": rep_oa,
                    "oa_recomputed": round(calc.oa, 6),
                    "aa_reported": rep_aa,
                    "aa_recomputed": round(calc.aa, 6),
                    "kappa_reported": rep_kappa,
                    "kappa_recomputed": round(calc.kappa, 6),
                    "max_delta": round(max(diffs["oa"], diffs["aa"], diffs["kappa"], max_class_diff), 8),
                    "pass": ok,
                })

    return {
        "checked": len(records),
        "passed": sum(1 for r in records if r["pass"]),
        "failed": len(failures),
        "failures": failures,
        "records": records,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit benchmark CSVs against confusion matrices.")
    parser.add_argument("--bench-dir", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--json", dest="emit_json", action="store_true")
    args = parser.parse_args(argv)

    result = audit_benchmarks(args.bench_dir, tol=args.tol)
    if args.emit_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"=== Benchmark Consistency Audit ({result['passed']}/{result['checked']} PASS) ===")
        for r in result["records"]:
            tag = "PASS" if r["pass"] else "FAIL"
            print(
                f"  [{tag}] {r['dataset']:<13} | {r['method']:<24} | "
                f"N={r['test_samples']:<4} | OA={r['oa_recomputed']:.6f} | "
                f"AA={r['aa_recomputed']:.6f} | Kappa={r['kappa_recomputed']:.6f} | "
                f"max_delta={r['max_delta']:.1e}"
            )
        if result["failures"]:
            print("Failures:")
            for msg in result["failures"]:
                print("  -", msg)

    return 0 if result["failed"] == 0 and result["checked"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
