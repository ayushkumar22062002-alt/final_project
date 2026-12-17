"""Phase 7 tests: evaluation plots and paper-vs-observed comparison reports."""

from __future__ import annotations

import json
from pathlib import Path

from nids.evaluation import (
    build_comparison_summary,
    plot_confusion_matrix,
    plot_latency_comparison,
    plot_model_comparison,
    plot_per_class_f1_heatmap,
)


def _sample_results_payload() -> dict:
    return {
        "dataset": "nsl_kdd",
        "classification_mode": "multiclass",
        "sample_mode": "full",
        "split_sizes": {"train": 100, "val": 20, "test": 30},
        "ig_top_k": 23,
        "pca_n_components": 13,
        "pca_explained_variance_pct": 95.08,
        "models": [
            {
                "model_name": "Standard KNN",
                "use_pca": True,
                "test_metrics": {
                    "accuracy": 0.74,
                    "macro_f1": 0.49,
                    "weighted_f1": 0.70,
                    "roc_auc_weighted": 0.81,
                    "fit_seconds": 0.05,
                    "predict_seconds": 0.50,
                    "model_size_bytes": 1024,
                    "labels": ["Normal", "DoS"],
                    "per_class": {
                        "Normal": {"precision": 0.8, "recall": 0.9, "f1": 0.85, "support": 20},
                        "DoS": {"precision": 0.6, "recall": 0.5, "f1": 0.55, "support": 10},
                    },
                    "confusion_matrix": [[18, 2], [5, 5]],
                },
            },
            {
                "model_name": "Improved KNN (IG-Weighted)",
                "use_pca": False,
                "test_metrics": {
                    "accuracy": 0.76,
                    "macro_f1": 0.51,
                    "weighted_f1": 0.73,
                    "roc_auc_weighted": 0.82,
                    "fit_seconds": 0.06,
                    "predict_seconds": 1.20,
                    "model_size_bytes": 2048,
                    "labels": ["Normal", "DoS"],
                    "per_class": {
                        "Normal": {"precision": 0.85, "recall": 0.9, "f1": 0.87, "support": 20},
                        "DoS": {"precision": 0.7, "recall": 0.6, "f1": 0.65, "support": 10},
                    },
                    "confusion_matrix": [[18, 2], [4, 6]],
                },
            },
        ],
    }


def test_evaluation_plots_and_summary(tmp_path: Path) -> None:
    payload = _sample_results_payload()
    exp_dir = tmp_path / "experiments"
    exp_dir.mkdir(parents=True)
    (exp_dir / "nsl_kdd_multiclass_results.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )

    plots_dir = tmp_path / "plots"
    cm_path = plot_confusion_matrix(
        payload["models"][0]["test_metrics"]["confusion_matrix"],
        payload["models"][0]["test_metrics"]["labels"],
        plots_dir / "cm.png",
    )
    cmp_path = plot_model_comparison(payload["models"], plots_dir / "cmp.png")
    hm_path = plot_per_class_f1_heatmap(payload["models"], plots_dir / "hm.png")
    lat_path = plot_latency_comparison(payload["models"], plots_dir / "lat.png")

    for p in (cm_path, cmp_path, hm_path, lat_path):
        assert p.exists() and p.stat().st_size > 0

    summary = build_comparison_summary(
        experiments_dir=exp_dir,
        output_path=exp_dir / "comparison_summary.json",
    )
    assert "paper_reported_reference" in summary
    assert "nsl_kdd_multiclass" in summary["observed_experiments"]
    assert (
        summary["observed_experiments"]["nsl_kdd_multiclass"]["best_by_macro_f1"]["model_name"]
        == "Improved KNN (IG-Weighted)"
    )
