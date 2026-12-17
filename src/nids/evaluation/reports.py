"""Structured experimental comparison reporting (separating paper claims from observed runs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nids.config import resolve_project_path

# Directly quoted from Wang et al., IEEE ISCTT 2025 (Abstract & Section II/III)
PAPER_REPORTED_REFERENCE: dict[str, Any] = {
    "citation": "Wang et al., 'Research on Network Security Threat Classification and Detection Based on KNN Algorithm', IEEE ISCTT 2025",
    "reported_headline_multiclass": {
        "accuracy": 0.937,
        "f1_score": 0.924,
        "auc": 0.962,
    },
    "reported_feature_selection": {
        "nsl_kdd_raw_features": 41,
        "nsl_kdd_ig_selected": 23,
    },
    "reported_pca": {
        "nsl_kdd_components": 12,
        "nsl_kdd_cumulative_variance_pct": 95.57,
    },
    "reported_euclidean_avg_accuracy": 0.919,
    "note": (
        "Original paper figures are reported as published by the authors. "
        "They are kept strictly separate from our observed empirical metrics below."
    ),
}


def build_comparison_summary(
    experiments_dir: str | Path = "artifacts/experiments",
    output_path: str | Path = "artifacts/experiments/comparison_summary.json",
) -> dict[str, Any]:
    """Compile a unified comparison JSON from actual saved experiment JSON files."""
    exp_dir = resolve_project_path(experiments_dir)
    experiment_files = sorted(
        p for p in exp_dir.glob("*_results.json") if p.is_file()
    )
    if not experiment_files:
        raise FileNotFoundError(f"No *_results.json files found in {exp_dir}")

    observed: dict[str, Any] = {}
    for file_path in experiment_files:
        data = json.loads(file_path.read_text(encoding="utf-8"))
        key = f"{data['dataset']}_{data['classification_mode']}"
        models_sorted_f1 = sorted(
            data["models"],
            key=lambda m: (m["test_metrics"]["macro_f1"], m["test_metrics"]["accuracy"]),
            reverse=True,
        )
        best_macro = models_sorted_f1[0]
        best_acc = max(data["models"], key=lambda m: m["test_metrics"]["accuracy"])

        observed[key] = {
            "dataset": data["dataset"],
            "classification_mode": data["classification_mode"],
            "sample_mode": data["sample_mode"],
            "split_sizes": data["split_sizes"],
            "ig_top_k": data["ig_top_k"],
            "pca_n_components": data["pca_n_components"],
            "pca_explained_variance_pct": data["pca_explained_variance_pct"],
            "best_by_macro_f1": {
                "model_name": best_macro["model_name"],
                "accuracy": best_macro["test_metrics"]["accuracy"],
                "macro_f1": best_macro["test_metrics"]["macro_f1"],
                "weighted_f1": best_macro["test_metrics"]["weighted_f1"],
                "roc_auc_weighted": best_macro["test_metrics"]["roc_auc_weighted"],
            },
            "best_by_accuracy": {
                "model_name": best_acc["model_name"],
                "accuracy": best_acc["test_metrics"]["accuracy"],
                "macro_f1": best_acc["test_metrics"]["macro_f1"],
            },
            "leaderboard": [
                {
                    "model_name": m["model_name"],
                    "use_pca": m["use_pca"],
                    "accuracy": m["test_metrics"]["accuracy"],
                    "macro_f1": m["test_metrics"]["macro_f1"],
                    "weighted_f1": m["test_metrics"]["weighted_f1"],
                    "roc_auc_weighted": m["test_metrics"]["roc_auc_weighted"],
                    "fit_seconds": m["test_metrics"]["fit_seconds"],
                    "predict_seconds": m["test_metrics"]["predict_seconds"],
                    "model_size_bytes": m["test_metrics"]["model_size_bytes"],
                }
                for m in models_sorted_f1
            ],
        }

    summary = {
        "paper_reported_reference": PAPER_REPORTED_REFERENCE,
        "observed_experiments": observed,
    }
    out = resolve_project_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
