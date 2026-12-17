"""CLI pipeline for Phase 7: generate evaluation charts, confusion matrices, and comparison summary."""

from __future__ import annotations

import json

from nids.config import resolve_project_path
from nids.evaluation import (
    build_comparison_summary,
    plot_confusion_matrix,
    plot_latency_comparison,
    plot_model_comparison,
    plot_per_class_f1_heatmap,
)


def main() -> None:
    exp_dir = resolve_project_path("artifacts/experiments")
    plots_dir = resolve_project_path("artifacts/plots")

    for res_file in sorted(exp_dir.glob("*_results.json")):
        data = json.loads(res_file.read_text(encoding="utf-8"))
        ds = data["dataset"]
        mode = data["classification_mode"]
        sample = data["sample_mode"]
        tag = f"{ds}_{mode}"
        subtitle = f"{ds.upper()} ({mode}, {sample})"

        models = data["models"]
        plot_model_comparison(
            models,
            plots_dir / f"{tag}_model_comparison.png",
            title=f"Model Comparison — {subtitle}",
        )
        plot_per_class_f1_heatmap(
            models,
            plots_dir / f"{tag}_per_class_f1.png",
            title=f"Per-Class F1 (%) — {subtitle}",
        )
        plot_latency_comparison(
            models,
            plots_dir / f"{tag}_latency.png",
            title=f"Train vs. Predict Latency — {subtitle}",
        )

        # Plot confusion matrices for Improved KNN (IG-Weighted), Improved KNN (PCA), and Random Forest
        target_models = {
            "Improved KNN (IG-Weighted)": "improved_knn_ig",
            "Improved KNN (PCA)": "improved_knn_pca",
            "Random Forest": "random_forest",
        }
        for m in models:
            if m["model_name"] in target_models:
                slug = target_models[m["model_name"]]
                plot_confusion_matrix(
                    m["test_metrics"]["confusion_matrix"],
                    m["test_metrics"]["labels"],
                    plots_dir / f"{tag}_cm_{slug}.png",
                    title=f"Confusion Matrix: {m['model_name']} — {subtitle}",
                    normalize=True,
                )

    summary = build_comparison_summary()
    print(f"Generated plots in {plots_dir} and summary across {len(summary['observed_experiments'])} experiment suites.")


if __name__ == "__main__":
    main()
