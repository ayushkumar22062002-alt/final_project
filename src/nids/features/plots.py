"""Visualization helpers for Information Gain rankings and PCA explained variance."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nids.features.information_gain import InformationGainSelector
from nids.features.pca_reducer import PCAReducer


def plot_information_gain(
    selector: InformationGainSelector,
    output_path: str | Path,
    title: str = "Information Gain Feature Importance",
    max_features: int = 25,
) -> Path:
    """Save horizontal bar chart of top Information Gain features."""
    if not selector.is_fitted_:
        raise RuntimeError("InformationGainSelector must be fitted before plotting.")

    items = selector.rankings_[:max_features][::-1]
    features = [item.feature for item in items]
    scores = [item.information_gain for item in items]

    fig, ax = plt.subplots(figsize=(10, max(5, 0.32 * len(items) + 1.5)))
    colors = [
        "#2563eb" if f in selector.selected_features_ else "#94a3b8" for f in features
    ]
    bars = ax.barh(features, scores, color=colors)
    ax.set_xlabel("Information Gain (bits)")
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, val in zip(bars, scores):
        ax.text(
            val + 0.005,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            fontsize=8,
        )

    fig.tight_layout()
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_pca_variance(
    pca_reducer: PCAReducer,
    output_path: str | Path,
    title: str = "PCA Explained & Cumulative Variance",
) -> Path:
    """Save scree + cumulative explained variance plot with threshold reference line."""
    if not pca_reducer.is_fitted_:
        raise RuntimeError("PCAReducer must be fitted before plotting.")

    k = pca_reducer.n_components_
    x = np.arange(1, k + 1)
    ind_pct = pca_reducer.explained_variance_ratio_ * 100.0
    cum_pct = pca_reducer.cumulative_variance_ratio_ * 100.0

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x, ind_pct, alpha=0.65, color="#3b82f6", label="Individual Variance (%)")
    ax.plot(x, cum_pct, marker="o", color="#dc2626", linewidth=2, label="Cumulative Variance (%)")
    ax.axhline(
        pca_reducer.variance_threshold * 100.0,
        color="#16a34a",
        linestyle="--",
        linewidth=1.5,
        label=f"{pca_reducer.variance_threshold * 100:.0f}% Threshold",
    )

    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_title(f"{title} (k={k}, total={cum_pct[-1]:.2f}%)")
    ax.set_xticks(x)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="center right")

    fig.tight_layout()
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest
