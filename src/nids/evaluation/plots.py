"""Evaluation visualization utilities for NIDS experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    labels: list[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
    normalize: bool = True,
) -> Path:
    """Plot raw or row-normalized confusion matrix heatmap."""
    arr = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = arr.sum(axis=1, keepdims=True)
        disp = np.divide(arr, row_sums, out=np.zeros_like(arr), where=row_sums > 0)
        fmt = ".2%"
        cbar_label = "Recall / Row Proportion"
    else:
        disp = arr
        fmt = ".0f"
        cbar_label = "Sample Count"

    fig, ax = plt.subplots(figsize=(max(6.5, len(labels) * 1.15), max(5.5, len(labels) * 0.95)))
    sns.heatmap(
        disp,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": cbar_label},
        ax=ax,
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_model_comparison(
    models_data: list[dict[str, Any]],
    output_path: str | Path,
    title: str = "Model Performance Comparison",
) -> Path:
    """Plot grouped bar chart comparing Accuracy, Macro-F1, Weighted-F1, and ROC-AUC."""
    names = [m["model_name"] for m in models_data]
    acc = [m["test_metrics"]["accuracy"] * 100.0 for m in models_data]
    macro_f1 = [m["test_metrics"]["macro_f1"] * 100.0 for m in models_data]
    w_f1 = [m["test_metrics"]["weighted_f1"] * 100.0 for m in models_data]
    auc = [(m["test_metrics"]["roc_auc_weighted"] or 0.0) * 100.0 for m in models_data]

    x = np.arange(len(names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - 1.5 * width, acc, width, label="Accuracy (%)", color="#2563eb")
    ax.bar(x - 0.5 * width, macro_f1, width, label="Macro F1 (%)", color="#dc2626")
    ax.bar(x + 0.5 * width, w_f1, width, label="Weighted F1 (%)", color="#16a34a")
    ax.bar(x + 1.5 * width, auc, width, label="Weighted ROC-AUC (%)", color="#9333ea")

    ax.set_ylabel("Score (%)")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=28, ha="right", fontsize=9)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_per_class_f1_heatmap(
    models_data: list[dict[str, Any]],
    output_path: str | Path,
    title: str = "Per-Class F1 Score Heatmap (Minority Attack Visibility)",
) -> Path:
    """Plot heatmap of per-class F1 scores across all evaluated models."""
    if not models_data:
        raise ValueError("models_data cannot be empty")
    labels = models_data[0]["test_metrics"]["labels"]
    model_names = [m["model_name"] for m in models_data]
    matrix = np.array(
        [
            [m["test_metrics"]["per_class"][cls]["f1"] * 100.0 for cls in labels]
            for m in models_data
        ],
        dtype=np.float64,
    )

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.4), max(5.5, len(model_names) * 0.55)))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        xticklabels=labels,
        yticklabels=model_names,
        vmin=0,
        vmax=100,
        cbar_kws={"label": "F1 Score (%)"},
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Traffic Class")
    ax.set_ylabel("Model")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_latency_comparison(
    models_data: list[dict[str, Any]],
    output_path: str | Path,
    title: str = "Training vs. Prediction Latency",
) -> Path:
    """Plot horizontal paired bars of fit_seconds and predict_seconds (log-friendly)."""
    names = [m["model_name"] for m in models_data][::-1]
    fit_t = [max(m["test_metrics"]["fit_seconds"] or 0.0, 1e-4) for m in models_data][::-1]
    pred_t = [max(m["test_metrics"]["predict_seconds"] or 0.0, 1e-4) for m in models_data][::-1]

    y = np.arange(len(names))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11, max(5, 0.55 * len(names))))
    ax.barh(y + h / 2, fit_t, h, label="Train / Index Time (s)", color="#0ea5e9")
    ax.barh(y - h / 2, pred_t, h, label="Test Prediction Time (s)", color="#f97316")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Duration in Seconds (log scale)")
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest
