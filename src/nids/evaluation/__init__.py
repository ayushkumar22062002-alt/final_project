"""Evaluation metrics, plots, and comparison reports."""

from nids.evaluation.metrics import compute_classification_metrics
from nids.evaluation.plots import (
    plot_confusion_matrix,
    plot_latency_comparison,
    plot_model_comparison,
    plot_per_class_f1_heatmap,
)
from nids.evaluation.reports import PAPER_REPORTED_REFERENCE, build_comparison_summary

__all__ = [
    "PAPER_REPORTED_REFERENCE",
    "build_comparison_summary",
    "compute_classification_metrics",
    "plot_confusion_matrix",
    "plot_latency_comparison",
    "plot_model_comparison",
    "plot_per_class_f1_heatmap",
]
