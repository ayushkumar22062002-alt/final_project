"""Classification evaluation metrics (multiclass, binary, per-class, ROC-AUC, latency, size)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    classes: list[str] | np.ndarray | None = None,
    fit_seconds: float | None = None,
    predict_seconds: float | None = None,
    model_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Compute comprehensive classification metrics without relying on accuracy alone."""
    y_t = np.asarray(y_true).astype(str)
    y_p = np.asarray(y_pred).astype(str)

    if classes is None:
        labels = sorted(set(y_t.tolist()) | set(y_p.tolist()))
    else:
        labels = [str(c) for c in classes]

    acc = float(accuracy_score(y_t, y_p))
    prec_macro = float(precision_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    prec_weighted = float(
        precision_score(y_t, y_p, labels=labels, average="weighted", zero_division=0)
    )
    rec_macro = float(recall_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    rec_weighted = float(
        recall_score(y_t, y_p, labels=labels, average="weighted", zero_division=0)
    )
    f1_macro = float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_t, y_p, labels=labels, average="weighted", zero_division=0))

    report = classification_report(
        y_t, y_p, labels=labels, output_dict=True, zero_division=0
    )
    per_class: dict[str, dict[str, float | int]] = {}
    for cls in labels:
        cls_stats = report.get(cls, {})
        per_class[cls] = {
            "precision": round(float(cls_stats.get("precision", 0.0)), 6),
            "recall": round(float(cls_stats.get("recall", 0.0)), 6),
            "f1": round(float(cls_stats.get("f1-score", 0.0)), 6),
            "support": int(cls_stats.get("support", 0)),
        }

    cm = confusion_matrix(y_t, y_p, labels=labels).tolist()

    roc_auc_ovr_macro: float | None = None
    roc_auc_ovr_weighted: float | None = None
    roc_auc_note: str | None = None

    if y_proba is not None:
        proba = np.asarray(y_proba, dtype=np.float64)
        present_classes = set(y_t.tolist())
        if len(labels) == 2 and proba.shape[1] == 2:
            if len(present_classes) == 2:
                # Positive class is index 1 (e.g., Attack or Normal depending on sorted order)
                pos_idx = 1 if "Attack" not in labels else labels.index("Attack")
                y_bin = (y_t == labels[pos_idx]).astype(int)
                auc_val = float(roc_auc_score(y_bin, proba[:, pos_idx]))
                roc_auc_ovr_macro = auc_val
                roc_auc_ovr_weighted = auc_val
            else:
                roc_auc_note = "Only one class present in y_true; ROC-AUC undefined."
        elif len(labels) > 2 and proba.shape[1] == len(labels):
            if set(labels).issubset(present_classes):
                try:
                    # sklearn requires labels sorted alphabetically to align with probability columns
                    order = sorted(range(len(labels)), key=lambda i: labels[i])
                    sorted_labels = [labels[i] for i in order]
                    sorted_proba = proba[:, order]
                    roc_auc_ovr_macro = float(
                        roc_auc_score(
                            y_t,
                            sorted_proba,
                            labels=sorted_labels,
                            multi_class="ovr",
                            average="macro",
                        )
                    )
                    roc_auc_ovr_weighted = float(
                        roc_auc_score(
                            y_t,
                            sorted_proba,
                            labels=sorted_labels,
                            multi_class="ovr",
                            average="weighted",
                        )
                    )
                except ValueError as exc:
                    roc_auc_note = f"ROC-AUC unavailable: {exc}"
            else:
                missing_cls = sorted(set(labels) - present_classes)
                roc_auc_note = f"ROC-AUC undefined because classes missing in y_true: {missing_cls}"
        else:
            roc_auc_note = "Probability column count does not match class label count."

    return {
        "accuracy": round(acc, 6),
        "precision_macro": round(prec_macro, 6),
        "precision_weighted": round(prec_weighted, 6),
        "recall_macro": round(rec_macro, 6),
        "recall_weighted": round(rec_weighted, 6),
        "macro_f1": round(f1_macro, 6),
        "weighted_f1": round(f1_weighted, 6),
        "roc_auc_macro": round(roc_auc_ovr_macro, 6) if roc_auc_ovr_macro is not None else None,
        "roc_auc_weighted": (
            round(roc_auc_ovr_weighted, 6) if roc_auc_ovr_weighted is not None else None
        ),
        "roc_auc_note": roc_auc_note,
        "labels": labels,
        "per_class": per_class,
        "confusion_matrix": cm,
        "fit_seconds": round(float(fit_seconds), 4) if fit_seconds is not None else None,
        "predict_seconds": (
            round(float(predict_seconds), 4) if predict_seconds is not None else None
        ),
        "model_size_bytes": int(model_size_bytes) if model_size_bytes is not None else None,
    }
