"""Data cleaning, infinite/missing handling, duplicate detection, and diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def replace_infinite_with_nan(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Return a copy with +inf/-inf values replaced by NaN in specified numeric columns."""
    out = df.copy()
    if numeric_cols:
        out[numeric_cols] = out[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return out


def deduplicate_training_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Remove duplicate feature rows strictly within the training split."""
    dup_mask = X_train.duplicated(subset=feature_cols, keep="first")
    n_removed = int(dup_mask.sum())
    if n_removed == 0:
        return X_train, y_train, 0
    keep_mask = ~dup_mask
    return (
        X_train.loc[keep_mask].reset_index(drop=True),
        y_train.loc[keep_mask].reset_index(drop=True),
        n_removed,
    )


def analyze_class_distribution(y: pd.Series) -> dict[str, dict[str, float | int]]:
    """Compute exact counts and percentages per class."""
    total = len(y)
    counts = y.value_counts()
    return {
        str(cls): {
            "count": int(cnt),
            "percentage": round(100.0 * int(cnt) / total, 4) if total > 0 else 0.0,
        }
        for cls, cnt in counts.items()
    }


def analyze_outliers_iqr(
    df: pd.DataFrame,
    numeric_cols: list[str],
    iqr_multiplier: float = 1.5,
    top_n: int = 15,
) -> dict[str, Any]:
    """Compute IQR-based outlier diagnostics on training numerical features (does not drop rows)."""
    clean_df = replace_infinite_with_nan(df, numeric_cols)
    outlier_summary: list[dict[str, Any]] = []
    n_rows = len(clean_df)

    for col in numeric_cols:
        series = clean_df[col].dropna()
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0.0:
            # Many sparse NIDS indicators have Q1=Q3=0; count non-median extreme values > Q3
            outlier_count = int((series > q3).sum())
        else:
            lower = q1 - iqr_multiplier * iqr
            upper = q3 + iqr_multiplier * iqr
            outlier_count = int(((series < lower) | (series > upper)).sum())

        if outlier_count > 0:
            outlier_summary.append(
                {
                    "feature": col,
                    "outlier_count": outlier_count,
                    "outlier_percentage": round(100.0 * outlier_count / max(n_rows, 1), 4),
                    "q1": round(q1, 6),
                    "q3": round(q3, 6),
                    "iqr": round(iqr, 6),
                }
            )

    outlier_summary.sort(key=lambda item: item["outlier_count"], reverse=True)
    return {
        "method": "IQR",
        "iqr_multiplier": iqr_multiplier,
        "features_with_outliers": len(outlier_summary),
        "top_outlier_features": outlier_summary[:top_n],
    }
