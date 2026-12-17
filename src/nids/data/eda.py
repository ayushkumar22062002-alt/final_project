"""Exploratory Data Analysis (EDA) for NSL-KDD and CICIDS2017."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nids.config import resolve_project_path
from nids.data.loader import iter_cicids_chunks, load_nsl_kdd
from nids.data.schemas import NSL_KDD_FEATURE_NAMES


def _to_builtin(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_builtin(v) for v in obj]
    return obj


def summarize_dataframe_quality(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """Compute missing, infinite, duplicate, and basic distribution statistics."""
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    missing_counts = df[feature_cols].isna().sum()
    missing_nonzero = {col: int(cnt) for col, cnt in missing_counts.items() if cnt > 0}

    inf_nonzero: dict[str, int] = {}
    if numeric_cols:
        arr = df[numeric_cols].to_numpy(dtype=np.float64, copy=False)
        inf_mask = np.isinf(arr)
        inf_per_col = inf_mask.sum(axis=0)
        for col, cnt in zip(numeric_cols, inf_per_col):
            if int(cnt) > 0:
                inf_nonzero[col] = int(cnt)

    dup_features = int(df.duplicated(subset=feature_cols).sum())
    dup_full = int(df.duplicated().sum())

    return {
        "n_rows": len(df),
        "n_features": len(feature_cols),
        "duplicate_rows_exact": dup_full,
        "duplicate_rows_features_only": dup_features,
        "missing_values_by_column": missing_nonzero,
        "total_missing_cells": int(sum(missing_nonzero.values())),
        "infinite_values_by_column": inf_nonzero,
        "total_infinite_cells": int(sum(inf_nonzero.values())),
    }


def run_nsl_kdd_eda(
    config_path: str | Path = "configs/nsl_kdd.yaml",
    output_path: str | Path = "artifacts/eda/nsl_kdd_eda.json",
) -> dict[str, Any]:
    """Run full EDA on NSL-KDD train and test splits."""
    train_df, test_df = load_nsl_kdd(config_path)

    def split_summary(df: pd.DataFrame) -> dict[str, Any]:
        quality = summarize_dataframe_quality(df, NSL_KDD_FEATURE_NAMES)
        multiclass_counts = df["target_multiclass"].value_counts().to_dict()
        multiclass_pct = {
            k: round(100.0 * v / len(df), 4) for k, v in multiclass_counts.items()
        }
        binary_counts = df["target_binary"].value_counts().to_dict()
        raw_counts = df["raw_label"].value_counts().to_dict()
        return {
            **quality,
            "multiclass_distribution": multiclass_counts,
            "multiclass_percentage": multiclass_pct,
            "binary_distribution": binary_counts,
            "raw_attack_subtypes": raw_counts,
        }

    train_subtypes = set(train_df["raw_label"].unique())
    test_subtypes = set(test_df["raw_label"].unique())

    report = {
        "dataset": "NSL-KDD",
        "feature_count": len(NSL_KDD_FEATURE_NAMES),
        "categorical_features": ["protocol_type", "service", "flag"],
        "train": split_summary(train_df),
        "test": split_summary(test_df),
        "combined_rows": int(len(train_df) + len(test_df)),
        "unseen_test_attack_subtypes": sorted(test_subtypes - train_subtypes),
    }

    out = resolve_project_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_to_builtin(report), indent=2), encoding="utf-8")
    return report


def run_cicids_eda(
    config_path: str | Path = "configs/cicids2017.yaml",
    output_path: str | Path = "artifacts/eda/cicids2017_eda.json",
) -> dict[str, Any]:
    """Run streaming/chunked EDA across all CICIDS2017 CSV files without loading all rows into RAM."""
    total_rows = 0
    feature_cols: list[str] | None = None
    per_file_stats: list[dict[str, Any]] = []
    multiclass_counts: dict[str, int] = {}
    binary_counts: dict[str, int] = {}
    raw_counts: dict[str, int] = {}
    missing_totals: dict[str, int] = {}
    inf_totals: dict[str, int] = {}

    file_row_acc: dict[str, int] = {}
    for fname, chunk in iter_cicids_chunks(config_path):
        if feature_cols is None:
            feature_cols = [
                c
                for c in chunk.columns
                if c not in {"Label", "raw_label", "target_multiclass", "target_binary"}
            ]

        n_chunk = len(chunk)
        total_rows += n_chunk
        file_row_acc[fname] = file_row_acc.get(fname, 0) + n_chunk

        for k, v in chunk["target_multiclass"].value_counts().items():
            multiclass_counts[k] = multiclass_counts.get(k, 0) + int(v)
        for k, v in chunk["target_binary"].value_counts().items():
            binary_counts[k] = binary_counts.get(k, 0) + int(v)
        for k, v in chunk["raw_label"].value_counts().items():
            raw_counts[k] = raw_counts.get(k, 0) + int(v)

        q = summarize_dataframe_quality(chunk, feature_cols)
        for col, cnt in q["missing_values_by_column"].items():
            missing_totals[col] = missing_totals.get(col, 0) + int(cnt)
        for col, cnt in q["infinite_values_by_column"].items():
            inf_totals[col] = inf_totals.get(col, 0) + int(cnt)

    for fname, rows in file_row_acc.items():
        per_file_stats.append({"file": fname, "rows": rows})

    multiclass_pct = {
        k: round(100.0 * v / total_rows, 4) for k, v in multiclass_counts.items()
    }

    report = {
        "dataset": "CICIDS2017",
        "feature_count": len(feature_cols or []),
        "feature_names": feature_cols or [],
        "total_rows": total_rows,
        "files": per_file_stats,
        "multiclass_distribution": dict(sorted(multiclass_counts.items(), key=lambda kv: -kv[1])),
        "multiclass_percentage": multiclass_pct,
        "binary_distribution": binary_counts,
        "raw_label_distribution": dict(sorted(raw_counts.items(), key=lambda kv: -kv[1])),
        "missing_values_by_column": missing_totals,
        "total_missing_cells": int(sum(missing_totals.values())),
        "infinite_values_by_column": inf_totals,
        "total_infinite_cells": int(sum(inf_totals.values())),
    }

    out = resolve_project_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_to_builtin(report), indent=2), encoding="utf-8")
    return report
