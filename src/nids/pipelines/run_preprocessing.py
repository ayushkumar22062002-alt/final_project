"""CLI pipeline for Phase 3 preprocessing verification and diagnostics."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from nids.config import load_yaml_config, resolve_project_path
from nids.data.loader import load_cicids_sampled, load_nsl_kdd
from nids.preprocessing import (
    NIDSPreprocessor,
    analyze_class_distribution,
    analyze_outliers_iqr,
    deduplicate_training_data,
    split_cicids2017,
    split_nsl_kdd,
    validate_cicids_features,
    validate_nsl_kdd_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def run_nsl_kdd_preprocessing_diagnostics(
    config_path: str | Path = "configs/nsl_kdd.yaml",
) -> dict[str, Any]:
    """Validate NSL-KDD preprocessing, splitting, outlier diagnostics, and transformed shapes."""
    cfg = load_yaml_config(config_path)
    train_df, test_df = load_nsl_kdd(config_path)
    schema = validate_nsl_kdd_features(train_df)

    splits = split_nsl_kdd(
        train_df,
        test_df,
        feature_cols=schema.feature_columns,
        target_mode="multiclass",
        validation_size=float(cfg["splitting"]["validation_size"]),
        random_seed=int(cfg["splitting"]["random_seed"]),
        stratify=bool(cfg["splitting"]["stratify"]),
    )

    n_removed = 0
    X_tr, y_tr = splits.X_train, splits.y_train
    if cfg["preprocessing"].get("drop_train_duplicates", True):
        X_tr, y_tr, n_removed = deduplicate_training_data(X_tr, y_tr, schema.feature_columns)

    outliers = analyze_outliers_iqr(X_tr, schema.numerical_columns)
    pre = NIDSPreprocessor(
        categorical_cols=schema.categorical_columns,
        numerical_cols=schema.numerical_columns,
        categorical_encoding=cfg["preprocessing"]["categorical_encoding"],
        scaler_type=cfg["preprocessing"]["scaler"],
    )
    X_tr_arr = pre.fit_transform(X_tr)
    X_val_arr = pre.transform(splits.X_val)
    X_te_arr = pre.transform(splits.X_test)

    report = {
        "dataset": "NSL-KDD",
        "feature_groups": schema.group_counts,
        "constant_columns_in_train": schema.constant_columns_in_train,
        "train_duplicates_removed": n_removed,
        "split_shapes": {
            "train": list(X_tr_arr.shape),
            "val": list(X_val_arr.shape),
            "test": list(X_te_arr.shape),
        },
        "nan_after_transform": {
            "train": int(np.isnan(X_tr_arr).sum()),
            "val": int(np.isnan(X_val_arr).sum()),
            "test": int(np.isnan(X_te_arr).sum()),
        },
        "class_distribution": {
            "train": analyze_class_distribution(y_tr),
            "val": analyze_class_distribution(splits.y_val),
            "test": analyze_class_distribution(splits.y_test),
        },
        "outlier_diagnostics_train": outliers,
    }

    out_path = resolve_project_path("artifacts/preprocessing/nsl_kdd_preprocessing.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_cicids_preprocessing_diagnostics(
    config_path: str | Path = "configs/cicids2017.yaml",
) -> dict[str, Any]:
    """Validate CICIDS2017 sampled preprocessing, splitting, and NaN/Inf cleanup."""
    cfg = load_yaml_config(config_path)
    sampled_df = load_cicids_sampled(config_path)
    schema = validate_cicids_features(sampled_df, drop_duplicate_columns=True)

    splits = split_cicids2017(
        sampled_df,
        feature_cols=schema.feature_columns,
        target_mode="multiclass",
        train_size=float(cfg["splitting"]["train_size"]),
        val_size=float(cfg["splitting"]["val_size"]),
        test_size=float(cfg["splitting"]["test_size"]),
        random_seed=int(cfg["splitting"]["random_seed"]),
        stratify=bool(cfg["splitting"]["stratify"]),
    )

    n_removed = 0
    X_tr, y_tr = splits.X_train, splits.y_train
    if cfg["preprocessing"].get("drop_train_duplicates", True):
        X_tr, y_tr, n_removed = deduplicate_training_data(X_tr, y_tr, schema.feature_columns)

    outliers = analyze_outliers_iqr(X_tr, schema.numerical_columns)
    pre = NIDSPreprocessor(
        categorical_cols=schema.categorical_columns,
        numerical_cols=schema.numerical_columns,
        scaler_type=cfg["preprocessing"]["scaler"],
        imputation_strategy=cfg["preprocessing"].get("imputation_strategy", "median"),
    )
    X_tr_arr = pre.fit_transform(X_tr)
    X_val_arr = pre.transform(splits.X_val)
    X_te_arr = pre.transform(splits.X_test)

    report = {
        "dataset": "CICIDS2017 (Stratified Sample)",
        "sample_fraction": cfg["sampling"]["sample_fraction"],
        "feature_count_after_schema_validation": len(schema.feature_columns),
        "constant_columns_in_train": schema.constant_columns_in_train,
        "train_duplicates_removed": n_removed,
        "split_shapes": {
            "train": list(X_tr_arr.shape),
            "val": list(X_val_arr.shape),
            "test": list(X_te_arr.shape),
        },
        "nan_or_inf_after_transform": {
            "train": int((~np.isfinite(X_tr_arr)).sum()),
            "val": int((~np.isfinite(X_val_arr)).sum()),
            "test": int((~np.isfinite(X_te_arr)).sum()),
        },
        "class_distribution": {
            "train": analyze_class_distribution(y_tr),
            "val": analyze_class_distribution(splits.y_val),
            "test": analyze_class_distribution(splits.y_test),
        },
        "outlier_diagnostics_train": outliers,
    }

    out_path = resolve_project_path("artifacts/preprocessing/cicids2017_preprocessing.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """Run preprocessing diagnostics for NSL-KDD and sampled CICIDS2017."""
    nsl_report = run_nsl_kdd_preprocessing_diagnostics()
    print("=== NSL-KDD PREPROCESSING ===")
    print(
        json.dumps(
            {
                "split_shapes": nsl_report["split_shapes"],
                "nan": nsl_report["nan_after_transform"],
            },
            indent=2,
        )
    )

    cicids_report = run_cicids_preprocessing_diagnostics()
    print("=== CICIDS2017 PREPROCESSING (SAMPLED) ===")
    print(
        json.dumps(
            {
                "split_shapes": cicids_report["split_shapes"],
                "nan_or_inf": cicids_report["nan_or_inf_after_transform"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
