"""Feature engineering & schema validators for NSL-KDD and CICIDS2017."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nids.data.schemas import (
    NSL_KDD_CATEGORICAL_FEATURES,
    NSL_KDD_FEATURE_GROUPS,
    NSL_KDD_FEATURE_NAMES,
    NSL_KDD_NUMERICAL_FEATURES,
)


@dataclass(frozen=True)
class FeatureSchemaValidation:
    """Result of validating a dataset DataFrame against its expected feature schema."""

    dataset_name: str
    feature_columns: list[str]
    categorical_columns: list[str]
    numerical_columns: list[str]
    group_counts: dict[str, int]
    constant_columns_in_train: list[str]


def validate_nsl_kdd_features(df: pd.DataFrame) -> FeatureSchemaValidation:
    """Validate that an NSL-KDD DataFrame contains all 41 Basic/Content/Temporal/Host features."""
    missing = [col for col in NSL_KDD_FEATURE_NAMES if col not in df.columns]
    if missing:
        raise ValueError(f"NSL-KDD DataFrame is missing required features: {missing}")

    group_counts = {grp: len(cols) for grp, cols in NSL_KDD_FEATURE_GROUPS.items()}
    constant_cols = [
        col for col in NSL_KDD_NUMERICAL_FEATURES if df[col].nunique(dropna=True) <= 1
    ]
    return FeatureSchemaValidation(
        dataset_name="nsl_kdd",
        feature_columns=list(NSL_KDD_FEATURE_NAMES),
        categorical_columns=list(NSL_KDD_CATEGORICAL_FEATURES),
        numerical_columns=list(NSL_KDD_NUMERICAL_FEATURES),
        group_counts=group_counts,
        constant_columns_in_train=constant_cols,
    )


def validate_cicids_features(
    df: pd.DataFrame,
    drop_duplicate_columns: bool = True,
) -> FeatureSchemaValidation:
    """Validate CICIDS2017 flow features without forcing an incompatible 41-feature schema."""
    non_feature_cols = {"Label", "raw_label", "target_multiclass", "target_binary"}
    feature_cols = [col for col in df.columns if col not in non_feature_cols]
    if len(feature_cols) < 50:
        raise ValueError(
            f"Expected CICIDS2017 flow feature set (>=50 columns), found {len(feature_cols)}"
        )

    # Identify exact duplicate feature columns such as 'Fwd Header Length.1' if identical
    if (
        drop_duplicate_columns
        and "Fwd Header Length.1" in feature_cols
        and "Fwd Header Length" in feature_cols
        and df["Fwd Header Length"].equals(df["Fwd Header Length.1"])
    ):
        feature_cols = [c for c in feature_cols if c != "Fwd Header Length.1"]

    categorical_cols = [
        col for col in feature_cols if not pd.api.types.is_numeric_dtype(df[col])
    ]
    numerical_cols = [col for col in feature_cols if col not in categorical_cols]
    constant_cols = [
        col for col in numerical_cols if df[col].nunique(dropna=True) <= 1
    ]

    return FeatureSchemaValidation(
        dataset_name="cicids2017",
        feature_columns=feature_cols,
        categorical_columns=categorical_cols,
        numerical_columns=numerical_cols,
        group_counts={"flow_features": len(feature_cols)},
        constant_columns_in_train=constant_cols,
    )
