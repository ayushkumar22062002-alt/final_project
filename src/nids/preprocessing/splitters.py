"""Reproducible stratified train/validation/test splitting."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DatasetSplits:
    """Container holding strictly separated train, validation, and test DataFrames and targets."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    target_column: str


def split_nsl_kdd(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target_mode: str = "multiclass",
    validation_size: float = 0.15,
    random_seed: int = 42,
    stratify: bool = True,
) -> DatasetSplits:
    """Create stratified train/val split from KDDTrain+ while preserving KDDTest+ as locked test."""
    target_col = "target_multiclass" if target_mode == "multiclass" else "target_binary"
    if target_col not in train_df.columns or target_col not in test_df.columns:
        raise ValueError(f"Missing target column {target_col!r} in NSL-KDD DataFrames")

    X_full_train = train_df[feature_cols].copy()
    y_full_train = train_df[target_col].copy()

    strat_vec = y_full_train if stratify else None
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_full_train,
        y_full_train,
        test_size=validation_size,
        random_state=random_seed,
        stratify=strat_vec,
    )

    return DatasetSplits(
        X_train=X_tr.reset_index(drop=True),
        y_train=y_tr.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        X_test=test_df[feature_cols].copy().reset_index(drop=True),
        y_test=test_df[target_col].copy().reset_index(drop=True),
        target_column=target_col,
    )


def split_cicids2017(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_mode: str = "multiclass",
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_seed: int = 42,
    stratify: bool = True,
) -> DatasetSplits:
    """Split CICIDS2017 into stratified train / validation / test sets."""
    if not abs((train_size + val_size + test_size) - 1.0) < 1e-6:
        raise ValueError("train_size + val_size + test_size must equal 1.0")

    target_col = "target_multiclass" if target_mode == "multiclass" else "target_binary"
    if target_col not in df.columns:
        raise ValueError(f"Missing target column {target_col!r} in CICIDS2017 DataFrame")

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    strat_first = y if stratify else None
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X,
        y,
        train_size=train_size,
        random_state=random_seed,
        stratify=strat_first,
    )

    val_ratio_of_tmp = val_size / (val_size + test_size)
    strat_second = y_tmp if stratify else None
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp,
        y_tmp,
        train_size=val_ratio_of_tmp,
        random_state=random_seed,
        stratify=strat_second,
    )

    return DatasetSplits(
        X_train=X_tr.reset_index(drop=True),
        y_train=y_tr.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        X_test=X_te.reset_index(drop=True),
        y_test=y_te.reset_index(drop=True),
        target_column=target_col,
    )
