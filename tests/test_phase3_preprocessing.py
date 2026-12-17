"""Phase 3 tests: leak-free preprocessing, splitting, infinite/missing handling, and validators."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nids.data.schemas import NSL_KDD_FEATURE_NAMES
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


def _make_synthetic_nsl_df(n_rows: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data: dict[str, object] = {}
    for col in NSL_KDD_FEATURE_NAMES:
        if col == "protocol_type":
            data[col] = rng.choice(["tcp", "udp", "icmp"], size=n_rows)
        elif col == "service":
            data[col] = rng.choice(["http", "private", "ftp"], size=n_rows)
        elif col == "flag":
            data[col] = rng.choice(["SF", "S0", "REJ"], size=n_rows)
        else:
            data[col] = rng.normal(loc=10.0, scale=2.0, size=n_rows)
    df = pd.DataFrame(data)
    labels = ["Normal"] * (n_rows // 2) + ["DoS"] * (n_rows - n_rows // 2)
    df["target_multiclass"] = labels
    df["target_binary"] = ["Normal" if x == "Normal" else "Attack" for x in labels]
    return df


def test_validate_nsl_kdd_features_groups() -> None:
    df = _make_synthetic_nsl_df(20)
    res = validate_nsl_kdd_features(df)
    assert res.group_counts == {"basic": 9, "content": 13, "temporal": 9, "host": 10}
    assert len(res.feature_columns) == 41


def test_validate_cicids_drops_identical_duplicate_header() -> None:
    cols = {f"feat_{i}": np.arange(10, dtype=float) for i in range(55)}
    cols["Fwd Header Length"] = np.arange(10, dtype=float) * 2
    cols["Fwd Header Length.1"] = np.arange(10, dtype=float) * 2
    cols["Label"] = ["BENIGN"] * 10
    df = pd.DataFrame(cols)
    res = validate_cicids_features(df, drop_duplicate_columns=True)
    assert "Fwd Header Length" in res.feature_columns
    assert "Fwd Header Length.1" not in res.feature_columns


def test_preprocessor_prevents_data_leakage_and_handles_inf_and_unseen_categories() -> None:
    X_train = pd.DataFrame(
        {
            "num1": [1.0, 2.0, 3.0, 4.0],
            "num2": [10.0, 20.0, np.inf, 40.0],
            "cat": ["tcp", "udp", "tcp", "udp"],
        }
    )
    # Test contains extreme outlier + unseen category "sctp" + -inf
    X_test = pd.DataFrame(
        {
            "num1": [1000.0, 2.0],
            "num2": [-np.inf, np.nan],
            "cat": ["sctp", "tcp"],
        }
    )

    pre = NIDSPreprocessor(
        categorical_cols=["cat"],
        numerical_cols=["num1", "num2"],
        categorical_encoding="onehot",
        scaler_type="standard",
    )
    X_tr_out = pre.fit_transform(X_train)
    # Train statistics must NOT be affected by X_test's 1000.0
    assert np.isclose(X_tr_out[:, 0].mean(), 0.0, atol=1e-9)

    X_te_out = pre.transform(X_test)
    assert np.isfinite(X_te_out).all()
    # Unseen category "sctp" produces all-zero one-hot columns
    assert np.allclose(X_te_out[0, 2:], 0.0)
    # Median of train num2 ([10, 20, 40]) is 20.0; ensure imputed test rows match train num2=20.0 row
    assert np.isclose(X_te_out[0, 1], X_tr_out[1, 1])
    assert np.isclose(X_te_out[1, 1], X_tr_out[1, 1])


def test_preprocessor_ordinal_encoding_preserves_feature_count() -> None:
    X_train = pd.DataFrame({"num1": [1.0, 2.0, 3.0], "cat": ["tcp", "udp", "icmp"]})
    X_test = pd.DataFrame({"num1": [2.0], "cat": ["unseen_proto"]})
    pre = NIDSPreprocessor(
        categorical_cols=["cat"],
        numerical_cols=["num1"],
        categorical_encoding="ordinal",
    )
    X_tr = pre.fit_transform(X_train)
    X_te = pre.transform(X_test)
    assert X_tr.shape == (3, 2)
    assert X_te.shape == (1, 2)
    assert np.isfinite(X_te).all()


def test_deduplicate_training_data_only() -> None:
    X_tr = pd.DataFrame({"a": [1, 1, 2], "b": [10, 10, 20]})
    y_tr = pd.Series(["Normal", "Normal", "DoS"])
    X_clean, y_clean, removed = deduplicate_training_data(X_tr, y_tr, ["a", "b"])
    assert removed == 1
    assert len(X_clean) == 2
    assert list(y_clean) == ["Normal", "DoS"]


def test_split_nsl_kdd_and_cicids_stratification() -> None:
    nsl_train = _make_synthetic_nsl_df(40)
    nsl_test = _make_synthetic_nsl_df(10)
    splits = split_nsl_kdd(
        nsl_train, nsl_test, NSL_KDD_FEATURE_NAMES, target_mode="multiclass", validation_size=0.2, random_seed=7
    )
    assert len(splits.X_train) == 32
    assert len(splits.X_val) == 8
    assert len(splits.X_test) == 10

    cic_df = _make_synthetic_nsl_df(100)
    cic_splits = split_cicids2017(
        cic_df, NSL_KDD_FEATURE_NAMES, target_mode="binary", train_size=0.7, val_size=0.15, test_size=0.15, random_seed=7
    )
    assert len(cic_splits.X_train) == 70
    assert len(cic_splits.X_val) == 15
    assert len(cic_splits.X_test) == 15


def test_class_distribution_and_outlier_analysis() -> None:
    y = pd.Series(["Normal", "Normal", "Normal", "DoS"])
    dist = analyze_class_distribution(y)
    assert dist["Normal"]["count"] == 3
    assert dist["Normal"]["percentage"] == pytest.approx(75.0)

    df = pd.DataFrame({"x": [1.0, 2.0, 2.5, 3.0, 100.0]})
    outliers = analyze_outliers_iqr(df, ["x"])
    assert outliers["features_with_outliers"] == 1
    assert outliers["top_outlier_features"][0]["outlier_count"] == 1
