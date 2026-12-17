"""Phase 2 tests: dataset schemas, label mappings, loaders, and EDA summary checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nids.data.eda import summarize_dataframe_quality
from nids.data.loader import clean_cicids_columns, load_nsl_kdd_split
from nids.data.schemas import (
    NSL_KDD_CATEGORICAL_FEATURES,
    NSL_KDD_FEATURE_GROUPS,
    NSL_KDD_FEATURE_NAMES,
    map_cicids_label,
    map_nsl_kdd_label,
)


def test_nsl_kdd_41_features_and_groups() -> None:
    assert len(NSL_KDD_FEATURE_NAMES) == 41
    assert len(set(NSL_KDD_FEATURE_NAMES)) == 41
    grouped = (
        NSL_KDD_FEATURE_GROUPS["basic"]
        + NSL_KDD_FEATURE_GROUPS["content"]
        + NSL_KDD_FEATURE_GROUPS["temporal"]
        + NSL_KDD_FEATURE_GROUPS["host"]
    )
    assert grouped == NSL_KDD_FEATURE_NAMES
    assert set(NSL_KDD_CATEGORICAL_FEATURES) == {"protocol_type", "service", "flag"}


@pytest.mark.parametrize(
    "raw_label,expected_multi,expected_bin",
    [
        ("normal", "Normal", "Normal"),
        ("neptune.", "DoS", "Attack"),
        ("ipsweep", "Probe", "Attack"),
        ("guess_passwd", "R2L", "Attack"),
        ("buffer_overflow", "U2R", "Attack"),
    ],
)
def test_nsl_kdd_label_mapping(raw_label: str, expected_multi: str, expected_bin: str) -> None:
    assert map_nsl_kdd_label(raw_label, "multiclass") == expected_multi
    assert map_nsl_kdd_label(raw_label, "binary") == expected_bin


def test_nsl_kdd_unknown_label_raises() -> None:
    with pytest.raises(ValueError, match="Unknown NSL-KDD"):
        map_nsl_kdd_label("not_an_attack", "multiclass")


@pytest.mark.parametrize(
    "raw_label,expected_multi,expected_bin",
    [
        ("BENIGN", "Normal Traffic", "Normal"),
        ("DDoS", "DoS/DDoS", "Attack"),
        ("DoS Hulk", "DoS/DDoS", "Attack"),
        ("PortScan", "Port Scanning", "Attack"),
        ("FTP-Patator", "Brute Force", "Attack"),
        ("Web Attack \ufffd XSS", "Web Attack", "Attack"),
        ("Web Attack – Brute Force", "Web Attack", "Attack"),
        ("Bot", "Botnet", "Attack"),
        ("Heartbleed", "Other Attack", "Attack"),
    ],
)
def test_cicids_label_mapping(raw_label: str, expected_multi: str, expected_bin: str) -> None:
    assert map_cicids_label(raw_label, "multiclass") == expected_multi
    assert map_cicids_label(raw_label, "binary") == expected_bin


def test_clean_cicids_columns_strips_whitespace() -> None:
    df = pd.DataFrame({" Flow Duration ": [10], " Label": ["BENIGN"]})
    cleaned = clean_cicids_columns(df)
    assert list(cleaned.columns) == ["Flow Duration", "Label"]


def test_summarize_dataframe_quality_detects_missing_inf_and_duplicates() -> None:
    df = pd.DataFrame(
        {
            "f1": [1.0, 1.0, np.inf, np.nan],
            "f2": [2.0, 2.0, 3.0, 4.0],
            "cat": ["tcp", "tcp", "udp", "tcp"],
        }
    )
    summary = summarize_dataframe_quality(df, ["f1", "f2", "cat"])
    assert summary["n_rows"] == 4
    assert summary["duplicate_rows_exact"] == 1
    assert summary["total_missing_cells"] == 1
    assert summary["total_infinite_cells"] == 1
    assert summary["missing_values_by_column"] == {"f1": 1}
    assert summary["infinite_values_by_column"] == {"f1": 1}


def test_load_nsl_kdd_split_parses_43_columns(tmp_path) -> None:
    sample_file = tmp_path / "sample_nsl.txt"
    row1 = ["0", "tcp", "http", "SF"] + ["0"] * 37 + ["normal", "21"]
    row2 = ["0", "tcp", "private", "S0"] + ["1"] * 37 + ["neptune", "19"]
    sample_file.write_text("\n".join([",".join(row1), ",".join(row2)]) + "\n", encoding="utf-8")

    df = load_nsl_kdd_split(sample_file)
    assert len(df) == 2
    assert list(df["target_multiclass"]) == ["Normal", "DoS"]
    assert list(df["target_binary"]) == ["Normal", "Attack"]


def test_real_nsl_kdd_loaded_if_present() -> None:
    from nids.config import resolve_project_path
    from nids.data.loader import load_nsl_kdd

    train_path = resolve_project_path("data/raw/nsl_kdd/KDDTrain+.txt")
    if not train_path.exists():
        pytest.skip("NSL-KDD raw data not present")
    train_df, test_df = load_nsl_kdd()
    assert len(train_df) == 125973
    assert len(test_df) == 22544
    assert set(train_df["target_multiclass"].unique()) == {"Normal", "DoS", "Probe", "R2L", "U2R"}

