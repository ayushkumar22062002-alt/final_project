"""Dataset loaders for NSL-KDD and memory-aware CICIDS2017 loading."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from nids.config import load_yaml_config, resolve_project_path
from nids.data.schemas import (
    NSL_KDD_COLUMNS_WITH_LABEL,
    NSL_KDD_FEATURE_NAMES,
    map_cicids_label,
    map_nsl_kdd_label,
    normalize_cicids_raw_label,
)


def load_nsl_kdd_split(
    file_path: str | Path,
    include_difficulty: bool = True,
) -> pd.DataFrame:
    """Load an NSL-KDD raw CSV/TXT file and attach canonical column names + mapped targets."""
    path = resolve_project_path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"NSL-KDD file not found: {path}")

    df = pd.read_csv(path, header=None)
    if df.shape[1] == 43:
        df.columns = NSL_KDD_COLUMNS_WITH_LABEL
    elif df.shape[1] == 42:
        df.columns = NSL_KDD_FEATURE_NAMES + ["label"]
    else:
        raise ValueError(f"Expected 42 or 43 columns in NSL-KDD file {path}, found {df.shape[1]}")

    if not include_difficulty and "difficulty_level" in df.columns:
        df = df.drop(columns=["difficulty_level"])

    df["raw_label"] = df["label"].astype(str).str.strip().str.rstrip(".")
    df["target_multiclass"] = df["raw_label"].map(lambda x: map_nsl_kdd_label(x, "multiclass"))
    df["target_binary"] = df["raw_label"].map(lambda x: map_nsl_kdd_label(x, "binary"))
    return df


def load_nsl_kdd(config_path: str | Path = "configs/nsl_kdd.yaml") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load official NSL-KDD train and test datasets according to YAML config."""
    cfg = load_yaml_config(config_path)["dataset"]
    raw_dir = resolve_project_path(cfg["raw_dir"])
    train_df = load_nsl_kdd_split(raw_dir / cfg["train_file"])
    test_df = load_nsl_kdd_split(raw_dir / cfg["test_file"])
    return train_df, test_df


def clean_cicids_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from CICIDS2017 column names."""
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    return df


def _annotate_cicids_chunk(chunk: pd.DataFrame, source_name: str) -> pd.DataFrame:
    chunk = clean_cicids_columns(chunk)
    if "Label" not in chunk.columns:
        raise ValueError(f"Expected 'Label' column in {source_name}")
    chunk = chunk.dropna(subset=["Label"])
    chunk["raw_label"] = chunk["Label"].map(normalize_cicids_raw_label)
    chunk["target_multiclass"] = chunk["raw_label"].map(
        lambda x: map_cicids_label(x, "multiclass")
    )
    chunk["target_binary"] = chunk["raw_label"].map(
        lambda x: map_cicids_label(x, "binary")
    )
    return chunk


def iter_cicids_chunks(
    config_path: str | Path = "configs/cicids2017.yaml",
    chunk_size: int | None = None,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield (filename, chunk_df) across CICIDS2017 CSV or Parquet shards without loading all into RAM."""
    cfg = load_yaml_config(config_path)
    raw_dir = resolve_project_path(cfg["dataset"]["raw_dir"])
    effective_chunk = chunk_size or int(cfg["sampling"].get("chunk_size", 100_000))

    csv_files = sorted(raw_dir.glob("*.csv"))
    if csv_files:
        for csv_path in csv_files:
            for chunk in pd.read_csv(
                csv_path,
                chunksize=effective_chunk,
                low_memory=False,
                encoding="latin1",
            ):
                yield csv_path.name, _annotate_cicids_chunk(chunk, csv_path.name)
        return

    parquet_files = sorted(raw_dir.glob("*.parquet"))
    if parquet_files:
        import pyarrow.parquet as pq

        for pq_path in parquet_files:
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=effective_chunk):
                chunk = batch.to_pandas()
                yield pq_path.name, _annotate_cicids_chunk(chunk, pq_path.name)
        return

    raise FileNotFoundError(f"No CICIDS2017 CSV or Parquet files found in {raw_dir}")


def load_cicids_sampled(
    config_path: str | Path = "configs/cicids2017.yaml",
    sample_fraction: float | None = None,
    random_seed: int | None = None,
    min_rare_keep: int | None = None,
) -> pd.DataFrame:
    """Load a stratified-by-chunk sample of CICIDS2017 preserving rare attack classes."""
    cfg = load_yaml_config(config_path)
    frac = sample_fraction if sample_fraction is not None else float(cfg["sampling"]["sample_fraction"])
    seed = random_seed if random_seed is not None else int(cfg["splitting"]["random_seed"])
    rare_threshold = (
        min_rare_keep
        if min_rare_keep is not None
        else int(cfg["sampling"].get("min_samples_per_rare_class", 100))
    )

    sampled_parts: list[pd.DataFrame] = []
    for idx, (_fname, chunk) in enumerate(iter_cicids_chunks(config_path)):
        for cls_name, grp in chunk.groupby("target_multiclass", sort=False):
            if len(grp) <= rare_threshold:
                sampled_parts.append(grp)
            else:
                n_keep = max(min(len(grp), rare_threshold), round(len(grp) * frac))
                if n_keep >= len(grp):
                    sampled_parts.append(grp)
                else:
                    sampled_parts.append(grp.sample(n=n_keep, random_state=seed + idx))

    if not sampled_parts:
        raise RuntimeError("No rows loaded from CICIDS2017 dataset")
    return pd.concat(sampled_parts, ignore_index=True)
