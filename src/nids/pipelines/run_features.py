"""CLI pipeline for Phase 4: Information Gain selection & PCA dimensionality reduction."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from nids.config import load_yaml_config, resolve_project_path
from nids.data.loader import load_cicids_sampled, load_nsl_kdd
from nids.data.schemas import PAPER_TOP_23_FEATURES
from nids.features import InformationGainSelector, PCAReducer
from nids.features.plots import plot_information_gain, plot_pca_variance
from nids.preprocessing import (
    NIDSPreprocessor,
    deduplicate_training_data,
    split_cicids2017,
    split_nsl_kdd,
    validate_cicids_features,
    validate_nsl_kdd_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def run_nsl_kdd_feature_pipeline(
    config_path: str | Path = "configs/nsl_kdd.yaml",
) -> dict[str, Any]:
    """Run train-only IG selection and PCA on NSL-KDD (evaluating both ordinal & onehot modes)."""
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

    X_tr, y_tr = splits.X_train, splits.y_train
    if cfg["preprocessing"].get("drop_train_duplicates", True):
        X_tr, y_tr, _ = deduplicate_training_data(X_tr, y_tr, schema.feature_columns)

    ig_cfg = cfg["feature_selection"]
    ig_selector = InformationGainSelector(
        top_k=int(ig_cfg["top_k"]),
        n_bins=int(ig_cfg["n_bins"]),
        discretization_strategy=ig_cfg["discretization_strategy"],
        categorical_cols=schema.categorical_columns,
    )
    X_tr_sel = ig_selector.fit_transform(X_tr, y_tr)

    ig_selector.save_rankings(resolve_project_path("artifacts/features/nsl_kdd_ig_rankings.json"))
    ig_selector.save(resolve_project_path("artifacts/features/nsl_kdd_ig_selector.joblib"))
    plot_information_gain(
        ig_selector,
        resolve_project_path("artifacts/plots/nsl_kdd_information_gain.png"),
        title="NSL-KDD Top Information Gain Features (Train Only)",
        max_features=int(ig_cfg["top_k"]),
    )

    selected_cats = [c for c in schema.categorical_columns if c in ig_selector.selected_features_]
    selected_nums = [c for c in schema.numerical_columns if c in ig_selector.selected_features_]

    pca_results: dict[str, Any] = {}
    for enc_mode in ("onehot", "ordinal"):
        pre = NIDSPreprocessor(
            categorical_cols=selected_cats,
            numerical_cols=selected_nums,
            categorical_encoding=enc_mode,
            scaler_type=cfg["preprocessing"]["scaler"],
        )
        X_tr_scaled = pre.fit_transform(X_tr_sel)

        pca = PCAReducer(
            variance_threshold=float(cfg["pca"]["variance_threshold"]),
            n_components=cfg["pca"]["n_components"],
            random_seed=int(cfg["splitting"]["random_seed"]),
        )
        pca.fit(X_tr_scaled)
        pca.save_summary(
            resolve_project_path(f"artifacts/features/nsl_kdd_pca_{enc_mode}.json")
        )
        pca.save(resolve_project_path(f"artifacts/features/nsl_kdd_pca_{enc_mode}.joblib"))
        pre.save(resolve_project_path(f"artifacts/preprocessors/nsl_kdd_selected_{enc_mode}.joblib"))
        plot_pca_variance(
            pca,
            resolve_project_path(f"artifacts/plots/nsl_kdd_pca_variance_{enc_mode}.png"),
            title=f"NSL-KDD PCA Variance ({enc_mode} encoding, 23 IG features)",
        )
        pca_results[enc_mode] = {
            "input_dim_after_encoding": int(X_tr_scaled.shape[1]),
            "n_components": pca.n_components_,
            "total_explained_variance_pct": round(
                float(pca.cumulative_variance_ratio_[-1] * 100.0), 4
            ),
        }

    overlap = sorted(set(ig_selector.selected_features_) & set(PAPER_TOP_23_FEATURES))
    summary = {
        "dataset": "NSL-KDD",
        "top_k": int(ig_cfg["top_k"]),
        "selected_features": ig_selector.selected_features_,
        "overlap_with_paper_top_23_count": len(overlap),
        "features_in_ours_not_paper": sorted(
            set(ig_selector.selected_features_) - set(PAPER_TOP_23_FEATURES)
        ),
        "features_in_paper_not_ours": sorted(
            set(PAPER_TOP_23_FEATURES) - set(ig_selector.selected_features_)
        ),
        "pca_investigation": pca_results,
    }
    resolve_project_path("artifacts/features/nsl_kdd_feature_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run_cicids_feature_pipeline(
    config_path: str | Path = "configs/cicids2017.yaml",
) -> dict[str, Any]:
    """Run train-only IG selection and PCA on sampled CICIDS2017."""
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
    X_tr, y_tr = splits.X_train, splits.y_train
    if cfg["preprocessing"].get("drop_train_duplicates", True):
        X_tr, y_tr, _ = deduplicate_training_data(X_tr, y_tr, schema.feature_columns)

    ig_cfg = cfg["feature_selection"]
    ig_selector = InformationGainSelector(
        top_k=int(ig_cfg["top_k"]),
        n_bins=int(ig_cfg["n_bins"]),
        discretization_strategy=ig_cfg["discretization_strategy"],
        categorical_cols=schema.categorical_columns,
    )
    X_tr_sel = ig_selector.fit_transform(X_tr, y_tr)
    ig_selector.save_rankings(resolve_project_path("artifacts/features/cicids2017_ig_rankings.json"))
    ig_selector.save(resolve_project_path("artifacts/features/cicids2017_ig_selector.joblib"))
    plot_information_gain(
        ig_selector,
        resolve_project_path("artifacts/plots/cicids2017_information_gain.png"),
        title="CICIDS2017 Top Information Gain Features (Sampled Train)",
        max_features=int(ig_cfg["top_k"]),
    )

    selected_cats = [c for c in schema.categorical_columns if c in ig_selector.selected_features_]
    selected_nums = [c for c in schema.numerical_columns if c in ig_selector.selected_features_]
    pre = NIDSPreprocessor(
        categorical_cols=selected_cats,
        numerical_cols=selected_nums,
        scaler_type=cfg["preprocessing"]["scaler"],
        imputation_strategy=cfg["preprocessing"].get("imputation_strategy", "median"),
    )
    X_tr_scaled = pre.fit_transform(X_tr_sel)
    pre.save(resolve_project_path("artifacts/preprocessors/cicids2017_selected.joblib"))

    pca = PCAReducer(
        variance_threshold=float(cfg["pca"]["variance_threshold"]),
        n_components=cfg["pca"]["n_components"],
        random_seed=int(cfg["splitting"]["random_seed"]),
    )
    pca.fit(X_tr_scaled)
    pca.save_summary(resolve_project_path("artifacts/features/cicids2017_pca.json"))
    pca.save(resolve_project_path("artifacts/features/cicids2017_pca.joblib"))
    plot_pca_variance(
        pca,
        resolve_project_path("artifacts/plots/cicids2017_pca_variance.png"),
        title="CICIDS2017 PCA Variance (25 IG features, Sampled)",
    )

    summary = {
        "dataset": "CICIDS2017 (Stratified Sample)",
        "top_k": int(ig_cfg["top_k"]),
        "selected_features": ig_selector.selected_features_,
        "n_components": pca.n_components_,
        "total_explained_variance_pct": round(
            float(pca.cumulative_variance_ratio_[-1] * 100.0), 4
        ),
    }
    resolve_project_path("artifacts/features/cicids2017_feature_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    nsl_summary = run_nsl_kdd_feature_pipeline()
    print("=== NSL-KDD FEATURE SELECTION & PCA ===")
    print(json.dumps(nsl_summary, indent=2))

    cicids_summary = run_cicids_feature_pipeline()
    print("=== CICIDS2017 FEATURE SELECTION & PCA (SAMPLED) ===")
    print(json.dumps(cicids_summary, indent=2))


if __name__ == "__main__":
    main()
