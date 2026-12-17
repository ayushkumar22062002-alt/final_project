"""Reproducible experimental comparison pipeline (KNN variants + Baselines + MLflow)."""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import numpy as np

from nids.config import load_yaml_config, resolve_project_path
from nids.data.loader import load_cicids_sampled, load_nsl_kdd
from nids.evaluation import compute_classification_metrics
from nids.features import InformationGainSelector, PCAReducer
from nids.models.baselines import build_baseline_models
from nids.models.bundle import NIDSModelBundle
from nids.models.knn import (
    AdaptiveKKNN,
    EuclideanKNN,
    FeatureWeightedKNN,
    ImprovedKNN,
    StandardKNN,
)
from nids.preprocessing import (
    NIDSPreprocessor,
    deduplicate_training_data,
    split_cicids2017,
    split_nsl_kdd,
    validate_cicids_features,
    validate_nsl_kdd_features,
)
from nids.tracking import MLflowExperimentLogger

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _build_reference_subset(
    X_mat: np.ndarray,
    y_arr: np.ndarray,
    max_rows: int = 2000,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    if len(X_mat) <= max_rows:
        return X_mat.copy(), y_arr.copy()
    rng = np.random.default_rng(random_seed)
    idx = rng.choice(len(X_mat), size=max_rows, replace=False)
    return X_mat[idx], y_arr[idx]


def _slugify(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
    )


def run_dataset_experiments(
    dataset_key: str,
    target_mode: str = "multiclass",
    use_sample_for_cicids: bool = True,
    sample_fraction: float | None = None,
    save_bundles: bool = True,
) -> dict[str, Any]:
    """Run fair comparative evaluation of all 5 KNN variants and 5 baseline ML models."""
    config_path = f"configs/{dataset_key}.yaml"
    cfg = load_yaml_config(config_path)
    seed = int(cfg["splitting"]["random_seed"])

    if dataset_key == "nsl_kdd":
        train_df, test_df = load_nsl_kdd(config_path)
        schema = validate_nsl_kdd_features(train_df)
        splits = split_nsl_kdd(
            train_df,
            test_df,
            feature_cols=schema.feature_columns,
            target_mode=target_mode,
            validation_size=float(cfg["splitting"]["validation_size"]),
            random_seed=seed,
            stratify=bool(cfg["splitting"]["stratify"]),
        )
        sample_mode = "full"
    elif dataset_key == "cicids2017":
        if not use_sample_for_cicids:
            raise ValueError(
                "Full 2.83M-row CICIDS KNN training requires explicit distributed/ANN mode; "
                "use sampled training or chunked evaluation."
            )
        frac = sample_fraction or float(cfg["sampling"]["sample_fraction"])
        df = load_cicids_sampled(config_path, sample_fraction=frac, random_seed=seed)
        schema = validate_cicids_features(df, drop_duplicate_columns=True)
        splits = split_cicids2017(
            df,
            feature_cols=schema.feature_columns,
            target_mode=target_mode,
            train_size=float(cfg["splitting"]["train_size"]),
            val_size=float(cfg["splitting"]["val_size"]),
            test_size=float(cfg["splitting"]["test_size"]),
            random_seed=seed,
            stratify=bool(cfg["splitting"]["stratify"]),
        )
        sample_mode = f"stratified_sample_{round(frac * 100)}pct"
    else:
        raise ValueError(f"Unknown dataset_key: {dataset_key!r}")

    X_tr, y_tr = splits.X_train, splits.y_train
    n_dups_removed = 0
    if cfg["preprocessing"].get("drop_train_duplicates", True):
        X_tr, y_tr, n_dups_removed = deduplicate_training_data(
            X_tr, y_tr, schema.feature_columns
        )

    # Fit Information Gain strictly on training data
    ig_cfg = cfg["feature_selection"]
    ig_selector = InformationGainSelector(
        top_k=int(ig_cfg["top_k"]),
        n_bins=int(ig_cfg["n_bins"]),
        discretization_strategy=ig_cfg["discretization_strategy"],
        categorical_cols=schema.categorical_columns,
    )
    X_tr_sel = ig_selector.fit_transform(X_tr, y_tr)
    X_val_sel = ig_selector.transform(splits.X_val)
    X_te_sel = ig_selector.transform(splits.X_test)

    sel_cats = [c for c in schema.categorical_columns if c in ig_selector.selected_features_]
    sel_nums = [c for c in schema.numerical_columns if c in ig_selector.selected_features_]

    # Preprocessor for standard pipeline (OneHot + StandardScaler)
    pre = NIDSPreprocessor(
        categorical_cols=sel_cats,
        numerical_cols=sel_nums,
        categorical_encoding=cfg["preprocessing"].get("categorical_encoding", "onehot"),
        scaler_type=cfg["preprocessing"].get("scaler", "standard"),
        imputation_strategy=cfg["preprocessing"].get("imputation_strategy", "median"),
    )
    X_tr_scaled = pre.fit_transform(X_tr_sel)
    X_val_scaled = pre.transform(X_val_sel)
    X_te_scaled = pre.transform(X_te_sel)

    # Fit PCA strictly on scaled training features
    pca = PCAReducer(
        variance_threshold=float(cfg["pca"]["variance_threshold"]),
        n_components=cfg["pca"]["n_components"],
        random_seed=seed,
    )
    X_tr_pca = pca.fit_transform(X_tr_scaled)
    X_val_pca = pca.transform(X_val_scaled)
    X_te_pca = pca.transform(X_te_scaled)

    # Map IG weights onto encoded non-PCA features too for ablation
    ig_raw_map = ig_selector.feature_ig_map_
    scaled_ig_weights = np.array(
        [
            ig_raw_map.get(col, ig_raw_map.get(col.split("_")[0], 0.1))
            if col in ig_raw_map
            else next((ig_raw_map[c] for c in sel_cats if col.startswith(f"{c}_")), 0.1)
            for col in pre.output_feature_names_
        ],
        dtype=np.float64,
    )
    pca_var_weights = pca.explained_variance_ratio_

    y_tr_arr = y_tr.to_numpy().astype(str)
    y_val_arr = splits.y_val.to_numpy().astype(str)
    y_te_arr = splits.y_test.to_numpy().astype(str)
    classes = sorted(set(y_tr_arr.tolist()) | set(y_te_arr.tolist()))

    knn_cfg = cfg["knn"]
    k_fixed = int(knn_cfg["k_fixed"])
    k_min = int(knn_cfg["k_min"])
    k_max = knn_cfg["k_max"]
    k_max_cap = knn_cfg.get("k_max_cap")
    tie_break = knn_cfg.get("adaptive_tie_break", "smallest")
    chunk_size = int(knn_cfg.get("chunk_size", 1024))

    # Candidate model specs: (name, estimator, use_pca, is_calibrated, hyperparams)
    model_specs: list[tuple[str, Any, bool, bool, dict[str, Any]]] = [
        (
            "Standard KNN",
            StandardKNN(n_neighbors=k_fixed, metric="manhattan", chunk_size=chunk_size),
            True,
            False,
            {"k": k_fixed, "metric": "manhattan", "weight_mode": "uniform", "space": "pca"},
        ),
        (
            "Euclidean KNN",
            EuclideanKNN(n_neighbors=k_fixed, chunk_size=chunk_size),
            True,
            False,
            {"k": k_fixed, "metric": "euclidean", "weight_mode": "uniform", "space": "pca"},
        ),
        (
            "Feature-Weighted KNN",
            FeatureWeightedKNN(
                n_neighbors=k_fixed,
                weight_mode="variance",
                feature_weights=pca_var_weights,
                chunk_size=chunk_size,
            ),
            True,
            False,
            {"k": k_fixed, "metric": "weighted_euclidean", "weight_mode": "variance", "space": "pca"},
        ),
        (
            "Adaptive-K KNN",
            AdaptiveKKNN(
                k_min=k_min,
                k_max=k_max,
                k_max_cap=k_max_cap,
                tie_break=tie_break,
                chunk_size=chunk_size,
            ),
            True,
            False,
            {
                "k_min": k_min,
                "k_max_cap": k_max_cap,
                "tie_break": tie_break,
                "metric": "euclidean",
                "space": "pca",
            },
        ),
        (
            "Improved KNN (PCA)",
            ImprovedKNN(
                k_min=k_min,
                k_max=k_max,
                k_max_cap=k_max_cap,
                tie_break=tie_break,
                weight_mode="variance",
                feature_weights=pca_var_weights,
                chunk_size=chunk_size,
            ),
            True,
            False,
            {
                "k_min": k_min,
                "k_max_cap": k_max_cap,
                "tie_break": tie_break,
                "weight_mode": "variance",
                "space": "pca",
            },
        ),
        (
            "Improved KNN (IG-Weighted)",
            ImprovedKNN(
                k_min=k_min,
                k_max=k_max,
                k_max_cap=k_max_cap,
                tie_break=tie_break,
                weight_mode="ig",
                feature_weights=scaled_ig_weights,
                chunk_size=chunk_size,
            ),
            False,
            False,
            {
                "k_min": k_min,
                "k_max_cap": k_max_cap,
                "tie_break": tie_break,
                "weight_mode": "ig",
                "space": "ig_selected_scaled",
            },
        ),
    ]

    svm_mode = "rbf_exact" if len(X_tr_pca) <= 20_000 else "rbf_nystroem"
    for base_name, (base_est, base_params) in build_baseline_models(
        random_seed=seed, svm_mode=svm_mode
    ).items():
        model_specs.append(
            (base_name, base_est, True, True, {**base_params, "space": "pca"})
        )

    tracker = MLflowExperimentLogger(
        experiment_name=f"{cfg['tracking']['experiment_name']}-{target_mode}",
        tracking_uri=cfg["tracking"]["tracking_uri"],
    )

    ref_X_pca, ref_y = _build_reference_subset(X_tr_pca, y_tr_arr, random_seed=seed)
    ref_X_scaled, _ = _build_reference_subset(X_tr_scaled, y_tr_arr, random_seed=seed)

    results: list[dict[str, Any]] = []
    registry_entries: list[dict[str, Any]] = []

    for model_name, estimator, use_pca_space, is_calibrated, hyperparams in model_specs:
        X_train_mat = X_tr_pca if use_pca_space else X_tr_scaled
        X_val_mat = X_val_pca if use_pca_space else X_val_scaled
        X_test_mat = X_te_pca if use_pca_space else X_te_scaled

        logger.info("[%s | %s | %s] Training %s...", dataset_key, target_mode, sample_mode, model_name)
        t0 = time.perf_counter()
        estimator.fit(X_train_mat, y_tr_arr)
        fit_seconds = time.perf_counter() - t0

        # Validation evaluation
        val_preds = np.asarray(estimator.predict(X_val_mat)).astype(str)
        val_proba = (
            np.asarray(estimator.predict_proba(X_val_mat), dtype=np.float64)
            if hasattr(estimator, "predict_proba")
            else None
        )
        val_classes = (
            [str(c) for c in estimator.classes_] if hasattr(estimator, "classes_") else classes
        )
        val_metrics = compute_classification_metrics(
            y_val_arr, val_preds, val_proba, classes=val_classes
        )

        # Locked Test evaluation
        t1 = time.perf_counter()
        test_preds = np.asarray(estimator.predict(X_test_mat)).astype(str)
        test_proba = (
            np.asarray(estimator.predict_proba(X_test_mat), dtype=np.float64)
            if hasattr(estimator, "predict_proba")
            else None
        )
        predict_seconds = time.perf_counter() - t1

        model_id = f"{dataset_key}_{target_mode}_{_slugify(model_name)}"
        bundle_path = resolve_project_path(f"artifacts/models/{model_id}.joblib")
        bundle = NIDSModelBundle(
            model_id=model_id,
            model_name=model_name,
            dataset_name=dataset_key,
            classification_mode=target_mode,
            sample_mode=sample_mode,
            use_pca=use_pca_space,
            is_probability_calibrated=is_calibrated,
            raw_feature_columns=schema.feature_columns,
            classes=val_classes,
            ig_selector=ig_selector,
            preprocessor=pre,
            pca_reducer=pca if use_pca_space else None,
            estimator=estimator,
            reference_X=ref_X_pca if use_pca_space else ref_X_scaled,
            reference_y=ref_y,
        )

        model_size_bytes: int | None = None
        if save_bundles:
            bundle.save(bundle_path)
            model_size_bytes = bundle_path.stat().st_size

        test_metrics = compute_classification_metrics(
            y_te_arr,
            test_preds,
            test_proba,
            classes=val_classes,
            fit_seconds=fit_seconds,
            predict_seconds=predict_seconds,
            model_size_bytes=model_size_bytes,
        )
        bundle.metrics_summary = test_metrics
        if save_bundles:
            bundle.save(bundle_path)

        params_to_log = {
            "dataset": dataset_key,
            "dataset_version": cfg["dataset"]["version"],
            "classification_mode": target_mode,
            "sample_mode": sample_mode,
            "train_rows": len(X_train_mat),
            "val_rows": len(X_val_mat),
            "test_rows": len(X_test_mat),
            "train_duplicates_removed": n_dups_removed,
            "ig_top_k": int(ig_cfg["top_k"]),
            "pca_variance_threshold": float(cfg["pca"]["variance_threshold"]),
            "pca_n_components": pca.n_components_ if use_pca_space else 0,
            "model_name": model_name,
            **hyperparams,
        }
        run_id = tracker.log_experiment_run(
            run_name=f"{model_name} ({dataset_key}/{target_mode})",
            params=params_to_log,
            metrics=test_metrics,
            tags={
                "dataset": dataset_key,
                "mode": target_mode,
                "sample_mode": sample_mode,
                "model": model_name,
            },
            artifact_paths=[bundle_path] if save_bundles else None,
        )

        row_record = {
            "model_id": model_id,
            "model_name": model_name,
            "mlflow_run_id": run_id,
            "use_pca": use_pca_space,
            "is_probability_calibrated": is_calibrated,
            "hyperparameters": hyperparams,
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
            "test_metrics": test_metrics,
        }
        results.append(row_record)
        if save_bundles:
            registry_entries.append(
                {
                    "model_id": model_id,
                    "model_name": model_name,
                    "dataset": dataset_key,
                    "classification_mode": target_mode,
                    "sample_mode": sample_mode,
                    "use_pca": use_pca_space,
                    "is_probability_calibrated": is_calibrated,
                    "bundle_path": f"artifacts/models/{model_id}.joblib",
                    "test_accuracy": test_metrics["accuracy"],
                    "test_macro_f1": test_metrics["macro_f1"],
                    "test_weighted_f1": test_metrics["weighted_f1"],
                    "test_roc_auc_weighted": test_metrics["roc_auc_weighted"],
                    "fit_seconds": test_metrics["fit_seconds"],
                    "predict_seconds": test_metrics["predict_seconds"],
                    "model_size_bytes": test_metrics["model_size_bytes"],
                }
            )

    summary = {
        "dataset": dataset_key,
        "dataset_version": cfg["dataset"]["version"],
        "classification_mode": target_mode,
        "sample_mode": sample_mode,
        "ig_top_k": int(ig_cfg["top_k"]),
        "ig_selected_features": ig_selector.selected_features_,
        "pca_n_components": pca.n_components_,
        "pca_explained_variance_pct": round(
            float(pca.cumulative_variance_ratio_[-1] * 100.0), 4
        ),
        "split_sizes": {
            "train": len(X_tr),
            "val": len(splits.X_val),
            "test": len(splits.X_test),
        },
        "models": results,
    }

    exp_out = resolve_project_path(
        f"artifacts/experiments/{dataset_key}_{target_mode}_results.json"
    )
    exp_out.parent.mkdir(parents=True, exist_ok=True)
    exp_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if save_bundles:
        _update_model_registry(registry_entries)

    return summary


def _update_model_registry(new_entries: list[dict[str, Any]]) -> None:
    registry_path = resolve_project_path("artifacts/models/registry.json")
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, Any]] = {}
    if registry_path.exists():
        for item in json.loads(registry_path.read_text(encoding="utf-8")):
            existing[item["model_id"]] = item
    for entry in new_entries:
        existing[entry["model_id"]] = entry
    registry_path.write_text(json.dumps(list(existing.values()), indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NIDS model comparison experiments.")
    parser.add_argument(
        "--dataset",
        choices=["nsl_kdd", "cicids2017", "all"],
        default="all",
    )
    parser.add_argument(
        "--mode",
        choices=["multiclass", "binary", "all"],
        default="multiclass",
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=None,
        help="Optional override for CICIDS2017 stratified sample fraction.",
    )
    args = parser.parse_args()

    datasets = ["nsl_kdd", "cicids2017"] if args.dataset == "all" else [args.dataset]
    modes = ["multiclass", "binary"] if args.mode == "all" else [args.mode]

    for ds in datasets:
        for mode in modes:
            res = run_dataset_experiments(
                ds, target_mode=mode, sample_fraction=args.sample_fraction
            )
            print(f"\n=== {ds.upper()} ({mode}, {res['sample_mode']}) ===")
            for m in res["models"]:
                tm = m["test_metrics"]
                print(
                    f"  {m['model_name']:28s} | Acc={tm['accuracy']:.4f} | "
                    f"MacroF1={tm['macro_f1']:.4f} | W-F1={tm['weighted_f1']:.4f} | "
                    f"AUC={tm['roc_auc_weighted']} | Fit={tm['fit_seconds']:.2f}s | "
                    f"Pred={tm['predict_seconds']:.2f}s"
                )


if __name__ == "__main__":
    main()
