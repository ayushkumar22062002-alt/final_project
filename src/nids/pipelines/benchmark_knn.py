"""Quick validation-set benchmark for all 5 custom KNN models on NSL-KDD."""

from __future__ import annotations

import json
import time

from sklearn.metrics import accuracy_score, f1_score

from nids.config import load_yaml_config
from nids.data.loader import load_nsl_kdd
from nids.features import InformationGainSelector, PCAReducer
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
    split_nsl_kdd,
    validate_nsl_kdd_features,
)


def main() -> None:
    cfg = load_yaml_config("configs/nsl_kdd.yaml")
    train_df, test_df = load_nsl_kdd()
    schema = validate_nsl_kdd_features(train_df)
    splits = split_nsl_kdd(
        train_df,
        test_df,
        feature_cols=schema.feature_columns,
        target_mode="multiclass",
        validation_size=float(cfg["splitting"]["validation_size"]),
        random_seed=int(cfg["splitting"]["random_seed"]),
    )
    X_tr, y_tr, _ = deduplicate_training_data(
        splits.X_train, splits.y_train, schema.feature_columns
    )

    ig = InformationGainSelector(
        top_k=int(cfg["feature_selection"]["top_k"]),
        n_bins=int(cfg["feature_selection"]["n_bins"]),
        categorical_cols=schema.categorical_columns,
    )
    X_tr_sel = ig.fit_transform(X_tr, y_tr)
    X_val_sel = ig.transform(splits.X_val)

    sel_cats = [c for c in schema.categorical_columns if c in ig.selected_features_]
    sel_nums = [c for c in schema.numerical_columns if c in ig.selected_features_]
    pre = NIDSPreprocessor(
        categorical_cols=sel_cats,
        numerical_cols=sel_nums,
        categorical_encoding="onehot",
        scaler_type="standard",
    )
    X_tr_scaled = pre.fit_transform(X_tr_sel)
    X_val_scaled = pre.transform(X_val_sel)

    pca = PCAReducer(variance_threshold=float(cfg["pca"]["variance_threshold"]))
    X_tr_pca = pca.fit_transform(X_tr_scaled)
    X_val_pca = pca.transform(X_val_scaled)

    # PCA-space weights: explained variance ratio (natural importance of orthogonal PCs)
    pca_var_weights = pca.explained_variance_ratio_

    models = {
        "StandardKNN (Manhattan, K=5)": StandardKNN(n_neighbors=5, metric="manhattan", chunk_size=2048),
        "EuclideanKNN (K=5)": EuclideanKNN(n_neighbors=5, chunk_size=2048),
        "FeatureWeightedKNN (PCA variance weights, K=5)": FeatureWeightedKNN(
            n_neighbors=5, weight_mode="variance", feature_weights=pca_var_weights, chunk_size=2048
        ),
        "AdaptiveKKNN (Entropy K in [3,51])": AdaptiveKKNN(
            k_min=3, k_max_cap=51, tie_break="smallest", chunk_size=2048
        ),
        "ImprovedKNN (Weighted + Adaptive Entropy K)": ImprovedKNN(
            k_min=3,
            k_max_cap=51,
            tie_break="smallest",
            weight_mode="variance",
            feature_weights=pca_var_weights,
            chunk_size=2048,
        ),
    }

    results = []
    y_tr_arr = y_tr.to_numpy()
    y_val_arr = splits.y_val.to_numpy()
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_tr_pca, y_tr_arr)
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds = model.predict(X_val_pca)
        pred_s = time.perf_counter() - t1

        results.append(
            {
                "model": name,
                "val_accuracy": round(float(accuracy_score(y_val_arr, preds)), 4),
                "val_macro_f1": round(float(f1_score(y_val_arr, preds, average="macro")), 4),
                "val_weighted_f1": round(float(f1_score(y_val_arr, preds, average="weighted")), 4),
                "fit_seconds": round(fit_s, 3),
                "predict_seconds": round(pred_s, 3),
            }
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
