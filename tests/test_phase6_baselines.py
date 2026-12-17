"""Phase 6 tests: baseline wrappers, metrics evaluation, MLflow logging, and NIDSModelBundle."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nids.evaluation import compute_classification_metrics
from nids.features import InformationGainSelector, PCAReducer
from nids.models.baselines import build_baseline_models
from nids.models.bundle import NIDSModelBundle
from nids.models.knn import ImprovedKNN
from nids.preprocessing import NIDSPreprocessor
from nids.tracking import MLflowExperimentLogger, list_mlflow_runs


def test_baseline_models_fit_and_predict_proba() -> None:
    rng = np.random.default_rng(42)
    X_tr = np.vstack([rng.normal(-2, 0.5, (30, 5)), rng.normal(2, 0.5, (30, 5))])
    y_tr = np.array(["Normal"] * 30 + ["DoS"] * 30)
    X_te = np.array([[-2.0] * 5, [2.0] * 5])

    models = build_baseline_models(random_seed=42, svm_mode="rbf_exact")
    assert set(models.keys()) == {"Decision Tree", "Random Forest", "SVM", "Naive Bayes", "MLP"}

    for name, (est, params) in models.items():
        assert isinstance(params, dict)
        est.fit(X_tr, y_tr)
        preds = est.predict(X_te)
        probs = est.predict_proba(X_te)
        assert list(preds) == ["Normal", "DoS"], f"{name} failed simple separation"
        assert probs.shape == (2, 2)
        assert np.allclose(probs.sum(axis=1), 1.0)


def test_compute_classification_metrics_handles_binary_multiclass_and_missing_class() -> None:
    y_true = np.array(["Normal", "Normal", "DoS", "U2R"])
    y_pred = np.array(["Normal", "DoS", "DoS", "Normal"])
    classes = ["Normal", "DoS", "U2R"]
    proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.4, 0.5, 0.1],
            [0.1, 0.8, 0.1],
            [0.6, 0.2, 0.2],
        ]
    )
    m = compute_classification_metrics(
        y_true,
        y_pred,
        y_proba=proba,
        classes=classes,
        fit_seconds=0.12,
        predict_seconds=0.03,
        model_size_bytes=1024,
    )
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["per_class"]["U2R"]["f1"] == pytest.approx(0.0)
    assert m["roc_auc_macro"] is not None
    assert len(m["confusion_matrix"]) == 3

    # Missing class in y_true -> ROC-AUC safely None with explanation note
    m_missing = compute_classification_metrics(
        np.array(["Normal", "DoS"]),
        np.array(["Normal", "DoS"]),
        y_proba=proba[:2],
        classes=classes,
    )
    assert m_missing["roc_auc_macro"] is None
    assert m_missing["roc_auc_note"] is not None


def test_mlflow_logger_and_bundle_persistence_and_explainability(tmp_path) -> None:
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "f1": np.concatenate([rng.normal(0, 0.2, 20), rng.normal(5, 0.2, 20)]),
            "f2": rng.normal(0, 1.0, 40),
            "cat": ["tcp"] * 20 + ["udp"] * 20,
        }
    )
    y = pd.Series(["Normal"] * 20 + ["DoS"] * 20)

    ig = InformationGainSelector(top_k=3, n_bins=4, categorical_cols=["cat"]).fit(df, y)
    X_sel = ig.transform(df)
    pre = NIDSPreprocessor(categorical_cols=["cat"], numerical_cols=["f1", "f2"]).fit(X_sel)
    X_scaled = pre.transform(X_sel)
    pca = PCAReducer(variance_threshold=0.95).fit(X_scaled)
    X_pca = pca.transform(X_scaled)

    knn = ImprovedKNN(k_min=3, k_max_cap=7, weight_mode="variance", feature_weights=pca.explained_variance_ratio_)
    knn.fit(X_pca, y.to_numpy())

    bundle = NIDSModelBundle(
        model_id="test_bundle",
        model_name="Improved KNN",
        dataset_name="nsl_kdd",
        classification_mode="binary",
        sample_mode="full",
        use_pca=True,
        is_probability_calibrated=False,
        raw_feature_columns=["f1", "f2", "cat"],
        classes=["DoS", "Normal"],
        ig_selector=ig,
        preprocessor=pre,
        pca_reducer=pca,
        estimator=knn,
    )
    bundle_file = bundle.save(tmp_path / "bundle.joblib")
    loaded = NIDSModelBundle.load(bundle_file)

    ev = loaded.explain_single(df.iloc[[0]], max_neighbors=3)
    assert ev["predicted_class"] == "Normal"
    assert ev["score_type"] == "uncalibrated_score"
    assert len(ev["nearest_training_examples"]) == 3
    assert len(ev["top_ig_feature_evidence"]) == 3

    tracking_dir = tmp_path / "mlruns"
    logger = MLflowExperimentLogger("test-exp", tracking_uri=tracking_dir)
    metrics = compute_classification_metrics(
        y.to_numpy(), loaded.predict(df)[0], loaded.predict(df)[1], classes=["DoS", "Normal"]
    )
    run_id = logger.log_experiment_run(
        run_name="test-run",
        params={"model": "Improved KNN", "k_min": 3},
        metrics=metrics,
        tags={"dataset": "synthetic"},
        artifact_paths=[bundle_file],
    )
    runs = list_mlflow_runs(tracking_uri=tracking_dir)
    assert any(r["run_id"] == run_id for r in runs)
