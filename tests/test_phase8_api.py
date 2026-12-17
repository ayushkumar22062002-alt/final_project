"""Phase 8 tests: FastAPI endpoints, Pydantic validation, allowlist security, and CSV batch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings
from backend.app.core.model_registry import AllowlistedModelRegistry
from backend.app.main import create_app
from nids.data.schemas import NSL_KDD_FEATURE_NAMES
from nids.features import InformationGainSelector, PCAReducer
from nids.models.bundle import NIDSModelBundle
from nids.models.knn import ImprovedKNN
from nids.preprocessing import NIDSPreprocessor


@pytest.fixture()
def api_client(tmp_path: Path):
    """Create an isolated FastAPI TestClient with a real trained NIDSModelBundle."""
    artifacts_dir = tmp_path / "artifacts"
    models_dir = artifacts_dir / "models"
    eda_dir = artifacts_dir / "eda"
    exp_dir = artifacts_dir / "experiments"
    feat_dir = artifacts_dir / "features"
    mlruns_dir = tmp_path / "mlruns"
    for d in (models_dir, eda_dir, exp_dir, feat_dir, mlruns_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    n = 40
    data: dict[str, object] = {}
    for col in NSL_KDD_FEATURE_NAMES:
        if col == "protocol_type":
            data[col] = ["tcp"] * 20 + ["udp"] * 20
        elif col == "service":
            data[col] = ["http"] * 20 + ["private"] * 20
        elif col == "flag":
            data[col] = ["SF"] * 20 + ["S0"] * 20
        elif col == "src_bytes":
            data[col] = np.concatenate([rng.normal(200, 10, 20), rng.normal(5000, 50, 20)])
        else:
            data[col] = rng.normal(0, 1, n)

    df = pd.DataFrame(data)
    y = pd.Series(["Normal"] * 20 + ["DoS"] * 20)

    ig = InformationGainSelector(
        top_k=10, n_bins=4, categorical_cols=["protocol_type", "service", "flag"]
    ).fit(df, y)
    X_sel = ig.transform(df)
    cats = [c for c in ["protocol_type", "service", "flag"] if c in ig.selected_features_]
    nums = [c for c in ig.selected_features_ if c not in cats]
    pre = NIDSPreprocessor(categorical_cols=cats, numerical_cols=nums).fit(X_sel)
    X_scaled = pre.transform(X_sel)
    pca = PCAReducer(variance_threshold=0.95).fit(X_scaled)
    X_pca = pca.transform(X_scaled)

    knn = ImprovedKNN(
        k_min=3, k_max_cap=7, weight_mode="variance", feature_weights=pca.explained_variance_ratio_
    ).fit(X_pca, y.to_numpy())

    model_id = "nsl_kdd_multiclass_improved_knn_test"
    bundle_path = models_dir / f"{model_id}.joblib"
    bundle = NIDSModelBundle(
        model_id=model_id,
        model_name="Improved KNN (Test)",
        dataset_name="nsl_kdd",
        classification_mode="multiclass",
        sample_mode="full",
        use_pca=True,
        is_probability_calibrated=False,
        raw_feature_columns=list(NSL_KDD_FEATURE_NAMES),
        classes=["DoS", "Normal"],
        ig_selector=ig,
        preprocessor=pre,
        pca_reducer=pca,
        estimator=knn,
    )
    bundle.save(bundle_path)

    registry_entries = [
        {
            "model_id": model_id,
            "model_name": "Improved KNN (Test)",
            "dataset": "nsl_kdd",
            "classification_mode": "multiclass",
            "sample_mode": "full",
            "use_pca": True,
            "is_probability_calibrated": False,
            "bundle_path": str(bundle_path),
            "test_accuracy": 0.95,
            "test_macro_f1": 0.94,
            "test_weighted_f1": 0.95,
            "test_roc_auc_weighted": 0.97,
            "fit_seconds": 0.02,
            "predict_seconds": 0.05,
            "model_size_bytes": bundle_path.stat().st_size,
        }
    ]
    (models_dir / "registry.json").write_text(
        json.dumps(registry_entries), encoding="utf-8"
    )
    (eda_dir / "nsl_kdd_eda.json").write_text(
        json.dumps(
            {
                "combined_rows": 40,
                "feature_count": 41,
                "train": {
                    "n_rows": 30,
                    "binary_distribution": {"Normal": 15, "Attack": 15},
                    "multiclass_distribution": {"Normal": 15, "DoS": 15},
                    "raw_attack_subtypes": {"normal": 15, "neptune": 15},
                },
                "test": {
                    "n_rows": 10,
                    "binary_distribution": {"Normal": 5, "Attack": 5},
                    "multiclass_distribution": {"Normal": 5, "DoS": 5},
                    "raw_attack_subtypes": {"normal": 5, "neptune": 5},
                },
                "unseen_test_attack_subtypes": [],
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "nsl_kdd_multiclass_results.json").write_text(
        json.dumps(
            {
                "dataset": "nsl_kdd",
                "classification_mode": "multiclass",
                "sample_mode": "full",
                "models": [{"model_name": "Improved KNN (Test)", "test_metrics": {"accuracy": 0.95}}],
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "comparison_summary.json").write_text(
        json.dumps({"paper_reported_reference": {"accuracy": 0.937}, "observed_experiments": {}}),
        encoding="utf-8",
    )
    (feat_dir / "nsl_kdd_ig_rankings.json").write_text(
        json.dumps({"top_k": 10, "selected_features": ig.selected_features_, "rankings": []}),
        encoding="utf-8",
    )

    settings = AppSettings(
        artifacts_dir=str(artifacts_dir),
        mlruns_dir=str(mlruns_dir),
        database_url=f"sqlite:///{tmp_path / 'test_api.db'}",
        preload_model_ids=[model_id],
        max_upload_mb=1,
        max_batch_rows=100,
    )
    app = create_app(settings=settings)
    sample_normal = {col: df.iloc[0][col] for col in NSL_KDD_FEATURE_NAMES}
    sample_dos = {col: df.iloc[-1][col] for col in NSL_KDD_FEATURE_NAMES}
    with TestClient(app) as client:
        yield client, model_id, sample_normal, sample_dos, df


def test_registry_rejects_out_of_root_bundle_path(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    outside_file = tmp_path / "evil.joblib"
    outside_file.write_bytes(b"fake")
    reg_file = models_dir / "registry.json"
    reg_file.write_text(
        json.dumps([{"model_id": "evil", "bundle_path": str(outside_file)}]),
        encoding="utf-8",
    )
    registry = AllowlistedModelRegistry(reg_file)
    registry.initialize()
    assert registry.registered_count == 0
    with pytest.raises(KeyError):
        registry.get_bundle("evil")


def test_health_models_and_analytics_endpoints(api_client) -> None:
    client, model_id, _, _, _ = api_client

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["docs_url"] == "/docs"

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["loaded_models"] == 1

    r_models = client.get("/api/v1/models")
    assert r_models.status_code == 200
    assert r_models.json()[0]["model_id"] == model_id

    r_schema = client.get(f"/api/v1/models/{model_id}/schema")
    assert r_schema.status_code == 200
    assert len(r_schema.json()["required_features"]) == 41

    assert client.get("/api/v1/analytics/overview").status_code == 200
    assert client.get("/api/v1/analytics/attacks?dataset=nsl_kdd").status_code == 200
    assert client.get("/api/v1/analytics/performance?dataset=nsl_kdd").status_code == 200
    assert client.get("/api/v1/features/importance?dataset=nsl_kdd").status_code == 200
    assert client.get("/api/v1/experiments").status_code == 200


def test_single_prediction_validation_and_history(api_client) -> None:
    client, model_id, sample_normal, sample_dos, _ = api_client

    r_pred = client.post(
        "/api/v1/predict",
        json={"model_id": model_id, "features": {k: (v.item() if hasattr(v, "item") else v) for k, v in sample_normal.items()}},
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["predicted_class"] == "Normal"
    assert body["is_attack"] is False
    assert body["score_type"] == "uncalibrated_score"
    assert len(body["nearest_training_examples"]) >= 1

    r_dos = client.post(
        "/api/v1/predict",
        json={"model_id": model_id, "features": {k: (v.item() if hasattr(v, "item") else v) for k, v in sample_dos.items()}},
    )
    assert r_dos.status_code == 200
    assert r_dos.json()["predicted_class"] == "DoS"
    assert r_dos.json()["is_attack"] is True

    # Missing required feature -> 422
    r_bad = client.post(
        "/api/v1/predict",
        json={"model_id": model_id, "features": {"duration": 0}},
    )
    assert r_bad.status_code == 422

    # Unknown / arbitrary model_id -> 404
    r_404 = client.post(
        "/api/v1/predict",
        json={"model_id": "/etc/passwd", "features": {"duration": 0}},
    )
    assert r_404.status_code == 404

    r_hist = client.get("/api/v1/predictions/history")
    assert r_hist.status_code == 200
    assert len(r_hist.json()) == 2


def test_batch_csv_prediction_and_upload_security(api_client) -> None:
    client, model_id, _, _, df = api_client

    csv_bytes = df.iloc[:10].to_csv(index=False).encode("utf-8")
    r_batch = client.post(
        "/api/v1/predict/batch",
        data={"model_id": model_id},
        files={"file": ("traffic.csv", csv_bytes, "text/csv")},
    )
    assert r_batch.status_code == 200
    res = r_batch.json()
    assert res["total_rows"] == 10
    assert res["normal_count"] == 10
    assert res["attack_count"] == 0

    # Non-CSV extension rejected -> 400
    r_ext = client.post(
        "/api/v1/predict/batch",
        data={"model_id": model_id},
        files={"file": ("malware.exe", b"abc", "application/octet-stream")},
    )
    assert r_ext.status_code == 400

    # Missing columns CSV rejected -> 422
    r_cols = client.post(
        "/api/v1/predict/batch",
        data={"model_id": model_id},
        files={"file": ("bad.csv", b"col1,col2\n1,2\n", "text/csv")},
    )
    assert r_cols.status_code == 422
