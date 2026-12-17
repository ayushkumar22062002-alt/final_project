"""Tests for the Streamlit frontend and API client."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from frontend.api_client import NIDSApiClient


def test_nids_api_client_error_handling() -> None:
    mock_resp = MagicMock()
    mock_resp.ok = False
    mock_resp.status_code = 422
    mock_resp.json.return_value = {"detail": "Missing required feature"}

    with patch("frontend.api_client.requests.get", return_value=mock_resp):
        client = NIDSApiClient("http://localhost:8000")
        try:
            client.health()
            raise AssertionError("Expected RuntimeError")
        except RuntimeError as exc:
            assert "Missing required feature" in str(exc)


def test_streamlit_app_renders_five_tabs_without_errors() -> None:
    fake_client = MagicMock(spec=NIDSApiClient)
    fake_client.base_url = "http://localhost:8000"
    fake_client.health.return_value = {
        "status": "ok",
        "registered_models": 44,
        "loaded_models": 4,
        "database_status": "sqlite_connected",
    }
    fake_client.get_overview.return_value = {
        "datasets": {
            "nsl_kdd": {
                "total_rows": 148517,
                "normal_count": 77054,
                "attack_count": 71463,
                "test_multiclass_distribution": {"Normal": 9711, "DoS": 7458},
            }
        },
        "prediction_telemetry": {
            "total_analyzed_connections": 0,
            "detected_attack_count": 0,
            "normal_traffic_count": 0,
            "attack_detection_rate": 0.0,
        },
    }
    fake_client.get_history.return_value = []
    fake_client.get_attacks.return_value = {
        "available": True,
        "unseen_test_subtypes": ["apache2"],
        "test_subtypes": {"normal": 9711, "neptune": 4657},
    }
    fake_client.list_models.return_value = [
        {
            "model_id": "nsl_kdd_multiclass_improved_knn_ig_weighted",
            "model_name": "Improved KNN (IG-Weighted)",
            "dataset": "nsl_kdd",
            "classification_mode": "multiclass",
            "test_accuracy": 0.763,
        }
    ]
    fake_client.get_model_schema.return_value = {
        "model_id": "nsl_kdd_multiclass_improved_knn_ig_weighted",
        "required_features": ["duration", "protocol_type", "src_bytes"],
        "categorical_features": ["protocol_type"],
        "numerical_features": ["duration", "src_bytes"],
    }
    fake_client.get_demo_samples.return_value = [
        {
            "ground_truth": "Normal",
            "raw_label": "normal",
            "features": {"duration": 0, "protocol_type": "tcp", "src_bytes": 215},
        }
    ]
    fake_client.get_performance.return_value = {
        "available": True,
        "sample_mode": "full",
        "ig_top_k": 23,
        "pca_n_components": 13,
        "pca_explained_variance_pct": 95.08,
        "models": [
            {
                "model_name": "Improved KNN (IG-Weighted)",
                "test_metrics": {
                    "accuracy": 0.763,
                    "macro_f1": 0.511,
                    "weighted_f1": 0.7257,
                    "roc_auc_weighted": 0.8202,
                    "fit_seconds": 0.08,
                    "predict_seconds": 19.93,
                    "labels": ["Normal", "DoS"],
                    "confusion_matrix": [[9000, 711], [1000, 6458]],
                    "per_class": {
                        "Normal": {"precision": 0.9, "recall": 0.93, "f1": 0.91, "support": 9711},
                        "DoS": {"precision": 0.9, "recall": 0.87, "f1": 0.88, "support": 7458},
                    },
                },
            }
        ],
        "paper_reported_reference": {
            "reported_headline_multiclass": {"accuracy": 0.937, "f1_score": 0.924, "auc": 0.962},
            "reported_pca": {"nsl_kdd_components": 12, "nsl_kdd_cumulative_variance_pct": 95.57},
        },
    }
    fake_client.get_feature_importance.return_value = {
        "information_gain": {"rankings": [{"feature": "service", "information_gain": 0.65}]},
        "pca_ordinal": {"components": [{"component": "PC1", "cumulative_variance_pct": 33.07}]},
    }

    app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    with patch("frontend.api_client.NIDSApiClient", return_value=fake_client):
        at = AppTest.from_file(app_path).run(timeout=45)
        assert not at.exception
        assert len(at.tabs) == 5
