"""Phase 10 tests: SQLite prediction history persistence, filtering, and privacy."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings
from backend.app.db.repository import SQLiteHistoryRepository
from backend.app.main import create_app


def test_sqlite_repository_persists_across_restarts_and_filters(tmp_path: Path) -> None:
    db_file = tmp_path / "nids_test.db"
    db_url = f"sqlite:///{db_file}"

    repo1 = SQLiteHistoryRepository(database_url=db_url)
    repo1.record(
        {
            "model_id": "nsl_kdd_multiclass_improved_knn_ig_weighted",
            "model_name": "Improved KNN (IG-Weighted)",
            "dataset": "nsl_kdd",
            "classification_mode": "multiclass",
            "predicted_class": "DoS",
            "is_attack": True,
            "top_score": 0.92,
            "score_type": "uncalibrated_score",
            "source": "api_single",
            "batch_size": 1,
            "metadata": {"chosen_k": 5, "entropy_bits": 0.0},
        }
    )
    repo1.record(
        {
            "model_id": "cicids2017_multiclass_random_forest",
            "model_name": "Random Forest",
            "dataset": "cicids2017",
            "classification_mode": "multiclass",
            "predicted_class": "Normal Traffic",
            "is_attack": False,
            "top_score": 0.99,
            "score_type": "calibrated_probability",
            "source": "csv_batch:sample.csv",
            "batch_size": 25,
            "metadata": {"normal_count": 25, "attack_count": 0},
        }
    )
    repo1.close()

    # Re-open fresh repository instance against same SQLite DB
    repo2 = SQLiteHistoryRepository(database_url=db_url)
    all_rows = repo2.list_history()
    assert len(all_rows) == 2
    assert all_rows[0]["dataset"] == "cicids2017"  # newest first

    nsl_rows = repo2.list_history(dataset="nsl_kdd")
    assert len(nsl_rows) == 1
    assert nsl_rows[0]["predicted_class"] == "DoS"
    assert nsl_rows[0]["metadata"]["chosen_k"] == 5

    today_utc = datetime.now(UTC).strftime("%Y-%m-%d")
    date_rows = repo2.list_history(date_prefix=today_utc)
    assert len(date_rows) == 2
    assert len(repo2.list_history(date_prefix="1999-01-01")) == 0
    repo2.close()


def test_app_health_reports_sqlite_connected_and_history_endpoint_filters(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'app_history.db'}"
    settings = AppSettings(
        artifacts_dir=str(tmp_path / "empty_artifacts"),
        mlruns_dir=str(tmp_path / "empty_mlruns"),
        database_url=db_url,
        preload_model_ids=[],
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["database_status"] == "sqlite_connected"

        # Invalid date format rejected cleanly by FastAPI query validation
        r_bad_date = client.get("/api/v1/predictions/history?date=not-a-date")
        assert r_bad_date.status_code == 422

        r_ok = client.get("/api/v1/predictions/history")
        assert r_ok.status_code == 200
        assert r_ok.json() == []
