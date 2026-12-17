"""SQLite repository for recording and querying NIDS prediction history."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import create_engine, desc, func
from sqlalchemy.orm import sessionmaker

from backend.app.db.models import Base, PredictionHistoryRecord
from nids.config import resolve_project_path


def _normalize_sqlite_url(database_url: str) -> str:
    if database_url.startswith("sqlite:///"):
        raw_path = database_url.removeprefix("sqlite:///")
        if raw_path != ":memory:":
            resolved = resolve_project_path(raw_path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{resolved}"
    return database_url


class SQLiteHistoryRepository:
    """Thread-safe SQLAlchemy repository backing prediction history."""

    def __init__(self, database_url: str = "sqlite:///./data/nids_history.db") -> None:
        self.database_url = _normalize_sqlite_url(database_url)
        connect_args = {"check_same_thread": False} if self.database_url.startswith("sqlite") else {}
        self.engine = create_engine(self.database_url, connect_args=connect_args)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        Base.metadata.create_all(self.engine)

    def record(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Persist prediction metadata without storing raw network payloads."""
        metadata = entry.get("metadata")
        meta_str = json.dumps(metadata) if metadata is not None else None
        now_utc = datetime.now(UTC)

        with self.SessionLocal() as session:
            row = PredictionHistoryRecord(
                timestamp=now_utc,
                model_id=str(entry["model_id"]),
                model_name=str(entry["model_name"]),
                dataset=str(entry["dataset"]),
                classification_mode=str(entry["classification_mode"]),
                predicted_class=str(entry["predicted_class"]),
                is_attack=bool(entry["is_attack"]),
                top_score=entry.get("top_score"),
                score_type=entry.get("score_type"),
                source=str(entry.get("source", "api")),
                batch_size=int(entry.get("batch_size", 1)),
                metadata_json=meta_str,
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return self._to_dict(row)

    def list_history(
        self,
        dataset: str | None = None,
        model_id: str | None = None,
        predicted_class: str | None = None,
        date_prefix: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query persisted prediction events newest-first with optional filters."""
        with self.SessionLocal() as session:
            stmt = session.query(PredictionHistoryRecord)
            if dataset:
                stmt = stmt.filter(PredictionHistoryRecord.dataset == dataset)
            if model_id:
                stmt = stmt.filter(PredictionHistoryRecord.model_id == model_id)
            if predicted_class:
                stmt = stmt.filter(PredictionHistoryRecord.predicted_class == predicted_class)
            if date_prefix:
                stmt = stmt.filter(
                    func.strftime("%Y-%m-%d", PredictionHistoryRecord.timestamp) == date_prefix
                )
            rows = (
                stmt.order_by(desc(PredictionHistoryRecord.id))
                .limit(limit)
                .all()
            )
            return [self._to_dict(r) for r in rows]

    def close(self) -> None:
        self.engine.dispose()

    @staticmethod
    def _to_dict(row: PredictionHistoryRecord) -> dict[str, Any]:
        ts = row.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        return {
            "id": row.id,
            "timestamp": ts.isoformat(),
            "model_id": row.model_id,
            "model_name": row.model_name,
            "dataset": row.dataset,
            "classification_mode": row.classification_mode,
            "predicted_class": row.predicted_class,
            "is_attack": row.is_attack,
            "top_score": row.top_score,
            "score_type": row.score_type,
            "source": row.source,
            "batch_size": row.batch_size,
            "metadata": json.loads(row.metadata_json) if row.metadata_json else None,
        }
