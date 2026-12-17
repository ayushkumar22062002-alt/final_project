"""Inference, batch CSV validation, and explainability service."""

from __future__ import annotations

import io
import logging
import time
from collections import Counter
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from backend.app.core.model_registry import AllowlistedModelRegistry
from nids.data.loader import clean_cicids_columns
from nids.data.schemas import NSL_KDD_CATEGORICAL_FEATURES
from nids.models.bundle import NIDSModelBundle

logger = logging.getLogger(__name__)

NORMAL_CLASS_NAMES = {"Normal", "Normal Traffic", "BENIGN"}


def is_attack_label(label: str) -> bool:
    return label not in NORMAL_CLASS_NAMES


class InMemoryHistoryStore:
    """Thread-safe fallback history store until Phase 10 wires SQLite persistence."""

    def __init__(self, max_entries: int = 5000) -> None:
        self._items: list[dict[str, Any]] = []
        self._next_id: int = 1
        self._max_entries = max_entries

    def record(self, entry: dict[str, Any]) -> dict[str, Any]:
        row = {
            "id": self._next_id,
            "timestamp": datetime.now(UTC).isoformat(),
            **entry,
        }
        self._next_id += 1
        self._items.insert(0, row)
        if len(self._items) > self._max_entries:
            self._items = self._items[: self._max_entries]
        return row

    def list_history(
        self,
        dataset: str | None = None,
        model_id: str | None = None,
        predicted_class: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        out = self._items
        if dataset:
            out = [r for r in out if r.get("dataset") == dataset]
        if model_id:
            out = [r for r in out if r.get("model_id") == model_id]
        if predicted_class:
            out = [r for r in out if r.get("predicted_class") == predicted_class]
        return out[:limit]


class InferenceService:
    """Handles validated single-sample and CSV batch traffic predictions."""

    def __init__(
        self,
        registry: AllowlistedModelRegistry,
        history_store: Any,
        max_batch_rows: int = 50_000,
    ) -> None:
        self.registry = registry
        self.history_store = history_store
        self.max_batch_rows = max_batch_rows

    def get_model_schema(self, model_id: str) -> dict[str, Any]:
        bundle = self.registry.get_bundle(model_id)
        if bundle.dataset_name == "nsl_kdd":
            cats = [c for c in NSL_KDD_CATEGORICAL_FEATURES if c in bundle.raw_feature_columns]
        else:
            cats = []
        nums = [c for c in bundle.raw_feature_columns if c not in cats]
        return {
            "model_id": bundle.model_id,
            "dataset": bundle.dataset_name,
            "classification_mode": bundle.classification_mode,
            "classes": bundle.classes,
            "required_features": bundle.raw_feature_columns,
            "categorical_features": cats,
            "numerical_features": nums,
        }

    def _validate_and_frame_single(
        self, bundle: NIDSModelBundle, features: dict[str, Any]
    ) -> pd.DataFrame:
        cleaned = {str(k).strip(): v for k, v in features.items()}
        missing = [col for col in bundle.raw_feature_columns if col not in cleaned]
        if missing:
            raise ValueError(f"Missing required feature(s): {missing[:10]}")
        row = {col: cleaned[col] for col in bundle.raw_feature_columns}
        df = pd.DataFrame([row])
        cats = set(NSL_KDD_CATEGORICAL_FEATURES) if bundle.dataset_name == "nsl_kdd" else set()
        for col in bundle.raw_feature_columns:
            if col not in cats:
                df[col] = pd.to_numeric(df[col], errors="raise")
            else:
                df[col] = df[col].astype(str)
        return df

    def predict_single(
        self,
        model_id: str,
        features: dict[str, Any],
        max_neighbors: int = 5,
        source: str = "api_single",
    ) -> dict[str, Any]:
        bundle = self.registry.get_bundle(model_id)
        row_df = self._validate_and_frame_single(bundle, features)
        explanation = bundle.explain_single(row_df, max_neighbors=max_neighbors)

        pred_cls = explanation["predicted_class"]
        attack_flag = is_attack_label(pred_cls)
        scores: dict[str, float] = explanation["scores"]
        top_score = max(scores.values()) if scores else 0.0

        self.history_store.record(
            {
                "model_id": bundle.model_id,
                "model_name": bundle.model_name,
                "dataset": bundle.dataset_name,
                "classification_mode": bundle.classification_mode,
                "predicted_class": pred_cls,
                "is_attack": attack_flag,
                "top_score": round(float(top_score), 6),
                "score_type": explanation["score_type"],
                "source": source,
                "batch_size": 1,
                "metadata": {
                    "chosen_k": explanation.get("chosen_k"),
                    "entropy_bits": explanation.get("neighborhood_entropy_bits"),
                },
            }
        )
        logger.info(
            "Single prediction model=%s dataset=%s pred=%s is_attack=%s",
            bundle.model_id,
            bundle.dataset_name,
            pred_cls,
            attack_flag,
        )

        return {
            "model_id": bundle.model_id,
            "model_name": bundle.model_name,
            "dataset": bundle.dataset_name,
            "classification_mode": bundle.classification_mode,
            "is_attack": attack_flag,
            **explanation,
        }

    def predict_batch_csv(
        self,
        model_id: str,
        csv_bytes: bytes,
        filename: str = "upload.csv",
        source: str = "csv_batch",
    ) -> dict[str, Any]:
        bundle = self.registry.get_bundle(model_id)
        if not csv_bytes:
            raise ValueError("Uploaded CSV file is empty.")

        try:
            df = pd.read_csv(io.BytesIO(csv_bytes), low_memory=False)
        except Exception as exc:
            raise ValueError(f"Unable to parse CSV file: {exc}") from exc

        if df.empty:
            raise ValueError("Uploaded CSV contains no data rows.")
        if len(df) > self.max_batch_rows:
            raise ValueError(
                f"CSV row count ({len(df)}) exceeds maximum allowed ({self.max_batch_rows})."
            )

        df = clean_cicids_columns(df)
        missing = [col for col in bundle.raw_feature_columns if col not in df.columns]
        if missing:
            raise ValueError(
                f"CSV missing {len(missing)} required feature(s), starting with: {missing[:8]}"
            )

        cats = set(NSL_KDD_CATEGORICAL_FEATURES) if bundle.dataset_name == "nsl_kdd" else set()
        work_df = df[bundle.raw_feature_columns].copy()
        for col in bundle.raw_feature_columns:
            if col not in cats:
                work_df[col] = pd.to_numeric(work_df[col], errors="coerce")
            else:
                work_df[col] = work_df[col].astype(str)

        t0 = time.perf_counter()
        preds, proba = bundle.predict(work_df)
        duration = time.perf_counter() - t0

        score_type = (
            "calibrated_probability"
            if bundle.is_probability_calibrated
            else "uncalibrated_score"
        )
        counts = Counter(preds.tolist())
        normal_count = sum(cnt for cls, cnt in counts.items() if not is_attack_label(cls))
        attack_count = len(preds) - normal_count
        attack_counts = {
            cls: cnt for cls, cnt in counts.items() if is_attack_label(cls)
        }
        most_freq_attack = (
            max(attack_counts.items(), key=lambda kv: kv[1])[0] if attack_counts else None
        )

        preview_n = min(100, len(preds))
        preview = [
            {
                "row_index": i,
                "predicted_class": str(preds[i]),
                "is_attack": is_attack_label(str(preds[i])),
                "top_score": round(float(proba[i].max()), 6) if proba.size > 0 else 1.0,
                "score_type": score_type,
            }
            for i in range(preview_n)
        ]

        summary_label = most_freq_attack or ("Normal" if normal_count > 0 else str(preds[0]))
        self.history_store.record(
            {
                "model_id": bundle.model_id,
                "model_name": bundle.model_name,
                "dataset": bundle.dataset_name,
                "classification_mode": bundle.classification_mode,
                "predicted_class": summary_label,
                "is_attack": attack_count > 0,
                "top_score": round(attack_count / len(preds), 6),
                "score_type": "batch_attack_rate",
                "source": f"{source}:{filename}",
                "batch_size": len(preds),
                "metadata": {
                    "normal_count": normal_count,
                    "attack_count": attack_count,
                    "class_distribution": dict(counts),
                    "duration_seconds": round(duration, 4),
                },
            }
        )

        return {
            "model_id": bundle.model_id,
            "model_name": bundle.model_name,
            "dataset": bundle.dataset_name,
            "classification_mode": bundle.classification_mode,
            "total_rows": len(preds),
            "normal_count": normal_count,
            "attack_count": attack_count,
            "attack_rate": round(attack_count / len(preds), 6),
            "class_distribution": dict(counts),
            "most_frequent_attack": most_freq_attack,
            "duration_seconds": round(duration, 4),
            "predictions_preview": preview,
        }
