"""HTTP client for communicating with the FastAPI NIDS backend."""

from __future__ import annotations

import os
from typing import Any

import requests


def get_api_base_url() -> str:
    return os.environ.get("NIDS_API_BASE_URL", "http://localhost:8000").rstrip("/")


class NIDSApiClient:
    """Typed client for FastAPI NIDS endpoints."""

    def __init__(self, base_url: str | None = None, timeout: int = 30) -> None:
        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self.timeout = timeout

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = requests.get(
            f"{self.base_url}{path}",
            params={k: v for k, v in (params or {}).items() if v is not None},
            timeout=self.timeout,
        )
        self._raise_for_error(resp)
        return resp.json()

    def _post_json(self, path: str, payload: dict[str, Any]) -> Any:
        resp = requests.post(
            f"{self.base_url}{path}",
            json=payload,
            timeout=self.timeout,
        )
        self._raise_for_error(resp)
        return resp.json()

    @staticmethod
    def _raise_for_error(resp: requests.Response) -> None:
        if resp.ok:
            return
        detail = f"API request failed ({resp.status_code})"
        try:
            body = resp.json()
            if isinstance(body, dict) and body.get("detail"):
                detail = str(body["detail"])
        except ValueError:
            pass
        raise RuntimeError(detail)

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def list_models(
        self, dataset: str | None = None, classification_mode: str | None = None
    ) -> list[dict[str, Any]]:
        return self._get(
            "/api/v1/models",
            {"dataset": dataset, "classification_mode": classification_mode},
        )

    def get_model_schema(self, model_id: str) -> dict[str, Any]:
        return self._get(f"/api/v1/models/{model_id}/schema")

    def get_overview(self, dataset: str | None = None) -> dict[str, Any]:
        return self._get("/api/v1/analytics/overview", {"dataset": dataset})

    def get_attacks(self, dataset: str = "nsl_kdd") -> dict[str, Any]:
        return self._get("/api/v1/analytics/attacks", {"dataset": dataset})

    def get_performance(
        self, dataset: str = "nsl_kdd", classification_mode: str = "multiclass"
    ) -> dict[str, Any]:
        return self._get(
            "/api/v1/analytics/performance",
            {"dataset": dataset, "classification_mode": classification_mode},
        )

    def get_feature_importance(self, dataset: str = "nsl_kdd") -> dict[str, Any]:
        return self._get("/api/v1/features/importance", {"dataset": dataset})

    def get_experiments(self, limit: int = 100) -> dict[str, Any]:
        return self._get("/api/v1/experiments", {"limit": limit})

    def get_demo_samples(self, dataset: str = "nsl_kdd", limit: int = 10) -> list[dict[str, Any]]:
        return self._get("/api/v1/samples/demo", {"dataset": dataset, "limit": limit})

    def predict_single(
        self,
        model_id: str,
        features: dict[str, Any],
        source: str = "streamlit_single",
    ) -> dict[str, Any]:
        return self._post_json(
            "/api/v1/predict",
            {
                "model_id": model_id,
                "features": features,
                "max_neighbors": 5,
                "source": source,
            },
        )

    def predict_batch_csv(
        self, model_id: str, filename: str, file_bytes: bytes
    ) -> dict[str, Any]:
        resp = requests.post(
            f"{self.base_url}/api/v1/predict/batch",
            data={"model_id": model_id},
            files={"file": (filename, file_bytes, "text/csv")},
            timeout=120,
        )
        self._raise_for_error(resp)
        return resp.json()

    def get_history(
        self,
        dataset: str | None = None,
        predicted_class: str | None = None,
        date: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        return self._get(
            "/api/v1/predictions/history",
            {
                "dataset": dataset or None,
                "predicted_class": predicted_class or None,
                "date": date or None,
                "limit": limit,
            },
        )
