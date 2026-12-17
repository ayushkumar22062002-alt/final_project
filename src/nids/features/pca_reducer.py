"""PCA dimensionality reduction fitted strictly on scaled training features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import PCA


class PCAReducer:
    """Apply PCA after scaling to retain a target explained variance ratio or fixed component count."""

    def __init__(
        self,
        variance_threshold: float = 0.95,
        n_components: int | None = None,
        random_seed: int = 42,
    ) -> None:
        if n_components is None and not (0.0 < variance_threshold <= 1.0):
            raise ValueError(f"variance_threshold must be in (0, 1], got {variance_threshold}")
        self.variance_threshold = variance_threshold
        self.n_components = n_components
        self.random_seed = random_seed
        self._pca: PCA | None = None
        self.n_components_: int = 0
        self.explained_variance_: np.ndarray = np.array([], dtype=np.float64)
        self.explained_variance_ratio_: np.ndarray = np.array([], dtype=np.float64)
        self.cumulative_variance_ratio_: np.ndarray = np.array([], dtype=np.float64)
        self.is_fitted_: bool = False

    def fit(self, X_train_scaled: np.ndarray) -> PCAReducer:
        """Fit PCA exclusively on scaled training features."""
        arr = np.asarray(X_train_scaled, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("X_train_scaled must be a non-empty 2D array.")
        if not np.isfinite(arr).all():
            raise ValueError("X_train_scaled must be finite before fitting PCA.")

        param: int | float = (
            self.n_components if self.n_components is not None else self.variance_threshold
        )
        self._pca = PCA(n_components=param, svd_solver="full", random_state=self.random_seed)
        self._pca.fit(arr)

        self.n_components_ = int(self._pca.n_components_)
        self.explained_variance_ = np.asarray(self._pca.explained_variance_, dtype=np.float64)
        self.explained_variance_ratio_ = np.asarray(
            self._pca.explained_variance_ratio_, dtype=np.float64
        )
        self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)
        self.is_fitted_ = True
        return self

    def transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """Project scaled features onto the fitted principal components."""
        if not self.is_fitted_ or self._pca is None:
            raise RuntimeError("PCAReducer must be fitted before calling transform().")
        arr = np.asarray(X_scaled, dtype=np.float64)
        return np.asarray(self._pca.transform(arr), dtype=np.float64)

    def fit_transform(self, X_train_scaled: np.ndarray) -> np.ndarray:
        return self.fit(X_train_scaled).transform(X_train_scaled)

    def summary_table(self) -> list[dict[str, Any]]:
        """Return Table-IV-style per-component eigenvalue and variance contribution summary."""
        if not self.is_fitted_:
            raise RuntimeError("PCAReducer must be fitted first.")
        rows: list[dict[str, Any]] = []
        for idx in range(self.n_components_):
            rows.append(
                {
                    "component": f"PC{idx + 1}",
                    "eigenvalue": round(float(self.explained_variance_[idx]), 6),
                    "variance_ratio": round(float(self.explained_variance_ratio_[idx]), 6),
                    "variance_pct": round(float(self.explained_variance_ratio_[idx] * 100.0), 4),
                    "cumulative_variance_pct": round(
                        float(self.cumulative_variance_ratio_[idx] * 100.0), 4
                    ),
                }
            )
        return rows

    def save_summary(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "variance_threshold": self.variance_threshold,
            "n_components": self.n_components_,
            "total_explained_variance_pct": round(
                float(self.cumulative_variance_ratio_[-1] * 100.0), 4
            )
            if self.n_components_ > 0
            else 0.0,
            "components": self.summary_table(),
        }
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return dest

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> PCAReducer:
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected PCAReducer, got {type(obj).__name__}")
        return obj
