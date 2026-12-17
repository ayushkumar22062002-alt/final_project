"""Information Gain feature ranking and selection (fitted strictly on training data)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

from nids.preprocessing.cleaner import replace_infinite_with_nan


def shannon_entropy_bits(labels: np.ndarray | pd.Series) -> float:
    """Compute nonnegative Shannon entropy H(Y) = -sum p(y) log2 p(y)."""
    arr = np.asarray(labels)
    if arr.size == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    probs = counts / arr.size
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def conditional_entropy_bits(feature_discrete: np.ndarray, labels: np.ndarray) -> float:
    """Compute conditional entropy H(Y|X) = sum_x p(x) H(Y|X=x) in bits."""
    n = labels.size
    if n == 0:
        return 0.0
    _, inv, counts = np.unique(feature_discrete, return_inverse=True, return_counts=True)
    h_cond = 0.0
    for idx, count in enumerate(counts):
        p_x = count / n
        y_sub = labels[inv == idx]
        h_cond += p_x * shannon_entropy_bits(y_sub)
    return float(h_cond)


@dataclass
class FeatureRankingItem:
    rank: int
    feature: str
    information_gain: float


class InformationGainSelector:
    """Rank features by Shannon Information Gain on training data and select top-k."""

    def __init__(
        self,
        top_k: int = 23,
        n_bins: int = 10,
        discretization_strategy: Literal["quantile", "uniform", "kmeans"] = "quantile",
        categorical_cols: list[str] | None = None,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        self.top_k = top_k
        self.n_bins = n_bins
        self.discretization_strategy = discretization_strategy
        self.categorical_cols = set(categorical_cols or [])
        self.rankings_: list[FeatureRankingItem] = []
        self.selected_features_: list[str] = []
        self.feature_ig_map_: dict[str, float] = {}
        self.is_fitted_: bool = False

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series | np.ndarray) -> InformationGainSelector:
        """Compute Information Gain for every column using X_train, y_train only."""
        if X_train.empty:
            raise ValueError("Cannot fit InformationGainSelector on empty training DataFrame.")
        y_arr = np.asarray(y_train)
        if len(y_arr) != len(X_train):
            raise ValueError("X_train and y_train must have identical row counts.")

        h_y = shannon_entropy_bits(y_arr)
        num_cols = [
            c
            for c in X_train.columns
            if c not in self.categorical_cols and pd.api.types.is_numeric_dtype(X_train[c])
        ]
        clean_df = replace_infinite_with_nan(X_train, num_cols)

        scores: list[tuple[str, float]] = []
        for col in X_train.columns:
            series = clean_df[col]
            if col in self.categorical_cols or not pd.api.types.is_numeric_dtype(series):
                vals = series.fillna("__MISSING__").astype(str).to_numpy()
            else:
                median_val = float(series.median()) if not series.dropna().empty else 0.0
                filled = series.fillna(median_val).to_numpy(dtype=np.float64)
                n_unique = np.unique(filled).size
                if n_unique <= 1:
                    scores.append((col, 0.0))
                    continue
                if n_unique <= self.n_bins:
                    vals = filled
                else:
                    import warnings

                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        binner = KBinsDiscretizer(
                            n_bins=min(self.n_bins, n_unique),
                            encode="ordinal",
                            strategy=self.discretization_strategy,
                        )
                        vals = binner.fit_transform(filled.reshape(-1, 1)).ravel()
                        if np.unique(vals).size <= 1 and self.discretization_strategy == "quantile":
                            # Heavily zero-inflated features can collapse all quantile edges to 0;
                            # fallback to uniform binning so non-zero tail remains informative.
                            binner = KBinsDiscretizer(
                                n_bins=min(self.n_bins, n_unique),
                                encode="ordinal",
                                strategy="uniform",
                            )
                            vals = binner.fit_transform(filled.reshape(-1, 1)).ravel()

            h_yx = conditional_entropy_bits(vals, y_arr)
            ig = max(0.0, h_y - h_yx)
            scores.append((col, float(ig)))

        scores.sort(key=lambda item: item[1], reverse=True)
        self.rankings_ = [
            FeatureRankingItem(rank=idx + 1, feature=feat, information_gain=round(ig, 6))
            for idx, (feat, ig) in enumerate(scores)
        ]
        effective_k = min(self.top_k, len(self.rankings_))
        self.selected_features_ = [item.feature for item in self.rankings_[:effective_k]]
        self.feature_ig_map_ = {feat: ig for feat, ig in scores}
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select the top-k features determined on training data."""
        if not self.is_fitted_:
            raise RuntimeError("InformationGainSelector must be fitted before transform().")
        missing = [c for c in self.selected_features_ if c not in X.columns]
        if missing:
            raise ValueError(f"Input DataFrame missing selected features: {missing}")
        return X[self.selected_features_].copy()

    def fit_transform(
        self, X_train: pd.DataFrame, y_train: pd.Series | np.ndarray
    ) -> pd.DataFrame:
        return self.fit(X_train, y_train).transform(X_train)

    def get_selected_weights(self, normalize: bool = True) -> np.ndarray:
        """Return Information Gain weights corresponding to selected_features_."""
        if not self.is_fitted_:
            raise RuntimeError("InformationGainSelector must be fitted first.")
        weights = np.array(
            [self.feature_ig_map_[f] for f in self.selected_features_], dtype=np.float64
        )
        if normalize and weights.sum() > 0:
            weights = weights / weights.sum()
        return weights

    def to_rankings_list(self) -> list[dict[str, float | int | str]]:
        return [
            {
                "rank": item.rank,
                "feature": item.feature,
                "information_gain": item.information_gain,
            }
            for item in self.rankings_
        ]

    def save_rankings(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "top_k": self.top_k,
            "selected_features": self.selected_features_,
            "rankings": self.to_rankings_list(),
        }
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return dest

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> InformationGainSelector:
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected InformationGainSelector, got {type(obj).__name__}")
        return obj
