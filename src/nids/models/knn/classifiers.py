"""Custom KNN classifier family for Network Intrusion Detection.

Implements all five requested KNN models independently:
1. StandardKNN (configurable metric & fixed K, uniform weights)
2. EuclideanKNN (Euclidean metric & fixed K)
3. FeatureWeightedKNN (Weighted Euclidean with configurable 'ig', 'variance', or 'uniform' weights)
4. AdaptiveKKNN (Entropy-minimizing adaptive K in [K_min, K_max])
5. ImprovedKNN (Feature-weighted Euclidean + Adaptive entropy K + chunked tree/vector search)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.neighbors import NearestNeighbors

from nids.models.knn.distances import DistanceMetric, compute_pairwise_distances

WeightMode = Literal["ig", "variance", "uniform"]
TieBreakMode = Literal["smallest", "largest"]


def resolve_feature_weights(
    n_features: int,
    weight_mode: WeightMode = "uniform",
    feature_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Resolve and validate nonnegative feature weights normalized to sum to n_features.

    Normalizing sum(w) == n_features preserves the overall Euclidean distance scale
    relative to uniform weights (where every w_j == 1.0).
    """
    if weight_mode == "uniform" or feature_weights is None:
        return np.ones(n_features, dtype=np.float64)

    w = np.asarray(feature_weights, dtype=np.float64).ravel()
    if w.shape[0] != n_features:
        raise ValueError(f"Expected {n_features} weights, got {w.shape[0]}")
    if np.any(w < 0):
        raise ValueError("Feature weights must be nonnegative.")
    total = float(np.sum(w))
    if total <= 0.0:
        return np.ones(n_features, dtype=np.float64)
    return w * (n_features / total)


def shannon_entropy_from_counts(counts: np.ndarray) -> float:
    """Nonnegative Shannon entropy H = -sum_i p_i log2(p_i) from class counts."""
    total = int(np.sum(counts))
    if total <= 0:
        return 0.0
    probs = counts[counts > 0] / total
    return float(-np.sum(probs * np.log2(probs)))


def select_adaptive_k_from_neighbor_labels(
    neighbor_label_indices: np.ndarray,
    n_classes: int,
    k_min: int = 3,
    k_max: int | None = None,
    tie_break: TieBreakMode = "smallest",
) -> tuple[int, float]:
    """Select K in [k_min, k_max] minimizing nonnegative Shannon entropy of neighbor labels.

    Args:
        neighbor_label_indices: 1D integer array of neighbor class indices ordered closest-first.
        n_classes: Total number of classes.
        k_min: Minimum candidate K (paper default: 3).
        k_max: Maximum candidate K (defaults to len(neighbor_label_indices)).
        tie_break: 'smallest' picks first K achieving min entropy; 'largest' picks largest K
            achieving min entropy (useful when pure neighborhoods tie at H=0).

    Returns:
        (best_k, min_entropy)
    """
    available = len(neighbor_label_indices)
    if available == 0:
        raise ValueError("Neighbor label array is empty.")
    eff_max = min(available, k_max if k_max is not None else available)
    eff_min = min(k_min, eff_max)

    counts = np.bincount(neighbor_label_indices[:eff_min], minlength=n_classes).astype(np.int64)
    best_k = eff_min
    best_h = shannon_entropy_from_counts(counts)

    for k in range(eff_min + 1, eff_max + 1):
        cls_idx = int(neighbor_label_indices[k - 1])
        counts[cls_idx] += 1
        h = shannon_entropy_from_counts(counts)
        if h < best_h - 1e-12:
            best_h = h
            best_k = k
        elif tie_break == "largest" and abs(h - best_h) <= 1e-12:
            best_k = k

    return best_k, best_h


@dataclass
class NeighborPredictionEvidence:
    """Explainable prediction output for a single query connection."""

    predicted_label: str
    chosen_k: int
    entropy_bits: float | None
    neighbor_vote_ratios: dict[str, float]
    neighbors: list[dict[str, Any]]


class _BaseCustomKNN:
    """Shared base providing chunked NearestNeighbors lookup, vote ratios, and evidence."""

    def __init__(
        self,
        metric: DistanceMetric = "euclidean",
        chunk_size: int = 1024,
        n_jobs: int = -1,
        distance_weighted_voting: bool = False,
        algorithm: Literal["auto", "ball_tree", "kd_tree", "brute"] = "auto",
    ) -> None:
        self.metric = metric
        self.chunk_size = chunk_size
        self.n_jobs = n_jobs
        self.distance_weighted_voting = distance_weighted_voting
        self.algorithm = algorithm

        self.classes_: np.ndarray = np.array([], dtype=object)
        self._class_to_idx: dict[Any, int] = {}
        self._y_train_idx: np.ndarray = np.array([], dtype=np.int64)
        self._X_train_raw: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._X_train_search: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._sqrt_weights: np.ndarray | None = None
        self._nn_index: NearestNeighbors | None = None
        self.is_fitted_: bool = False

    def _fit_index(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> None:
        X_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X_train must be a non-empty 2D array.")
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError("X_train and y_train lengths do not match.")

        self.classes_ = np.unique(y_arr)
        self._class_to_idx = {cls: idx for idx, cls in enumerate(self.classes_)}
        self._y_train_idx = np.array([self._class_to_idx[y] for y in y_arr], dtype=np.int64)
        self._X_train_raw = X_arr

        if weights is not None:
            self._sqrt_weights = np.sqrt(np.asarray(weights, dtype=np.float64))
            self._X_train_search = X_arr * self._sqrt_weights
            search_metric = "euclidean"
        else:
            self._sqrt_weights = None
            self._X_train_search = X_arr
            search_metric = self.metric if self.metric != "weighted_euclidean" else "euclidean"

        # kd_tree does not support cosine; fall back cleanly to brute when cosine is requested
        effective_algo = self.algorithm
        if search_metric == "cosine":
            effective_algo = "brute"

        self._nn_index = NearestNeighbors(
            metric=search_metric,
            algorithm=effective_algo,
            n_jobs=self.n_jobs,
        )
        self._nn_index.fit(self._X_train_search)
        self.is_fitted_ = True

    def _transform_query(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self._sqrt_weights is not None:
            return arr * self._sqrt_weights
        return arr

    def _query_neighbors_chunked(
        self, X: np.ndarray, n_neighbors: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted_ or self._nn_index is None:
            raise RuntimeError("Model must be fitted before querying neighbors.")
        Q = self._transform_query(X)
        k_eff = min(n_neighbors, self._X_train_search.shape[0])
        n_rows = Q.shape[0]
        if n_rows <= self.chunk_size:
            return self._nn_index.kneighbors(Q, n_neighbors=k_eff, return_distance=True)

        dists_list: list[np.ndarray] = []
        idx_list: list[np.ndarray] = []
        for start in range(0, n_rows, self.chunk_size):
            end = min(start + self.chunk_size, n_rows)
            d_chunk, i_chunk = self._nn_index.kneighbors(
                Q[start:end], n_neighbors=k_eff, return_distance=True
            )
            dists_list.append(d_chunk)
            idx_list.append(i_chunk)
        return np.vstack(dists_list), np.vstack(idx_list)

    def _vote_scores_for_row(
        self,
        neighbor_indices: np.ndarray,
        neighbor_distances: np.ndarray,
    ) -> np.ndarray:
        n_cls = len(self.classes_)
        lbl_idx = self._y_train_idx[neighbor_indices]
        if self.distance_weighted_voting:
            w = 1.0 / np.maximum(neighbor_distances, 1e-9)
            scores = np.bincount(lbl_idx, weights=w, minlength=n_cls).astype(np.float64)
        else:
            scores = np.bincount(lbl_idx, minlength=n_cls).astype(np.float64)
        total = float(scores.sum())
        return scores / total if total > 0 else scores

    def _build_evidence(
        self,
        scores: np.ndarray,
        row_idxs: np.ndarray,
        row_dists: np.ndarray,
        chosen_k: int,
        entropy_bits: float | None,
        max_evidence_neighbors: int,
    ) -> NeighborPredictionEvidence:
        pred = str(self.classes_[int(np.argmax(scores))])
        ratios = {str(c): round(float(s), 6) for c, s in zip(self.classes_, scores)}
        ev_n = min(max_evidence_neighbors, chosen_k, len(row_idxs))
        neighbors = [
            {
                "train_index": int(row_idxs[j]),
                "label": str(self.classes_[self._y_train_idx[row_idxs[j]]]),
                "distance": round(float(row_dists[j]), 6),
            }
            for j in range(ev_n)
        ]
        return NeighborPredictionEvidence(
            predicted_label=pred,
            chosen_k=chosen_k,
            entropy_bits=entropy_bits,
            neighbor_vote_ratios=ratios,
            neighbors=neighbors,
        )


class StandardKNN(_BaseCustomKNN):
    """Standard fixed-K KNN supporting configurable distance metrics (uniform feature weights)."""

    def __init__(
        self,
        n_neighbors: int = 5,
        metric: DistanceMetric = "manhattan",
        chunk_size: int = 1024,
        n_jobs: int = -1,
        distance_weighted_voting: bool = False,
    ) -> None:
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        super().__init__(
            metric=metric,
            chunk_size=chunk_size,
            n_jobs=n_jobs,
            distance_weighted_voting=distance_weighted_voting,
        )
        self.n_neighbors = n_neighbors

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> StandardKNN:
        self._fit_index(X_train, y_train, weights=None)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return uncalibrated neighbor vote ratios (not calibrated probabilities)."""
        dists, idxs = self._query_neighbors_chunked(X, self.n_neighbors)
        probs = np.vstack(
            [self._vote_scores_for_row(idxs[i], dists[i]) for i in range(idxs.shape[0])]
        )
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def predict_with_evidence(
        self, X: np.ndarray, max_evidence_neighbors: int = 5
    ) -> list[NeighborPredictionEvidence]:
        dists, idxs = self._query_neighbors_chunked(X, self.n_neighbors)
        return [
            self._build_evidence(
                scores=self._vote_scores_for_row(idxs[i], dists[i]),
                row_idxs=idxs[i],
                row_dists=dists[i],
                chosen_k=len(idxs[i]),
                entropy_bits=None,
                max_evidence_neighbors=max_evidence_neighbors,
            )
            for i in range(idxs.shape[0])
        ]


class EuclideanKNN(StandardKNN):
    """Fixed-K KNN using Euclidean distance (paper distance optimization baseline)."""

    def __init__(
        self,
        n_neighbors: int = 5,
        chunk_size: int = 1024,
        n_jobs: int = -1,
        distance_weighted_voting: bool = False,
    ) -> None:
        super().__init__(
            n_neighbors=n_neighbors,
            metric="euclidean",
            chunk_size=chunk_size,
            n_jobs=n_jobs,
            distance_weighted_voting=distance_weighted_voting,
        )


class FeatureWeightedKNN(_BaseCustomKNN):
    """Fixed-K KNN using Weighted Euclidean distance d(x, y) = sqrt(sum_j w_j (x_j - y_j)^2)."""

    def __init__(
        self,
        n_neighbors: int = 5,
        weight_mode: WeightMode = "ig",
        feature_weights: np.ndarray | None = None,
        chunk_size: int = 1024,
        n_jobs: int = -1,
        distance_weighted_voting: bool = False,
    ) -> None:
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        super().__init__(
            metric="weighted_euclidean",
            chunk_size=chunk_size,
            n_jobs=n_jobs,
            distance_weighted_voting=distance_weighted_voting,
        )
        self.n_neighbors = n_neighbors
        self.weight_mode = weight_mode
        self.raw_feature_weights = feature_weights
        self.weights_: np.ndarray = np.array([], dtype=np.float64)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_weights: np.ndarray | None = None,
    ) -> FeatureWeightedKNN:
        X_arr = np.asarray(X_train, dtype=np.float64)
        w_input = feature_weights if feature_weights is not None else self.raw_feature_weights
        self.weights_ = resolve_feature_weights(
            n_features=X_arr.shape[1],
            weight_mode=self.weight_mode,
            feature_weights=w_input,
        )
        self._fit_index(X_arr, y_train, weights=self.weights_)
        return self

    def pairwise_distances(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Compute explicit weighted Euclidean distances between X and Y."""
        return compute_pairwise_distances(X, Y, metric="weighted_euclidean", weights=self.weights_)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        dists, idxs = self._query_neighbors_chunked(X, self.n_neighbors)
        return np.vstack(
            [self._vote_scores_for_row(idxs[i], dists[i]) for i in range(idxs.shape[0])]
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def predict_with_evidence(
        self, X: np.ndarray, max_evidence_neighbors: int = 5
    ) -> list[NeighborPredictionEvidence]:
        dists, idxs = self._query_neighbors_chunked(X, self.n_neighbors)
        return [
            self._build_evidence(
                scores=self._vote_scores_for_row(idxs[i], dists[i]),
                row_idxs=idxs[i],
                row_dists=dists[i],
                chosen_k=len(idxs[i]),
                entropy_bits=None,
                max_evidence_neighbors=max_evidence_neighbors,
            )
            for i in range(idxs.shape[0])
        ]


class AdaptiveKKNN(_BaseCustomKNN):
    """KNN with per-sample entropy-minimizing adaptive K in [K_min, K_max]."""

    def __init__(
        self,
        k_min: int = 3,
        k_max: int | None = None,
        k_max_cap: int | None = 51,
        tie_break: TieBreakMode = "smallest",
        metric: DistanceMetric = "euclidean",
        chunk_size: int = 1024,
        n_jobs: int = -1,
        distance_weighted_voting: bool = False,
    ) -> None:
        if k_min < 1:
            raise ValueError(f"k_min must be >= 1, got {k_min}")
        super().__init__(
            metric=metric,
            chunk_size=chunk_size,
            n_jobs=n_jobs,
            distance_weighted_voting=distance_weighted_voting,
        )
        self.k_min = k_min
        self.k_max = k_max
        self.k_max_cap = k_max_cap
        self.tie_break = tie_break
        self.effective_k_max_: int = 0
        self.last_selected_k_: list[int] = []

    def _compute_k_max(self, n_train: int) -> int:
        raw_k_max = self.k_max if self.k_max is not None else max(self.k_min, math.isqrt(n_train))
        if self.k_max_cap is not None:
            raw_k_max = min(raw_k_max, self.k_max_cap)
        return max(1, min(raw_k_max, n_train))

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> AdaptiveKKNN:
        self._fit_index(X_train, y_train, weights=None)
        self.effective_k_max_ = self._compute_k_max(self._X_train_search.shape[0])
        return self

    def _predict_details(self, X: np.ndarray) -> tuple[np.ndarray, list[int], list[float], np.ndarray, np.ndarray]:
        dists, idxs = self._query_neighbors_chunked(X, self.effective_k_max_)
        n_rows = idxs.shape[0]
        n_cls = len(self.classes_)
        probs = np.zeros((n_rows, n_cls), dtype=np.float64)
        chosen_ks: list[int] = []
        entropies: list[float] = []

        for row_i in range(n_rows):
            row_idxs = idxs[row_i]
            row_dists = dists[row_i]
            row_lbls = self._y_train_idx[row_idxs]
            best_k, best_h = select_adaptive_k_from_neighbor_labels(
                row_lbls,
                n_classes=n_cls,
                k_min=self.k_min,
                k_max=self.effective_k_max_,
                tie_break=self.tie_break,
            )
            chosen_ks.append(best_k)
            entropies.append(best_h)
            probs[row_i] = self._vote_scores_for_row(row_idxs[:best_k], row_dists[:best_k])

        self.last_selected_k_ = chosen_ks
        return probs, chosen_ks, entropies, dists, idxs

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs, _, _, _, _ = self._predict_details(X)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def predict_with_evidence(
        self, X: np.ndarray, max_evidence_neighbors: int = 5
    ) -> list[NeighborPredictionEvidence]:
        probs, chosen_ks, entropies, dists, idxs = self._predict_details(X)
        return [
            self._build_evidence(
                scores=probs[i],
                row_idxs=idxs[i],
                row_dists=dists[i],
                chosen_k=chosen_ks[i],
                entropy_bits=round(float(entropies[i]), 6),
                max_evidence_neighbors=max_evidence_neighbors,
            )
            for i in range(idxs.shape[0])
        ]


class ImprovedKNN(AdaptiveKKNN):
    """Optimized KNN combining weighted Euclidean distance and adaptive entropy-based K."""

    def __init__(
        self,
        k_min: int = 3,
        k_max: int | None = None,
        k_max_cap: int | None = 51,
        tie_break: TieBreakMode = "smallest",
        weight_mode: WeightMode = "ig",
        feature_weights: np.ndarray | None = None,
        chunk_size: int = 1024,
        n_jobs: int = -1,
        distance_weighted_voting: bool = True,
    ) -> None:
        super().__init__(
            k_min=k_min,
            k_max=k_max,
            k_max_cap=k_max_cap,
            tie_break=tie_break,
            metric="weighted_euclidean",
            chunk_size=chunk_size,
            n_jobs=n_jobs,
            distance_weighted_voting=distance_weighted_voting,
        )
        self.weight_mode = weight_mode
        self.raw_feature_weights = feature_weights
        self.weights_: np.ndarray = np.array([], dtype=np.float64)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_weights: np.ndarray | None = None,
    ) -> ImprovedKNN:
        X_arr = np.asarray(X_train, dtype=np.float64)
        w_input = feature_weights if feature_weights is not None else self.raw_feature_weights
        self.weights_ = resolve_feature_weights(
            n_features=X_arr.shape[1],
            weight_mode=self.weight_mode,
            feature_weights=w_input,
        )
        self._fit_index(X_arr, y_train, weights=self.weights_)
        self.effective_k_max_ = self._compute_k_max(self._X_train_search.shape[0])
        return self
