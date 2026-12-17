"""Distance metrics for custom KNN network intrusion classifiers.

Note on IEEE 2025 paper equations:
- Eq. (4) in Wang et al. (2025) prints a double sum around the square root; the standard
  vector-space Euclidean distance between x, y in R^d is sqrt(sum_j (x_j - y_j)^2).
- Eq. (6) similarly corresponds to Weighted Euclidean distance:
  d_w(x, y) = sqrt(sum_j w_j * (x_j - y_j)^2), with nonnegative feature weights w_j >= 0.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

DistanceMetric = Literal["euclidean", "manhattan", "chebyshev", "cosine", "weighted_euclidean"]


def _as_2d_float(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 1:
        out = out.reshape(1, -1)
    if out.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {out.shape}")
    return out


def euclidean_distances(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distances sqrt(sum_j (x_j - y_j)^2)."""
    A = _as_2d_float(X)
    B = _as_2d_float(Y)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {A.shape[1]} != {B.shape[1]}")
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b, clamped at 0 for numerical precision
    a_sq = np.sum(A * A, axis=1, keepdims=True)
    b_sq = np.sum(B * B, axis=1, keepdims=True).T
    sq = np.maximum(a_sq + b_sq - 2.0 * (A @ B.T), 0.0)
    return np.sqrt(sq)


def manhattan_distances(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Compute pairwise Manhattan (L1) distances sum_j |x_j - y_j|."""
    A = _as_2d_float(X)
    B = _as_2d_float(Y)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {A.shape[1]} != {B.shape[1]}")
    return np.sum(np.abs(A[:, None, :] - B[None, :, :]), axis=2)


def chebyshev_distances(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Compute pairwise Chebyshev (L_inf) distances max_j |x_j - y_j|."""
    A = _as_2d_float(X)
    B = _as_2d_float(Y)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {A.shape[1]} != {B.shape[1]}")
    return np.max(np.abs(A[:, None, :] - B[None, :, :]), axis=2)


def cosine_distances(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Compute pairwise Cosine distance = 1 - cosine_similarity, handling zero vectors safely."""
    A = _as_2d_float(X)
    B = _as_2d_float(Y)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {A.shape[1]} != {B.shape[1]}")
    norm_a = np.linalg.norm(A, axis=1, keepdims=True)
    norm_b = np.linalg.norm(B, axis=1, keepdims=True).T
    denom = norm_a * norm_b
    dots = A @ B.T
    sim = np.zeros_like(dots, dtype=np.float64)
    nonzero = denom > 0.0
    sim[nonzero] = np.clip(dots[nonzero] / denom[nonzero], -1.0, 1.0)
    dist = 1.0 - sim
    # If both vectors are zero, distance is 0.0; if only one is zero, distance is 1.0
    both_zero = (norm_a == 0.0) & (norm_b == 0.0)
    dist[both_zero] = 0.0
    return np.maximum(dist, 0.0)


def weighted_euclidean_distances(
    X: np.ndarray,
    Y: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute Weighted Euclidean distances sqrt(sum_j w_j * (x_j - y_j)^2)."""
    A = _as_2d_float(X)
    B = _as_2d_float(Y)
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.shape[0] != A.shape[1]:
        raise ValueError(f"Weight length {w.shape[0]} != feature dimension {A.shape[1]}")
    if np.any(w < 0):
        raise ValueError("Feature weights must be nonnegative.")
    sqrt_w = np.sqrt(w)
    return euclidean_distances(A * sqrt_w, B * sqrt_w)


def compute_pairwise_distances(
    X: np.ndarray,
    Y: np.ndarray,
    metric: DistanceMetric = "euclidean",
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Dispatch pairwise distance computation for a named distance metric."""
    if metric == "euclidean":
        return euclidean_distances(X, Y)
    if metric == "manhattan":
        return manhattan_distances(X, Y)
    if metric == "chebyshev":
        return chebyshev_distances(X, Y)
    if metric == "cosine":
        return cosine_distances(X, Y)
    if metric == "weighted_euclidean":
        if weights is None:
            weights = np.ones(_as_2d_float(X).shape[1], dtype=np.float64)
        return weighted_euclidean_distances(X, Y, weights)
    raise ValueError(f"Unsupported distance metric: {metric!r}")
