"""Custom KNN models and distance metrics."""

from nids.models.knn.classifiers import (
    AdaptiveKKNN,
    EuclideanKNN,
    FeatureWeightedKNN,
    ImprovedKNN,
    NeighborPredictionEvidence,
    StandardKNN,
    resolve_feature_weights,
    select_adaptive_k_from_neighbor_labels,
    shannon_entropy_from_counts,
)
from nids.models.knn.distances import (
    chebyshev_distances,
    compute_pairwise_distances,
    cosine_distances,
    euclidean_distances,
    manhattan_distances,
    weighted_euclidean_distances,
)

__all__ = [
    "AdaptiveKKNN",
    "EuclideanKNN",
    "FeatureWeightedKNN",
    "ImprovedKNN",
    "NeighborPredictionEvidence",
    "StandardKNN",
    "chebyshev_distances",
    "compute_pairwise_distances",
    "cosine_distances",
    "euclidean_distances",
    "manhattan_distances",
    "resolve_feature_weights",
    "select_adaptive_k_from_neighbor_labels",
    "shannon_entropy_from_counts",
    "weighted_euclidean_distances",
]
