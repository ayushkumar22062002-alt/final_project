"""Phase 5 tests: distance metrics, adaptive entropy K, feature weighting, and all 5 KNN models."""

from __future__ import annotations

import numpy as np
import pytest

from nids.models.knn import (
    AdaptiveKKNN,
    EuclideanKNN,
    FeatureWeightedKNN,
    ImprovedKNN,
    StandardKNN,
    chebyshev_distances,
    compute_pairwise_distances,
    cosine_distances,
    euclidean_distances,
    manhattan_distances,
    resolve_feature_weights,
    select_adaptive_k_from_neighbor_labels,
    shannon_entropy_from_counts,
    weighted_euclidean_distances,
)


def test_pairwise_distance_metrics_exact_values() -> None:
    X = np.array([[0.0, 0.0], [1.0, 2.0]])
    Y = np.array([[3.0, 4.0]])

    assert euclidean_distances(X, Y).ravel() == pytest.approx([5.0, np.sqrt(8.0)])
    assert manhattan_distances(X, Y).ravel() == pytest.approx([7.0, 4.0])
    assert chebyshev_distances(X, Y).ravel() == pytest.approx([4.0, 2.0])

    # Weighted Euclidean: sqrt(4*(3-0)^2 + 1*(4-0)^2) = sqrt(36 + 16) = sqrt(52)
    w = np.array([4.0, 1.0])
    assert weighted_euclidean_distances(X[:1], Y, w)[0, 0] == pytest.approx(np.sqrt(52.0))


def test_cosine_distance_handles_zero_vectors_and_orthogonal_vectors() -> None:
    X = np.array([[1.0, 0.0], [0.0, 0.0]])
    Y = np.array([[0.0, 1.0], [0.0, 0.0]])
    d = cosine_distances(X, Y)
    assert d[0, 0] == pytest.approx(1.0)  # orthogonal -> sim=0 -> dist=1
    assert d[1, 1] == pytest.approx(0.0)  # both zero -> dist=0
    assert d[0, 1] == pytest.approx(1.0)  # one zero -> dist=1


def test_distance_validation_errors() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        weighted_euclidean_distances(np.ones((1, 2)), np.ones((1, 2)), np.array([-1.0, 1.0]))
    with pytest.raises(ValueError, match="dimension mismatch"):
        compute_pairwise_distances(np.ones((1, 3)), np.ones((1, 2)), metric="euclidean")


def test_adaptive_entropy_nonnegative_and_selection() -> None:
    # Pure vs mixed entropy
    assert shannon_entropy_from_counts(np.array([4, 0])) == pytest.approx(0.0)
    assert shannon_entropy_from_counts(np.array([2, 2])) == pytest.approx(1.0)
    assert shannon_entropy_from_counts(np.array([3, 1])) > 0.0

    # Neighbors: first 3 are [0, 0, 1] (H=0.918), k=4 is [0, 0, 1, 0] (H=0.811), k=5 is [0,0,1,0,0] (H=0.722)
    lbls = np.array([0, 0, 1, 0, 0, 1, 1])
    best_k, best_h = select_adaptive_k_from_neighbor_labels(
        lbls, n_classes=2, k_min=3, k_max=7, tie_break="smallest"
    )
    assert best_k == 5
    assert 0.0 < best_h < 0.75

    # Pure prefix [0, 0, 0, 0, 1]: ties at H=0 for k=3 and k=4
    pure_lbls = np.array([0, 0, 0, 0, 1])
    k_small, h_small = select_adaptive_k_from_neighbor_labels(
        pure_lbls, n_classes=2, k_min=3, k_max=5, tie_break="smallest"
    )
    k_large, h_large = select_adaptive_k_from_neighbor_labels(
        pure_lbls, n_classes=2, k_min=3, k_max=5, tie_break="largest"
    )
    assert k_small == 3 and h_small == pytest.approx(0.0)
    assert k_large == 4 and h_large == pytest.approx(0.0)


def test_feature_weighted_knn_modes_change_decision_boundary() -> None:
    # Feature 0 separates classes cleanly; Feature 1 is misleading/noisy scale
    X_train = np.array(
        [
            [0.0, 0.0],
            [0.1, 10.0],
            [0.2, 10.0],
            [5.0, 0.0],
            [5.1, 0.1],
            [5.2, 0.2],
        ]
    )
    y_train = np.array(["Normal", "Normal", "Normal", "DoS", "DoS", "DoS"])
    # Query at (0.05, 0.05): uniform distance to [5.0, 0.0] is ~4.95 vs [0.1, 10] ~9.95 -> predicts DoS!
    # With high weight on feature 0, [0.0, 0.0], [0.1, 10], [0.2, 10] dominate -> predicts Normal!
    query = np.array([[0.05, 0.05]])

    uniform_model = FeatureWeightedKNN(n_neighbors=3, weight_mode="uniform").fit(X_train, y_train)
    assert uniform_model.predict(query)[0] == "DoS"

    ig_weights = np.array([0.999, 0.001])
    weighted_model = FeatureWeightedKNN(
        n_neighbors=3, weight_mode="ig", feature_weights=ig_weights
    ).fit(X_train, y_train)
    assert weighted_model.predict(query)[0] == "Normal"


def test_all_five_knn_models_fit_predict_and_evidence() -> None:
    rng = np.random.default_rng(42)
    X_norm = rng.normal(loc=-2.0, scale=0.4, size=(20, 4))
    X_dos = rng.normal(loc=2.0, scale=0.4, size=(20, 4))
    X_tr = np.vstack([X_norm, X_dos])
    y_tr = np.array(["Normal"] * 20 + ["DoS"] * 20)
    X_te = np.array([[-2.1, -2.0, -1.9, -2.0], [2.1, 2.0, 1.9, 2.2], [0.0, 0.0, 0.0, 0.0]])

    weights = resolve_feature_weights(4, "ig", np.array([0.5, 0.3, 0.15, 0.05]))

    models = [
        StandardKNN(n_neighbors=3, metric="manhattan", chunk_size=2).fit(X_tr, y_tr),
        StandardKNN(n_neighbors=3, metric="cosine", chunk_size=2).fit(X_tr, y_tr),
        EuclideanKNN(n_neighbors=3, chunk_size=2).fit(X_tr, y_tr),
        FeatureWeightedKNN(n_neighbors=3, weight_mode="ig", feature_weights=weights, chunk_size=2).fit(X_tr, y_tr),
        AdaptiveKKNN(k_min=3, k_max_cap=9, chunk_size=2).fit(X_tr, y_tr),
        ImprovedKNN(k_min=3, k_max_cap=9, weight_mode="ig", feature_weights=weights, chunk_size=2).fit(X_tr, y_tr),
    ]

    for model in models:
        preds = model.predict(X_te)
        probs = model.predict_proba(X_te)
        assert preds[0] == "Normal"
        assert preds[1] == "DoS"
        assert probs.shape == (3, 2)
        assert np.allclose(probs.sum(axis=1), 1.0)

        ev = model.predict_with_evidence(X_te[:1], max_evidence_neighbors=3)
        assert len(ev) == 1
        assert ev[0].predicted_label == "Normal"
        assert len(ev[0].neighbors) == 3
        assert sum(ev[0].neighbor_vote_ratios.values()) == pytest.approx(1.0)


def test_adaptive_knn_small_dataset_edge_case() -> None:
    # Fewer samples than k_min=3 -> gracefully clamps effective k_max
    X_tr = np.array([[0.0, 0.0], [10.0, 10.0]])
    y_tr = np.array(["Normal", "Probe"])
    model = AdaptiveKKNN(k_min=3).fit(X_tr, y_tr)
    assert model.effective_k_max_ == 2
    assert model.predict(np.array([[0.1, 0.1]]))[0] == "Normal"
