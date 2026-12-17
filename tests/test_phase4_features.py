"""Phase 4 tests: Information Gain, PCA, artifact persistence, and visualizations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nids.features import (
    InformationGainSelector,
    PCAReducer,
    conditional_entropy_bits,
    shannon_entropy_bits,
)
from nids.features.plots import plot_information_gain, plot_pca_variance


def test_shannon_entropy_nonnegative_and_exact() -> None:
    # Pure set -> 0 bits
    assert shannon_entropy_bits(np.array(["A", "A", "A"])) == pytest.approx(0.0)
    # 50/50 split -> 1 bit
    assert shannon_entropy_bits(np.array(["A", "B", "A", "B"])) == pytest.approx(1.0)
    # Uniform 4 classes -> 2 bits
    assert shannon_entropy_bits(np.array([0, 1, 2, 3])) == pytest.approx(2.0)


def test_conditional_entropy_perfect_vs_independent_feature() -> None:
    y = np.array([0, 0, 1, 1])
    perfect_x = np.array(["p", "p", "q", "q"])
    useless_x = np.array(["same", "same", "same", "same"])
    assert conditional_entropy_bits(perfect_x, y) == pytest.approx(0.0)
    assert conditional_entropy_bits(useless_x, y) == pytest.approx(1.0)


def test_information_gain_selector_ranking_and_configurable_top_k(tmp_path) -> None:
    rng = np.random.default_rng(123)
    n = 120
    y = pd.Series(np.where(np.arange(n) < 60, "Normal", "Attack"))
    df = pd.DataFrame(
        {
            "perfect_cat": np.where(y == "Normal", "http", "satan"),
            "noisy_num": np.where(y == "Normal", 1.0, 5.0) + rng.normal(0, 0.2, n),
            "pure_noise": rng.normal(0, 1.0, n),
            "constant_col": np.zeros(n),
        }
    )

    sel = InformationGainSelector(top_k=2, n_bins=5, categorical_cols=["perfect_cat"])
    out = sel.fit_transform(df, y)
    assert list(out.columns) == ["perfect_cat", "noisy_num"]
    assert sel.rankings_[0].feature == "perfect_cat"
    assert sel.rankings_[0].information_gain == pytest.approx(1.0, abs=1e-5)
    assert sel.rankings_[-1].feature == "constant_col"
    assert sel.rankings_[-1].information_gain == pytest.approx(0.0)

    weights = sel.get_selected_weights(normalize=True)
    assert np.isclose(weights.sum(), 1.0)
    assert weights[0] > weights[1]

    ranking_json = sel.save_rankings(tmp_path / "rankings.json")
    assert ranking_json.exists()

    model_path = sel.save(tmp_path / "ig.joblib")
    loaded = InformationGainSelector.load(model_path)
    assert loaded.selected_features_ == sel.selected_features_

    plot_path = plot_information_gain(sel, tmp_path / "ig.png")
    assert plot_path.exists() and plot_path.stat().st_size > 0


def test_pca_reducer_variance_threshold_and_persistence(tmp_path) -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(0, 1, size=(100, 2))
    # 5 correlated features driven by 2 latent factors
    X = np.column_stack(
        [
            base[:, 0],
            base[:, 0] * 0.95 + rng.normal(0, 0.05, 100),
            base[:, 1],
            base[:, 1] * 0.92 + rng.normal(0, 0.05, 100),
            rng.normal(0, 0.01, 100),
        ]
    )
    X_std = (X - X.mean(axis=0)) / X.std(axis=0)

    pca = PCAReducer(variance_threshold=0.95)
    Z = pca.fit_transform(X_std)
    assert Z.shape[0] == 100
    assert pca.n_components_ < 5
    assert pca.cumulative_variance_ratio_[-1] >= 0.95

    summary = pca.summary_table()
    assert len(summary) == pca.n_components_

    saved = pca.save(tmp_path / "pca.joblib")
    loaded = PCAReducer.load(saved)
    assert np.allclose(loaded.transform(X_std), Z)

    plot_path = plot_pca_variance(pca, tmp_path / "pca.png")
    assert plot_path.exists() and plot_path.stat().st_size > 0
