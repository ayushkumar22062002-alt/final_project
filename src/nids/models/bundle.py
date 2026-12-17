"""Self-contained inference bundle for reproducible predictions and explainability."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from nids.features.information_gain import InformationGainSelector
from nids.features.pca_reducer import PCAReducer
from nids.models.knn.classifiers import _BaseCustomKNN
from nids.preprocessing.pipeline import NIDSPreprocessor


@dataclass
class NIDSModelBundle:
    """Bundled fitted pipeline (IG -> Preprocessor -> optional PCA -> Estimator) + metadata."""

    model_id: str
    model_name: str
    dataset_name: str
    classification_mode: str
    sample_mode: str
    use_pca: bool
    is_probability_calibrated: bool
    raw_feature_columns: list[str]
    classes: list[str]
    ig_selector: InformationGainSelector
    preprocessor: NIDSPreprocessor
    pca_reducer: PCAReducer | None
    estimator: Any
    reference_X: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    reference_y: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=object))
    metrics_summary: dict[str, Any] = field(default_factory=dict)

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        """Apply train-fitted IG selection, preprocessing, and optional PCA to raw input DataFrame."""
        X_sel = self.ig_selector.transform(df[self.raw_feature_columns])
        X_scaled = self.preprocessor.transform(X_sel)
        if self.use_pca and self.pca_reducer is not None:
            return self.pca_reducer.transform(X_scaled)
        return X_scaled

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (predicted_labels, class_scores_or_probabilities) for raw input DataFrame."""
        X_mat = self.transform_features(df)
        preds = np.asarray(self.estimator.predict(X_mat)).astype(str)
        if hasattr(self.estimator, "predict_proba"):
            probs = np.asarray(self.estimator.predict_proba(X_mat), dtype=np.float64)
        else:
            probs = np.zeros((len(preds), len(self.classes)), dtype=np.float64)
            for idx, p in enumerate(preds):
                if p in self.classes:
                    probs[idx, self.classes.index(p)] = 1.0
        return preds, probs

    def explain_single(self, row_df: pd.DataFrame, max_neighbors: int = 5) -> dict[str, Any]:
        """Predict a single sample and return IG feature evidence + nearest training examples."""
        if len(row_df) != 1:
            raise ValueError("explain_single expects a single-row DataFrame.")
        X_mat = self.transform_features(row_df)
        pred_label = str(self.estimator.predict(X_mat)[0])
        if hasattr(self.estimator, "predict_proba"):
            proba_arr = np.asarray(self.estimator.predict_proba(X_mat), dtype=np.float64)
        else:
            proba_arr = np.zeros((1, len(self.classes)), dtype=np.float64)
            if pred_label in self.classes:
                proba_arr[0, self.classes.index(pred_label)] = 1.0

        est_classes = (
            [str(c) for c in self.estimator.classes_]
            if hasattr(self.estimator, "classes_")
            else self.classes
        )
        score_map = {
            cls: round(float(proba_arr[0, i]), 6) for i, cls in enumerate(est_classes)
        }

        chosen_k: int | None = None
        entropy_bits: float | None = None
        neighbors: list[dict[str, Any]] = []

        if isinstance(self.estimator, _BaseCustomKNN):
            ev = self.estimator.predict_with_evidence(X_mat, max_evidence_neighbors=max_neighbors)[0]
            chosen_k = ev.chosen_k
            entropy_bits = ev.entropy_bits
            neighbors = ev.neighbors
        elif len(self.reference_X) > 0:
            k_ref = min(max_neighbors, len(self.reference_X))
            nn = NearestNeighbors(n_neighbors=k_ref, metric="euclidean")
            nn.fit(self.reference_X)
            dists, idxs = nn.kneighbors(X_mat, n_neighbors=k_ref, return_distance=True)
            neighbors = [
                {
                    "train_index": int(idxs[0][j]),
                    "label": str(self.reference_y[idxs[0][j]]),
                    "distance": round(float(dists[0][j]), 6),
                }
                for j in range(k_ref)
            ]

        row_dict = row_df.iloc[0].to_dict()
        top_ig_evidence = [
            {
                "rank": item.rank,
                "feature": item.feature,
                "information_gain": item.information_gain,
                "sample_value": (
                    float(row_dict[item.feature])
                    if isinstance(row_dict.get(item.feature), (int, float, np.number))
                    else str(row_dict.get(item.feature))
                ),
            }
            for item in self.ig_selector.rankings_[:8]
        ]

        return {
            "predicted_class": pred_label,
            "scores": score_map,
            "score_type": "calibrated_probability"
            if self.is_probability_calibrated
            else "uncalibrated_score",
            "chosen_k": chosen_k,
            "neighborhood_entropy_bits": entropy_bits,
            "top_ig_feature_evidence": top_ig_evidence,
            "nearest_training_examples": neighbors,
        }

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, dest, compress=1)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> NIDSModelBundle:
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected NIDSModelBundle, got {type(obj).__name__}")
        return obj
