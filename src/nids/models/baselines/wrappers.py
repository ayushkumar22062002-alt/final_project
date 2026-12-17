"""Baseline ML model wrappers with uniform fit/predict/predict_proba interface."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier


class LabelEncodedMLP:
    """MLPClassifier wrapper that encodes string labels cleanly for early_stopping."""

    def __init__(self, **mlp_kwargs: Any) -> None:
        self.mlp_kwargs = mlp_kwargs
        self._le = LabelEncoder()
        self._mlp = MLPClassifier(**mlp_kwargs)
        self.classes_: np.ndarray = np.array([], dtype=object)

    def fit(self, X: np.ndarray, y: np.ndarray) -> LabelEncodedMLP:
        y_enc = self._le.fit_transform(np.asarray(y).astype(str))
        self.classes_ = self._le.classes_
        self._mlp.fit(X, y_enc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = self._mlp.predict(X)
        return self._le.inverse_transform(idx)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._mlp.predict_proba(X)


def build_baseline_models(
    random_seed: int = 42,
    svm_mode: str = "rbf_nystroem",
) -> dict[str, tuple[Any, dict[str, Any]]]:
    """Construct all 5 baseline ML classifiers with documented hyperparameters.

    Returns a mapping of model_name -> (estimator, hyperparameter_dict).
    """
    dt_params = {"max_depth": 20, "min_samples_split": 5, "random_state": random_seed}
    rf_params = {
        "n_estimators": 100,
        "max_depth": 24,
        "min_samples_split": 4,
        "n_jobs": -1,
        "random_state": random_seed,
    }
    nb_params = {"var_smoothing": 1e-9}
    mlp_params = {
        "hidden_layer_sizes": (128, 64),
        "activation": "relu",
        "max_iter": 60,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "batch_size": "auto",
        "random_state": random_seed,
    }

    if svm_mode == "rbf_exact":
        svm_estimator: Any = SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=random_seed,
        )
        svm_params = {"svm_mode": "rbf_exact", "kernel": "rbf", "C": 1.0}
    elif svm_mode == "linear":
        svm_estimator = CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=5000, random_state=random_seed),
            cv=3,
        )
        svm_params = {"svm_mode": "linear", "C": 1.0, "calibrated_cv": 3}
    elif svm_mode == "rbf_nystroem":
        svm_estimator = Pipeline(
            steps=[
                ("nystroem", Nystroem(kernel="rbf", n_components=300, random_state=random_seed)),
                (
                    "svc",
                    CalibratedClassifierCV(
                        LinearSVC(C=1.0, max_iter=5000, random_state=random_seed),
                        cv=3,
                    ),
                ),
            ]
        )
        svm_params = {
            "svm_mode": "rbf_nystroem",
            "nystroem_components": 300,
            "C": 1.0,
            "calibrated_cv": 3,
        }
    else:
        raise ValueError(f"Unsupported svm_mode: {svm_mode!r}")

    return {
        "Decision Tree": (DecisionTreeClassifier(**dt_params), dt_params),
        "Random Forest": (RandomForestClassifier(**rf_params), rf_params),
        "SVM": (svm_estimator, svm_params),
        "Naive Bayes": (GaussianNB(**nb_params), nb_params),
        "MLP": (LabelEncodedMLP(**mlp_params), mlp_params),
    }
