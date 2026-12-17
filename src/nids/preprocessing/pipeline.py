"""Leak-free preprocessing pipeline fitted strictly on training data."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

from nids.preprocessing.cleaner import replace_infinite_with_nan


class NIDSPreprocessor:
    """Train-fitted preprocessor for missing/inf handling, encoding, and scaling."""

    def __init__(
        self,
        categorical_cols: list[str],
        numerical_cols: list[str],
        categorical_encoding: Literal["onehot", "ordinal"] = "onehot",
        scaler_type: Literal["standard", "minmax"] = "standard",
        imputation_strategy: Literal["median", "mean"] = "median",
    ) -> None:
        self.categorical_cols = list(categorical_cols)
        self.numerical_cols = list(numerical_cols)
        self.categorical_encoding = categorical_encoding
        self.scaler_type = scaler_type
        self.imputation_strategy = imputation_strategy
        self._transformer: ColumnTransformer | None = None
        self.output_feature_names_: list[str] = []
        self.is_fitted_: bool = False

    def _build_transformer(self) -> ColumnTransformer:
        scaler = StandardScaler() if self.scaler_type == "standard" else MinMaxScaler()
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy=self.imputation_strategy)),
                ("scaler", scaler),
            ]
        )

        transformers: list[tuple[str, Pipeline, list[str]]] = [
            ("num", num_pipe, self.numerical_cols)
        ]

        if self.categorical_cols:
            if self.categorical_encoding == "onehot":
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                cat_steps = [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", encoder),
                ]
            elif self.categorical_encoding == "ordinal":
                encoder = OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                )
                cat_scaler = StandardScaler() if self.scaler_type == "standard" else MinMaxScaler()
                cat_steps = [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", encoder),
                    ("scaler", cat_scaler),
                ]
            else:
                raise ValueError(f"Unsupported categorical_encoding: {self.categorical_encoding!r}")
            transformers.append(("cat", Pipeline(steps=cat_steps), self.categorical_cols))

        return ColumnTransformer(transformers=transformers, remainder="drop")

    def _prepare_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        required = self.numerical_cols + self.categorical_cols
        missing = [c for c in required if c not in X.columns]
        if missing:
            raise ValueError(f"Input DataFrame missing required columns: {missing}")
        return replace_infinite_with_nan(X[required], self.numerical_cols)

    def fit(self, X_train: pd.DataFrame) -> NIDSPreprocessor:
        """Fit imputers, encoders, and scalers strictly on X_train."""
        clean_X = self._prepare_frame(X_train)
        self._transformer = self._build_transformer()
        self._transformer.fit(clean_X)

        names: list[str] = list(self.numerical_cols)
        if self.categorical_cols:
            cat_pipe = self._transformer.named_transformers_["cat"]
            enc = cat_pipe.named_steps["encoder"]
            if self.categorical_encoding == "onehot":
                names.extend(enc.get_feature_names_out(self.categorical_cols).tolist())
            else:
                names.extend(self.categorical_cols)
        self.output_feature_names_ = names
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform a split using parameters learned exclusively from training data."""
        if not self.is_fitted_ or self._transformer is None:
            raise RuntimeError("NIDSPreprocessor must be fitted before calling transform().")
        clean_X = self._prepare_frame(X)
        arr = self._transformer.transform(clean_X)
        return np.asarray(arr, dtype=np.float64)

    def fit_transform(self, X_train: pd.DataFrame) -> np.ndarray:
        """Fit on X_train and return transformed X_train."""
        return self.fit(X_train).transform(X_train)

    def save(self, path: str | Path) -> Path:
        """Persist fitted preprocessor to disk."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> NIDSPreprocessor:
        """Load a previously fitted preprocessor from disk."""
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected NIDSPreprocessor, got {type(obj).__name__}")
        return obj
