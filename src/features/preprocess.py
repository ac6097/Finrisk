"""Shared preprocessing pipeline (fitted on the training split only and persisted with the model)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.spec import CATEGORICAL_FEATURES, MISSING_CATEGORY


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip numeric features to train-set quantiles (outlier control fitted on train only)."""

    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.lower_bounds_ = frame.quantile(self.lower_quantile).to_numpy(dtype=float)
        self.upper_bounds_ = frame.quantile(self.upper_quantile).to_numpy(dtype=float)
        self.upper_bounds_ = np.maximum(self.lower_bounds_, self.upper_bounds_)
        return self

    def transform(self, X):
        frame = pd.DataFrame(X, columns=self.feature_names_in_)
        values = frame.to_numpy(dtype=float)
        values = np.clip(values, self.lower_bounds_, self.upper_bounds_)
        return pd.DataFrame(values, columns=self.feature_names_in_, index=frame.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


def build_preprocessor(
    features: list[str],
    model_kind: str = "tree",
    winsorize_quantiles: tuple[float, float] = (0.01, 0.99),
    onehot_min_frequency: float = 0.002,
    add_missing_indicator: bool = True,
) -> ColumnTransformer:
    """Build the shared preprocessing ColumnTransformer.

    ``model_kind='linear'`` adds standardisation after imputation (needed for Logit / logistic
    regression), ``model_kind='tree'`` keeps raw values so that tree splits stay interpretable.
    Imputation medians, winsorisation bounds, missing indicators and one-hot vocabularies are
    all learned from the training split only.
    """
    categorical = [f for f in features if f in CATEGORICAL_FEATURES]
    numeric = [f for f in features if f not in CATEGORICAL_FEATURES]

    numeric_steps: list[tuple[str, object]] = [
        ("winsor", Winsorizer(winsorize_quantiles[0], winsorize_quantiles[1])),
        ("impute", SimpleImputer(strategy="median", add_indicator=add_missing_indicator)),
    ]
    if model_kind == "linear":
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)

    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=onehot_min_frequency,
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
