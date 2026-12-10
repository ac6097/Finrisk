"""Exact TreeSHAP values computed with the native gradient-boosting backends.

The ``shap`` package cannot be installed in the current offline environment, therefore the exact
TreeSHAP algorithm (Lundberg et al., 2017) is invoked through LightGBM's ``pred_contrib`` /
XGBoost's ``pred_contribs``, which implement the same additive feature attribution. All plotting is
implemented locally with matplotlib.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.spec import CATEGORICAL_FEATURES


def _strip(name: str) -> str:
    for prefix in ("num__", "cat__"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def transformed_matrix(pipeline, frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Apply the persisted preprocessing pipeline and return (matrix, raw feature-name map)."""
    preprocessor = pipeline.named_steps["prep"]
    matrix = preprocessor.transform(frame)
    matrix = np.asarray(matrix, dtype=np.float64)
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    return matrix, names


def attribute_to_raw(names: list[str], categorical: list[str]) -> dict[str, str]:
    """Map every encoded column to the raw financial feature that generated it."""
    mapping: dict[str, str] = {}
    ordered = sorted(categorical, key=len, reverse=True)
    for name in names:
        stripped = _strip(name)
        if "missingindicator" in stripped:
            # missing-indicator contributions are attributed to the underlying financial feature
            target = stripped.split("missingindicator_")[-1]
            mapping[name] = target
            continue
        matched = None
        for feature in ordered:
            if stripped == feature or stripped.startswith(f"{feature}_"):
                matched = feature
                break
        mapping[name] = matched or stripped
    return mapping


def tree_shap(pipeline, matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Return exact SHAP values (without the base value column) and the model expectation."""
    estimator = pipeline.named_steps["clf"]
    model_name = type(estimator).__name__
    if model_name == "LGBMClassifier":
        contributions = estimator.booster_.predict(matrix, pred_contrib=True)
        return np.asarray(contributions[:, :-1]), float(np.mean(contributions[:, -1]))
    if model_name == "XGBClassifier":
        import xgboost as xgb

        booster = estimator.get_booster()
        contributions = booster.predict(xgb.DMatrix(matrix), pred_contribs=True)
        base = float(np.mean(contributions[:, -1]))
        return np.asarray(contributions[:, :-1]), base
    raise TypeError(f"当前模型 {model_name} 不支持原生 TreeSHAP，请在 E03 选择 LightGBM/XGBoost 作为解释对象")


def aggregate(shap_values: np.ndarray, names: list[str], mapping: dict[str, str]) -> pd.DataFrame:
    """Aggregate one-hot / missing-indicator columns back to raw financial features."""
    frame = pd.DataFrame(shap_values, columns=names)
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(mapping[name], []).append(name)
    aggregated = pd.DataFrame({raw: frame[columns].sum(axis=1) for raw, columns in groups.items()})
    return aggregated


def global_importance(aggregated: pd.DataFrame) -> pd.DataFrame:
    importance = (
        pd.DataFrame(
            {
                "feature": aggregated.columns,
                "mean_abs_shap": aggregated.abs().mean().to_numpy(),
                "mean_shap": aggregated.mean().to_numpy(),
                "share": aggregated.abs().mean().to_numpy() / aggregated.abs().mean().sum(),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance["rank"] = np.arange(1, len(importance) + 1)
    return importance


def raw_feature_values(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Feature values aligned with the aggregated SHAP frame (categoricals as ordered codes)."""
    values = pd.DataFrame(index=range(len(frame)))
    for feature in features:
        if feature not in frame.columns:
            values[feature] = np.nan
            continue
        series = frame[feature]
        if feature in CATEGORICAL_FEATURES:
            codes = pd.Categorical(series.astype(str)).codes.astype(float)
            values[feature] = codes
        else:
            values[feature] = pd.to_numeric(series, errors="coerce").to_numpy()
    return values
