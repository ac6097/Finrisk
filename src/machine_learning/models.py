"""Model zoo and compact hyper-parameter search used in E03."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features.preprocess import build_preprocessor
from src.machine_learning.metrics import compute_metrics

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}
LINEAR_MODELS = {"logistic_regression"}


def build_estimator(name: str, params: dict[str, Any], seed: int, n_jobs: int):
    if name == "logistic_regression":
        return LogisticRegression(random_state=seed, n_jobs=n_jobs, **params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **params)
    if name == "xgboost":
        return XGBClassifier(
            random_state=seed,
            n_jobs=n_jobs,
            tree_method="hist",
            eval_metric="logloss",
            verbosity=0,
            **params,
        )
    if name == "lightgbm":
        return LGBMClassifier(
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
            force_col_wise=True,
            **params,
        )
    raise ValueError(f"unknown model {name}")


def build_pipeline(
    name: str,
    params: dict[str, Any],
    features: list[str],
    feature_cfg: dict,
    seed: int,
    n_jobs: int,
) -> Pipeline:
    preprocessor = build_preprocessor(
        features,
        model_kind="linear" if name in LINEAR_MODELS else "tree",
        winsorize_quantiles=tuple(feature_cfg["winsorize_quantiles"]),
        onehot_min_frequency=float(feature_cfg["onehot_min_frequency"]),
        add_missing_indicator=bool(feature_cfg["add_missing_indicator"]),
    )
    estimator = build_estimator(
        name,
        {key.replace("clf__", ""): value for key, value in params.items()},
        seed,
        n_jobs,
    )
    return Pipeline([("prep", preprocessor), ("clf", estimator)])


def pipeline_from_metadata(metadata: dict, features: list[str], model_cfg: dict | None = None) -> Pipeline:
    """Rebuild an untrained pipeline from saved metadata (used by E04/E05 and by tests)."""
    training_cfg = model_cfg or load_training_config()
    params = {f"clf__{key}": value for key, value in metadata["params"].items()}
    return build_pipeline(
        metadata["model_name"],
        params,
        features,
        training_cfg["features"],
        int(metadata["training"]["seed"]),
        int(training_cfg["resources"]["n_jobs_trees"]),
    )


def load_training_config() -> dict:
    from src.utils.io import load_config

    return load_config("training")


def sample_candidates(grid: dict[str, list], n_iter: int, seed: int) -> list[dict]:
    full = list(ParameterGrid(grid))
    if n_iter <= 0 or n_iter >= len(full):
        return full
    return list(ParameterSampler(grid, n_iter=n_iter, random_state=seed))


def search_model(
    name: str,
    grid: dict[str, list],
    features: list[str],
    feature_cfg: dict,
    train: tuple[pd.DataFrame, np.ndarray],
    select: tuple[pd.DataFrame, np.ndarray],
    n_iter: int,
    seed: int,
    n_jobs: int,
    log_prefix: str = "",
) -> tuple[Pipeline, dict, pd.DataFrame]:
    """Random search over a compact grid, evaluated on the validation selection subset only."""
    X_train, y_train = train
    X_select, y_select = select
    candidates = sample_candidates(grid, n_iter, seed)
    rows = []
    best_pipeline, best_auc, best_params = None, -np.inf, None
    for index, params in enumerate(candidates, start=1):
        pipeline = build_pipeline(name, params, features, feature_cfg, seed, n_jobs)
        started = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_seconds = time.perf_counter() - started
        start_infer = time.perf_counter()
        probabilities = pipeline.predict_proba(X_select)[:, 1]
        infer_seconds = time.perf_counter() - start_infer
        metrics = compute_metrics(y_select, probabilities)
        row = {
            "model": name,
            "trial": index,
            "params": {k.replace("clf__", ""): v for k, v in params.items()},
            **{k: metrics[k] for k in ["roc_auc", "pr_auc", "ks", "brier", "log_loss", "accuracy", "f1"]},
            "train_seconds": train_seconds,
            "inference_seconds": infer_seconds,
            "n_scored": int(len(y_select)),
        }
        rows.append(row)
        print(
            f"{log_prefix}{name} trial {index}/{len(candidates)} auc={metrics['roc_auc']:.4f} "
            f"ks={metrics['ks']:.4f} brier={metrics['brier']:.4f} ({train_seconds:.1f}s)",
            flush=True,
        )
        if metrics["roc_auc"] > best_auc:
            best_auc, best_pipeline, best_params = metrics["roc_auc"], pipeline, params
    assert best_pipeline is not None
    log = pd.DataFrame(rows)
    return best_pipeline, {"params": best_params, "roc_auc": float(best_auc)}, log
