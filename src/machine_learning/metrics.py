"""Credit-risk evaluation metrics shared by E03 / E06 / E07."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic = max(TPR - FPR) over the ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(y_prob, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    total = len(y_true)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= low) & (y_prob <= high)
        if mask.sum() == 0:
            continue
        error += mask.sum() / total * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(error)


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> pd.DataFrame:
    edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, bins + 1)))
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= low) & (y_prob <= high)
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin_low": float(low),
                "bin_high": float(high),
                "n": int(mask.sum()),
                "mean_predicted_pd": float(y_prob[mask].mean()),
                "observed_default_rate": float(y_true[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    bins: int = 10,
) -> dict:
    """Full metric set with an explicit probability-threshold definition."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_prob = np.clip(y_prob, 1e-6, 1 - 1e-6)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "default_rate": float(y_true.mean()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "ks": ks_statistic(y_true, y_prob),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob, bins),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "mean_predicted_pd": float(y_prob.mean()),
    }


def ks_curve(y_true: np.ndarray, y_score: np.ndarray, bins: int = 100) -> pd.DataFrame:
    """Population-bucket KS curve (decile/percentile based) for plotting."""
    frame = pd.DataFrame({"y": y_true, "p": y_score})
    frame["bucket"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False) + 1
    grouped = frame.groupby("bucket").agg(n=("y", "size"), events=("y", "sum"), mean_pd=("p", "mean"))
    grouped["cum_n"] = grouped["n"].cumsum()
    grouped["cum_events"] = grouped["events"].cumsum()
    grouped["cum_bad_rate"] = grouped["cum_events"] / grouped["cum_n"]
    grouped["cum_good_rate"] = (grouped["cum_n"] - grouped["cum_events"]) / grouped["cum_n"]
    grouped["ks"] = grouped["cum_bad_rate"] - grouped["cum_good_rate"]
    return grouped.reset_index()


def decile_lift(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y": y_true, "p": y_prob})
    frame["risk_band"] = pd.qcut(frame["p"].rank(method="first", ascending=False), bins, labels=False) + 1
    table = frame.groupby("risk_band").agg(n=("y", "size"), defaults=("y", "sum"), mean_pd=("p", "mean"))
    table["observed_rate"] = table["defaults"] / table["n"]
    table["lift"] = table["observed_rate"] / frame["y"].mean()
    return table.reset_index()


def confusion_frame(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
        index=["实际未违约", "实际违约"],
        columns=["预测未违约", "预测违约"],
    )
