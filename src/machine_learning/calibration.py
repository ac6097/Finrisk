"""Probability calibration for credit PD (Platt scaling / isotonic regression)."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.machine_learning.metrics import calibration_table, compute_metrics

CALIBRATION_LABELS = {
    "uncalibrated": "未校准",
    "platt": "Platt Scaling",
    "isotonic": "Isotonic Regression",
}


class ProbabilityCalibrator:
    """Serialisable probability calibrator fitted on validation data only."""

    def __init__(self, method: str = "uncalibrated"):
        if method not in CALIBRATION_LABELS:
            raise ValueError(f"unknown calibration method {method}")
        self.method = method
        self.model = None
        self.n_fit = 0

    def fit(self, probabilities: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
        y = np.asarray(y_true).astype(int)
        self.n_fit = int(len(y))
        if self.method == "platt":
            z = logit(p).reshape(-1, 1)
            self.model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(z, y)
        elif self.method == "isotonic":
            self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return self

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        p = np.asarray(probabilities, dtype=float)
        if self.method == "uncalibrated":
            return np.clip(p, 1e-6, 1 - 1e-6)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        if self.method == "platt":
            z = logit(p).reshape(-1, 1)
            return np.clip(self.model.predict_proba(z)[:, 1], 1e-6, 1 - 1e-6)
        return np.clip(self.model.predict(p), 1e-6, 1 - 1e-6)

    def describe(self) -> dict:
        info = {"method": self.method, "label": CALIBRATION_LABELS[self.method], "n_fit": self.n_fit}
        if self.method == "platt" and self.model is not None:
            info["coef"] = float(self.model.coef_[0][0])
            info["intercept"] = float(self.model.intercept_[0])
        if self.method == "isotonic" and self.model is not None:
            info["n_knots"] = int(len(self.model.f_).__int__())
        return info


def evaluate_calibration(
    y_true: np.ndarray,
    raw_probabilities: np.ndarray,
    calibrator: ProbabilityCalibrator,
    bins: int = 10,
) -> tuple[dict, "object"]:
    """Return metric dict + calibration table for one calibration option."""
    calibrated = calibrator.transform(raw_probabilities)
    metrics = compute_metrics(y_true, calibrated, threshold=0.5, bins=bins)
    metrics.update(
        {
            "calibration_method": calibrator.method,
            "calibration_label": CALIBRATION_LABELS[calibrator.method],
            "n_calibration_fit": calibrator.n_fit,
        }
    )
    table = calibration_table(np.asarray(y_true), calibrated, bins=bins)
    table["calibration_method"] = calibrator.method
    return metrics, table
