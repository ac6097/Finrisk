"""Model service: loads the persisted artefacts once and prices a single loan application."""
from __future__ import annotations

import joblib
import numpy as np

from src.features.inference import build_inference_frame
from src.finance.pricing import PricingAssumptions, annualize_pd_from_hazard, price_amortizing_loan, single_period_rate
from src.utils.io import load_json, project_path

RISK_BANDS = [(0.03, "低"), (0.08, "中低"), (0.20, "中高"), (1.01, "高")]


class PricingService:
    """Wraps the trained pipeline, the probability calibrator and the pricing module."""

    def __init__(self, model=None, calibrator=None, metadata: dict | None = None):
        self.metadata = metadata if metadata is not None else load_json("models/production/metadata.json")
        self.pipeline = model if model is not None else joblib.load(project_path("models/production/model.joblib"))
        self.calibrator = (
            calibrator if calibrator is not None else joblib.load(project_path("models/production/calibrator.joblib"))
        )
        self.features: list[str] = list(self.metadata["features"])
        pricing = self.metadata["pricing"]["pricing"]
        self.pricing_block = pricing
        self.base_lgd = float(self.metadata["lgd"]["mean"])
        self.lgd_by_term = {int(k): float(v) for k, v in self.metadata["lgd"]["by_term"].items()}

    # ------------------------------------------------------------------
    def assumptions(self, term_months: int, lgd: float) -> PricingAssumptions:
        return PricingAssumptions(
            funding_cost_annual=float(self.pricing_block["funding_cost_annual"]),
            operating_cost_rate=float(self.pricing_block["operating_cost_rate"]),
            target_profit_rate=float(self.pricing_block["target_profit_rate"]),
            lgd=float(lgd),
            term_months=int(term_months),
            min_annual_rate=float(self.pricing_block["annual_rate_bounds"][0]),
            max_annual_rate=float(self.pricing_block["annual_rate_bounds"][1]),
            tolerance=float(self.pricing_block["solver_tolerance"]),
        )

    def predict_pd(self, frame) -> tuple[float, float]:
        raw = float(self.pipeline.predict_proba(frame)[:, 1][0])
        calibrated = float(self.calibrator.transform(np.array([raw]))[0])
        return raw, calibrated

    def predict(self, payload: dict) -> dict:
        frame = build_inference_frame(payload, self.features)
        raw_pd, pd_calibrated = self.predict_pd(frame)
        term = int(payload.get("term_months") or 36)
        lgd = self.lgd_by_term.get(term, self.base_lgd)
        assumptions = self.assumptions(term, lgd)
        principal = float(payload["loan_amnt"])
        result = price_amortizing_loan(principal, pd_calibrated, assumptions, term_months=term)
        single = single_period_rate(
            pd_calibrated,
            lgd,
            assumptions.funding_cost_annual,
            assumptions.operating_cost_rate,
            assumptions.target_profit_rate,
        )
        metrics = self.metadata["metrics"]["test_calibrated"]
        return {
            "status": result["status"],
            "message": result["message"],
            "annual_rate": result["annual_rate"],
            "monthly_payment": result["monthly_payment"],
            "pd": pd_calibrated,
            "pd_raw": raw_pd,
            "expected_loss": result["expected_loss"],
            "ead": principal,
            "lgd": lgd,
            "term_months": term,
            "annual_default_probability": annualize_pd_from_hazard(result["monthly_hazard"], 12),
            "monthly_hazard": result["monthly_hazard"],
            "risk_band": risk_band(pd_calibrated),
            "single_period_rate": float(single),
            "assumptions": {
                "funding_cost_annual": assumptions.funding_cost_annual,
                "operating_cost_rate": assumptions.operating_cost_rate,
                "target_profit_rate": assumptions.target_profit_rate,
                "lgd": lgd,
                "term_months": term,
                "rate_bounds": [assumptions.min_annual_rate, assumptions.max_annual_rate],
                "hazard_assumption": "恒定月度违约风险率",
            },
            "model": {
                "name": self.metadata["model_label"],
                "calibration": self.metadata["calibration"]["label"],
                "roc_auc": float(metrics["roc_auc"]),
                "ks": float(metrics["ks"]),
                "version": self.metadata["created_at"],
            },
        }


def risk_band(pd_value: float) -> str:
    for threshold, label in RISK_BANDS:
        if pd_value < threshold:
            return label
    return "高"
