"""E06 - probability calibration, credit risk quantification and loan risk pricing.

Pipeline: calibrated PD (from E03) -> EL = PD x LGD x EAD -> single-period rate -> amortising
cash-flow rate. All pricing assumptions live in ``configs/pricing.yaml`` and in the production
metadata, so the API uses exactly the same parameters as this experiment.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.finance.pricing import (
    PricingAssumptions,
    annualize_pd_from_hazard,
    monthly_hazard_from_lifetime_pd,
    price_amortizing_loan,
    price_amortizing_loans_batch,
    price_curve,
    single_period_rate,
)
from src.machine_learning.calibration import ProbabilityCalibrator
from src.machine_learning.metrics import calibration_table, compute_metrics
from src.utils.io import banner, load_config, load_json, project_path, save_json, save_table

PD_GRID = np.round(np.arange(0.01, 0.401, 0.01), 4)


def _assumptions(pricing_cfg: dict, lgd: float, term: int) -> PricingAssumptions:
    block = pricing_cfg["pricing"]
    return PricingAssumptions(
        funding_cost_annual=float(block["funding_cost_annual"]),
        operating_cost_rate=float(block["operating_cost_rate"]),
        target_profit_rate=float(block["target_profit_rate"]),
        lgd=float(lgd),
        term_months=int(term),
        min_annual_rate=float(block["annual_rate_bounds"][0]),
        max_annual_rate=float(block["annual_rate_bounds"][1]),
        tolerance=float(block["solver_tolerance"]),
    )


def _calibration_analysis(predictions_val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    calibrate = predictions_val[predictions_val["validation_part"] == "calibrate"]
    evaluate = predictions_val[predictions_val["validation_part"] == "evaluate"]
    rows, curves = [], []
    for method in ["uncalibrated", "platt", "isotonic"]:
        calibrator = ProbabilityCalibrator(method).fit(
            calibrate["pd_raw"].to_numpy(), calibrate["default"].to_numpy()
        )
        calibrated = calibrator.transform(evaluate["pd_raw"].to_numpy())
        metrics = compute_metrics(evaluate["default"].to_numpy(), calibrated)
        rows.append(
            {
                "method": method,
                **{k: metrics[k] for k in ["brier", "log_loss", "ece", "roc_auc", "ks", "mean_predicted_pd", "default_rate"]},
            }
        )
        table = calibration_table(evaluate["default"].to_numpy(), calibrated, bins=12)
        table["method"] = method
        curves.append(table)
    comparison = pd.DataFrame(rows)
    save_table(comparison.round(6), "results/tables/T08_calibration.csv")
    curve_frame = pd.concat(curves, ignore_index=True)
    save_table(curve_frame.round(6), "results/tables/T08b_calibration_curve.csv")
    return comparison, curve_frame, str(comparison.sort_values("brier").iloc[0]["method"])


def _pd_term_structure(metadata: dict, features_for_model: list[str], sample_size: int = 20000) -> pd.DataFrame:
    """PD term structure: same lifetime PD implies very different 1-year PD for 36m vs 60m loans."""
    from src.features.dataset import load_loans
    from src.features.spec import feature_matrix

    model = joblib.load(project_path("models/production/model.joblib"))
    calibrator = joblib.load(project_path("models/production/calibrator.joblib"))
    frame = load_loans().sample(sample_size, random_state=42)
    probabilities = calibrator.transform(model.predict_proba(feature_matrix(frame, features_for_model))[:, 1])
    frame = frame.assign(pd_calibrated=probabilities)
    grouped = frame.groupby("term_months")["pd_calibrated"].agg(["size", "mean"]).reset_index()
    grouped = grouped.rename(columns={"size": "n_loans", "mean": "mean_pd"})
    grouped["monthly_hazard"] = [
        monthly_hazard_from_lifetime_pd(p, int(t)) for p, t in zip(grouped["mean_pd"], grouped["term_months"])
    ]
    grouped["implied_annual_pd"] = [annualize_pd_from_hazard(h, 12) for h in grouped["monthly_hazard"]]
    grouped["lifecycle_pd"] = grouped["mean_pd"]
    grouped["sample"] = f"全样本随机 {sample_size:,} 笔（含训练期，仅用于展示期限折算机制）"
    return grouped


def run_experiment() -> dict:
    pricing_cfg = load_config("pricing")
    metadata = load_json("models/production/metadata.json")
    lgd_info = load_json("data/processed/lgd_reference.json")
    predictions_val = pd.read_parquet(project_path("results/metrics/predictions_validation.parquet"))
    predictions_test = pd.read_parquet(project_path("results/metrics/predictions_test.parquet"))
    print(banner("E06 概率校准、信用风险量化与贷款风险定价"))

    calibration_comparison, calibration_curves, selected_calibration = _calibration_analysis(predictions_val)
    deployed_calibrator = joblib.load(project_path("models/production/calibrator.joblib"))
    print(f"部署校准器：{metadata['calibration']['label']}；E06 验证集复核最优：{selected_calibration}")

    pd_test = predictions_test["pd_calibrated"].to_numpy()
    term_test = predictions_test["term_months"].to_numpy(dtype=int)
    ead_test = predictions_test["loan_amnt"].to_numpy(dtype=float)
    base_lgd = float(lgd_info["mean"])
    lgd_by_term = {int(k): float(v) for k, v in lgd_info["by_term"].items()}
    lgd_test = np.array([lgd_by_term.get(int(t), base_lgd) for t in term_test])
    el_test = pd_test * lgd_test * ead_test

    el_summary = pd.DataFrame(
        [
            {"statistic": "贷款笔数", "value": len(pd_test)},
            {"statistic": "EAD 合计（美元）", "value": float(ead_test.sum())},
            {"statistic": "平均 PD", "value": float(pd_test.mean())},
            {"statistic": "加权平均 PD（按 EAD 权重）", "value": float(np.average(pd_test, weights=ead_test))},
            {"statistic": "基准 LGD（历史估计）", "value": base_lgd},
            {"statistic": "预期信用损失合计（美元）", "value": float(el_test.sum())},
            {"statistic": "EL / EAD", "value": float(el_test.sum() / ead_test.sum())},
            {"statistic": "实际违约率（事后）", "value": float(predictions_test["default"].mean())},
        ]
    )
    save_table(el_summary, "results/tables/T08c_expected_loss.csv")
    print(el_summary.to_string(index=False))

    lgd_sensitivity = _lgd_sensitivity(pricing_cfg, pd_test, ead_test, base_lgd)
    save_table(lgd_sensitivity.round(6), "results/tables/T08d_lgd_sensitivity.csv")

    curves, cost_curves, term_curves = _pricing_curves(pricing_cfg, base_lgd)
    loan_pricing, comparison = _loan_level_pricing(
        predictions_test, pd_test, term_test, ead_test, lgd_test, el_test, pricing_cfg, lgd_by_term, base_lgd
    )
    save_table(comparison, "results/tables/T08e_simulated_vs_historical.csv")

    hazard_table = _pd_term_structure(metadata, features_for_model=metadata["features"])
    save_table(hazard_table.round(6), "results/tables/T08f_pd_term_structure.csv")

    summary = {
        "experiment": "E06_risk_pricing",
        "calibration": {
            "comparison": calibration_comparison.to_dict(orient="records"),
            "selected_on_validation": selected_calibration,
            "deployed": metadata["calibration"],
        },
        "lgd": lgd_info,
        "expected_loss": el_summary.to_dict(orient="records"),
        "lgd_sensitivity": lgd_sensitivity.to_dict(orient="records"),
        "pricing_assumptions": pricing_cfg["pricing"],
        "pricing_curve_summary": {
            str(lgd): {
                "rate_at_pd_5pct": float(np.interp(0.05, PD_GRID, curve["amortizing"])),
                "rate_at_pd_15pct": float(np.interp(0.15, PD_GRID, curve["amortizing"])),
                "rate_at_pd_30pct": float(np.interp(0.30, PD_GRID, curve["amortizing"])),
                "single_at_pd_15pct": float(np.interp(0.15, PD_GRID, curve["single_period"])),
            }
            for lgd, curve in curves.items()
        },
        "simulated_vs_historical": comparison.to_dict(orient="records"),
        "term_structure": hazard_table.to_dict(orient="records"),
        "limitations": [
            "LGD 为历史回收的静态估计且未折现，不同期限回收率不同",
            "违约时点缺乏可靠数据，采用恒定月度违约风险率假设",
            "定价未考虑利率变化对借款人行为（逆向选择、提前还款）的影响",
            "模拟利率不是市场最优报价，仅用于课程研究与情景分析",
        ],
    }
    save_json(summary, "results/metrics/E06_risk_pricing.json")

    from experiments.E06_risk_pricing.figures import plot_pricing

    plot_pricing(calibration_curves, loan_pricing, curves, cost_curves, term_curves, base_lgd, el_test)
    print(comparison.to_string(index=False))
    print(lgd_sensitivity.to_string(index=False))
    return summary


def _lgd_sensitivity(pricing_cfg: dict, pd_test: np.ndarray, ead_test: np.ndarray, base_lgd: float) -> pd.DataFrame:
    block = pricing_cfg["pricing"]
    rows = []
    for lgd in sorted({float(x) for x in pricing_cfg["lgd"]["scenarios"]} | {base_lgd}):
        el_total = float((pd_test * lgd * ead_test).sum())
        single = np.array(
            [
                single_period_rate(p, lgd, block["funding_cost_annual"], block["operating_cost_rate"], block["target_profit_rate"])
                for p in pd_test
            ]
        )
        median_pd = float(np.median(pd_test))
        result = price_amortizing_loan(
            principal=15000.0,
            pd_lifetime=median_pd,
            assumptions=_assumptions(pricing_cfg, lgd, 36),
            term_months=36,
        )
        rows.append(
            {
                "lgd": lgd,
                "label": "历史估计" if abs(lgd - base_lgd) < 1e-9 else "情景假设",
                "el_total": el_total,
                "el_rate": el_total / float(ead_test.sum()),
                "mean_single_period_rate": float(single.mean()),
                "amortizing_rate_at_median_pd": result["annual_rate"],
                "pricing_status": result["status"],
            }
        )
    return pd.DataFrame(rows)


def _pricing_curves(pricing_cfg: dict, base_lgd: float) -> tuple[dict, dict, dict]:
    block = pricing_cfg["pricing"]
    curves = {}
    for lgd in sorted({0.40, 0.60, 0.80, round(base_lgd, 4)}):
        curves[lgd] = price_curve(
            PD_GRID, lgd, block["funding_cost_annual"], block["operating_cost_rate"], block["target_profit_rate"],
            term_months=36,
        )
    cost_curves = {}
    for cost in [0.02, 0.04, 0.06]:
        cost_curves[cost] = price_curve(
            PD_GRID, base_lgd, cost, block["operating_cost_rate"], block["target_profit_rate"], term_months=36
        )
    term_curves = {}
    for term in [36, 60]:
        term_curves[term] = price_curve(
            PD_GRID, base_lgd, block["funding_cost_annual"], block["operating_cost_rate"],
            block["target_profit_rate"], term_months=term,
        )
    return curves, cost_curves, term_curves


def _loan_level_pricing(
    predictions_test: pd.DataFrame,
    pd_test: np.ndarray,
    term_test: np.ndarray,
    ead_test: np.ndarray,
    lgd_test: np.ndarray,
    el_test: np.ndarray,
    pricing_cfg: dict,
    lgd_by_term: dict,
    base_lgd: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    block = pricing_cfg["pricing"]
    batches = []
    for term in np.unique(term_test):
        mask = term_test == term
        lgd_value = lgd_by_term.get(int(term), base_lgd)
        batch = price_amortizing_loans_batch(
            ead_test[mask],
            pd_test[mask],
            np.full(mask.sum(), int(term)),
            np.full(mask.sum(), lgd_value),
            _assumptions(pricing_cfg, lgd_value, int(term)),
        )
        batch["id"] = predictions_test["id"].to_numpy()[mask]
        batch["term_months"] = int(term)
        batch["lgd"] = lgd_value
        batches.append(batch)
    priced = pd.concat(batches, ignore_index=True)
    priced = priced.merge(
        predictions_test[["id", "pd_calibrated", "int_rate", "default", "loan_amnt"]],
        on="id",
        how="left",
    )
    priced["ead"] = priced["loan_amnt"]
    priced["expected_loss"] = priced["pd_calibrated"] * priced["lgd"] * priced["ead"]
    priced["single_period_rate"] = [
        single_period_rate(p, l, block["funding_cost_annual"], block["operating_cost_rate"], block["target_profit_rate"])
        for p, l in zip(priced["pd_calibrated"], priced["lgd"])
    ]
    priced["monthly_hazard"] = [
        monthly_hazard_from_lifetime_pd(p, int(t)) for p, t in zip(priced["pd_calibrated"], priced["term_months"])
    ]
    priced["annual_default_probability"] = [annualize_pd_from_hazard(h, 12) for h in priced["monthly_hazard"]]
    priced = priced.rename(columns={"int_rate": "historical_rate"})
    priced.to_parquet(project_path("results/metrics/E06_loan_pricing_test.parquet"), index=False)

    valid = priced.dropna(subset=["annual_rate"])
    comparison = pd.DataFrame(
        [
            {"statistic": "测试集贷款笔数", "value": len(priced)},
            {"statistic": "可定价贷款笔数", "value": len(valid)},
            {"statistic": "无法定价笔数（超过利率上限）", "value": int(len(priced) - len(valid))},
            {"statistic": "模拟年化利率均值（%）", "value": float(valid["annual_rate"].mean() * 100)},
            {"statistic": "历史利率均值（%）", "value": float(valid["historical_rate"].mean())},
            {"statistic": "平均差异（模拟-历史，百分点）", "value": float((valid["annual_rate"] * 100 - valid["historical_rate"]).mean())},
            {"statistic": "两者相关系数", "value": float(valid["annual_rate"].corr(valid["historical_rate"]))},
            {"statistic": "模拟利率高于历史利率的占比", "value": float((valid["annual_rate"] * 100 > valid["historical_rate"]).mean())},
            {"statistic": "单期模型利率均值（%）", "value": float(valid["single_period_rate"].mean() * 100)},
            {"statistic": "单期-分期平均差（百分点）", "value": float((valid["single_period_rate"] - valid["annual_rate"]).mean() * 100)},
            {"statistic": "模拟利率中位数（%）", "value": float(valid["annual_rate"].median() * 100)},
            {"statistic": "模拟利率 P10/P90（%）", "value": f"{valid['annual_rate'].quantile(0.1) * 100:.2f} / {valid['annual_rate'].quantile(0.9) * 100:.2f}"},
        ]
    )
    return priced, comparison


if __name__ == "__main__":
    run_experiment()


