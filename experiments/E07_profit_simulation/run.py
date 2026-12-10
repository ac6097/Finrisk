"""E07 - loan approval strategies and financial return simulation on the independent test set.

Important scope note: LendingClub only records loans that were actually funded, so the experiment
re-screens an existing, already-approved loan book. Results are a counterfactual simulation, not
the profit of the platform and not the approval outcome of all applicants.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.dataset import load_outcomes
from src.finance.pricing import PricingAssumptions, expected_npv
from src.utils.io import banner, load_config, load_json, project_path, save_json, save_table

APPROVAL_RATE = 0.60
MARGIN_GRID = [-0.02, -0.01, 0.0, 0.01, 0.02, 0.03]


def _assumptions(pricing_cfg: dict, lgd: float) -> PricingAssumptions:
    block = pricing_cfg["pricing"]
    return PricingAssumptions(
        funding_cost_annual=float(block["funding_cost_annual"]),
        operating_cost_rate=float(block["operating_cost_rate"]),
        target_profit_rate=float(block["target_profit_rate"]),
        lgd=float(lgd),
        min_annual_rate=float(block["annual_rate_bounds"][0]),
        max_annual_rate=float(block["annual_rate_bounds"][1]),
    )


def _load_simulation_frame() -> pd.DataFrame:
    outcomes = load_outcomes()
    outcomes = outcomes[outcomes["split"].isin(["validation", "test"])].copy()
    ml = pd.concat(
        [
            pd.read_parquet(project_path("results/metrics/predictions_validation.parquet")),
            pd.read_parquet(project_path("results/metrics/predictions_test.parquet")),
        ],
        ignore_index=True,
    )[["id", "pd_calibrated", "default"]].rename(columns={"pd_calibrated": "pd_ml", "default": "default_pred"})
    logit = pd.read_parquet(project_path("results/metrics/logit_predictions.parquet"))[
        ["id", "pd_logit"]
    ]
    frame = outcomes.merge(ml, on="id", how="inner").merge(logit, on="id", how="inner")
    frame["realized_net"] = (
        frame["total_pymnt"].fillna(0)
        + frame["recoveries"].fillna(0)
        - frame["collection_recovery_fee"].fillna(0)
        - frame["funded_amnt"]
    )
    frame["realized_return"] = frame["realized_net"] / frame["funded_amnt"]
    return frame


def _attach_expected(frame: pd.DataFrame, pricing_cfg: dict, lgd_by_term: dict, base_lgd: float) -> pd.DataFrame:
    out = frame.copy()
    out["lgd"] = out["term_months"].map(lambda t: lgd_by_term.get(int(t), base_lgd))
    out["expected_profit"] = expected_npv(
        principal=out["funded_amnt"].to_numpy(dtype=float),
        annual_rate=out["int_rate"].to_numpy(dtype=float) / 100.0,
        pd_lifetime=out["pd_ml"].to_numpy(dtype=float),
        lgd=out["lgd"].to_numpy(dtype=float),
        term_months=out["term_months"].to_numpy(dtype=int),
        assumptions=_assumptions(pricing_cfg, base_lgd),
    )
    out["expected_profit_rate"] = out["expected_profit"] / out["funded_amnt"]
    out["expected_loss"] = out["pd_ml"] * out["lgd"] * out["funded_amnt"]
    return out


def _metrics(subset: pd.DataFrame, label: str, population: int) -> dict:
    funded = float(subset["funded_amnt"].sum())
    realized = float(subset["realized_net"].sum())
    return {
        "strategy": label,
        "n_approved": int(len(subset)),
        "approval_rate": float(len(subset) / population),
        "funded_total": funded,
        "actual_default_rate": float(subset["default"].mean()) if len(subset) else np.nan,
        "expected_default_rate": float(subset["pd_ml"].mean()) if len(subset) else np.nan,
        "expected_loss_total": float(subset["expected_loss"].sum()),
        "expected_profit_total": float(subset["expected_profit"].sum()),
        "expected_profit_rate": float(subset["expected_profit"].sum() / funded) if funded else np.nan,
        "realized_net_profit": realized,
        "realized_return_rate": realized / funded if funded else np.nan,
        "mean_int_rate": float(subset["int_rate"].mean()) if len(subset) else np.nan,
    }


def run_experiment() -> dict:
    pricing_cfg = load_config("pricing")
    lgd_info = load_json("data/processed/lgd_reference.json")
    base_lgd = float(lgd_info["mean"])
    lgd_by_term = {int(k): float(v) for k, v in lgd_info["by_term"].items()}
    target_rate = float(pricing_cfg["simulation"]["approval_targets"]["same_approval_rate"])

    print(banner("E07 贷款审批策略与金融收益模拟"))
    frame = _attach_expected(_load_simulation_frame(), pricing_cfg, lgd_by_term, base_lgd)
    validation = frame[frame["split"] == "validation"].copy()
    test = frame[frame["split"] == "test"].copy()
    print(f"验证集 {len(validation):,} 笔，测试集 {len(test):,} 笔；测试集事后违约率 {test['default'].mean():.2%}")

    t_logit = float(validation["pd_logit"].quantile(1.0 - target_rate))
    t_ml = float(validation["pd_ml"].quantile(1.0 - target_rate))
    margin_rows = []
    best_margin, best_profit = 0.0, -np.inf
    for margin in MARGIN_GRID:
        selected = validation[(validation["pd_ml"] <= t_ml) & (validation["expected_profit_rate"] >= margin)]
        rate = len(selected) / len(validation)
        profit = float(selected["expected_profit"].sum())
        margin_rows.append({"margin_threshold": margin, "approval_rate": rate, "expected_profit": profit})
        if rate <= target_rate and profit > best_profit:
            best_margin, best_profit = margin, profit
    save_table(pd.DataFrame(margin_rows).round(6), "results/tables/T09a_margin_grid.csv")

    def apply_strategy(subset: pd.DataFrame, strategy: int) -> pd.DataFrame:
        if strategy == 1:
            return subset
        if strategy == 2:
            return subset[subset["pd_logit"] <= t_logit]
        if strategy == 3:
            return subset[subset["pd_ml"] <= t_ml]
        return subset[(subset["pd_ml"] <= t_ml) & (subset["expected_profit_rate"] >= best_margin)]

    labels = {
        1: "Strategy 1 不筛选",
        2: "Strategy 2 Logit 筛选",
        3: "Strategy 3 机器学习筛选",
        4: "Strategy 4 风险+收益联合筛选",
    }
    main_table = pd.DataFrame([_metrics(apply_strategy(test, s), labels[s], len(test)) for s in [1, 2, 3, 4]])
    save_table(main_table.round(6), "results/tables/T09_approval_strategies.csv")
    print(
        main_table[["strategy", "approval_rate", "actual_default_rate", "realized_net_profit", "realized_return_rate"]]
        .to_string(index=False)
    )

    count = int(len(test) * target_rate)
    rng = np.random.default_rng(42)
    random_pick = test.iloc[rng.permutation(len(test))[:count]]
    fair_table = pd.DataFrame(
        [
            _metrics(random_pick, "Strategy 1 随机通过 60%", len(test)),
            _metrics(test.nsmallest(count, "pd_logit"), "Strategy 2 Logit 前 60%", len(test)),
            _metrics(test.nsmallest(count, "pd_ml"), "Strategy 3 机器学习前 60%", len(test)),
            _metrics(test.nlargest(count, "expected_profit_rate"), "Strategy 4 预期收益前 60%", len(test)),
        ]
    )
    save_table(fair_table.round(6), "results/tables/T09b_fair_comparison.csv")

    sweep_rows = []
    for quantile in np.linspace(0.1, 1.0, 19):
        threshold = float(test["pd_ml"].quantile(float(quantile)))
        row = _metrics(test[test["pd_ml"] <= threshold], f"{quantile:.0%}", len(test))
        row["approval_target"] = float(quantile)
        sweep_rows.append(row)
    sweep = pd.DataFrame(sweep_rows)
    save_table(sweep.round(6), "results/tables/T09c_threshold_sweep.csv")

    ordered = test.sort_values("pd_ml").reset_index(drop=True)
    curve = pd.DataFrame(
        {
            "approved_share": np.arange(1, len(ordered) + 1) / len(ordered),
            "cum_realized_profit": ordered["realized_net"].cumsum().to_numpy(),
            "cum_expected_profit": ordered["expected_profit"].cumsum().to_numpy(),
            "cum_funded": ordered["funded_amnt"].cumsum().to_numpy(),
        }
    )
    curve["cum_realized_return"] = curve["cum_realized_profit"] / curve["cum_funded"]
    save_table(curve.iloc[:: max(1, len(curve) // 200)].round(6), "results/tables/T09d_profit_curve.csv")

    summary = {
        "experiment": "E07_profit_simulation",
        "scope_note": "仅对历史已发放贷款重新筛选，属于反事实模拟，不代表平台真实利润或全部申请人的审批结果",
        "test_population": int(len(test)),
        "validation_population": int(len(validation)),
        "thresholds": {
            "logit_pd": t_logit,
            "machine_learning_pd": t_ml,
            "margin_threshold": best_margin,
            "rule": f"验证集上使通过率≈{target_rate:.0%} 的 PD 分位点；Strategy 4 的收益门槛在验证集网格上最大化预期收益",
        },
        "main": main_table.to_dict(orient="records"),
        "fair_comparison": fair_table.to_dict(orient="records"),
        "sweep": sweep.to_dict(orient="records"),
        "realized_vs_expected_note": "realized_* 为事后实际还款结果；expected_* 为基于模型 PD 与历史利率的期望值",
        "limitations": [
            "仅能对已发放贷款重新筛选，无法观察被拒绝申请人的表现",
            "未考虑利率改变后借款人行为（逆向选择、提前还款）的变化",
            "事后收益使用平台最终回收数据，未做资金时间价值折现",
        ],
    }
    save_json(summary, "results/metrics/E07_profit_simulation.json")

    from experiments.E07_profit_simulation.figures import plot_simulation

    plot_simulation(main_table, fair_table, sweep, curve)
    print(
        fair_table[["strategy", "actual_default_rate", "realized_return_rate", "realized_net_profit"]].to_string(index=False)
    )
    print(f"阈值：Logit PD={t_logit:.4f}，ML PD={t_ml:.4f}，收益门槛={best_margin:+.3f}")
    return summary


if __name__ == "__main__":
    run_experiment()



