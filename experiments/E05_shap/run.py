"""E05 - SHAP interpretability of the production model (exact TreeSHAP via LightGBM/XGBoost)."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.explainability.treeshap import (
    aggregate,
    attribute_to_raw,
    global_importance,
    raw_feature_values,
    transformed_matrix,
    tree_shap,
)
from src.features.dataset import load_loans, make_splits
from src.features.spec import CATEGORICAL_FEATURES
from src.utils.io import banner, load_json, save_json, save_table

SAMPLE_SIZE = 5000
DEPENDENCE_FEATURES = ["fico_mid", "dti", "loan_to_income", "revol_util"]


def run_experiment() -> dict:
    metadata = load_json("models/production/metadata.json")
    pipeline = joblib.load("models/production/model.joblib")
    calibrator = joblib.load("models/production/calibrator.joblib")
    bundle = make_splits(load_loans())
    features = metadata["features"]

    print(banner("E05 SHAP 可解释性分析"))
    sample = bundle.test.sample(min(SAMPLE_SIZE, len(bundle.test)), random_state=42).reset_index(drop=True)
    matrix, names = transformed_matrix(pipeline, sample[features])
    mapping = attribute_to_raw(names, CATEGORICAL_FEATURES)
    shap_values, base_value = tree_shap(pipeline, matrix)
    aggregated = aggregate(shap_values, names, mapping)
    importance = global_importance(aggregated)
    values = raw_feature_values(sample, list(aggregated.columns))

    save_table(importance.round(8), "results/tables/T07_shap_importance.csv")
    print(importance.head(12)[["rank", "feature", "mean_abs_shap", "share", "mean_shap"]].to_string(index=False))

    logit = load_json("results/metrics/E02_logit.json")
    coef_map = {
        "fico_mid": "fico_100", "dti": "dti", "loan_to_income": "loan_to_income",
        "annual_inc_log": "annual_inc_log", "revol_util": "revol_util",
        "delinq_2yrs": "delinq_2yrs", "inq_last_6mths": "inq_last_6mths",
        "open_acc": "open_acc", "total_acc": "total_acc", "pub_rec": "pub_rec",
        "pub_rec_bankruptcies": "pub_rec_bankruptcies",
        "credit_history_years": "credit_history_years", "emp_length": "emp_length",
    }
    coef_table = pd.DataFrame(logit["coefficients"]).set_index("variable")
    marginal_lookup = {m["variable"]: m["dy_dx"] for m in logit["marginal_effects"]}
    comparison_rows = []
    for feature, coef_name in coef_map.items():
        if coef_name not in coef_table.index or feature not in importance["feature"].values:
            continue
        metric = importance.loc[importance["feature"] == feature].iloc[0]
        comparison_rows.append(
            {
                "feature": feature,
                "logit_coef": float(coef_table.loc[coef_name, "coef"]),
                "logit_odds_ratio": float(coef_table.loc[coef_name, "odds_ratio"]),
                "logit_marginal_effect": float(marginal_lookup.get(coef_name, np.nan)),
                "shap_mean_abs": float(metric["mean_abs_shap"]),
                "shap_mean": float(metric["mean_shap"]),
                "shap_rank": int(metric["rank"]),
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    rho = spearmanr(comparison["logit_coef"].abs(), comparison["shap_mean_abs"])
    same_sign = float((np.sign(comparison["logit_coef"]) == np.sign(comparison["shap_mean"])).mean())
    save_table(comparison.round(6), "results/tables/T07b_shap_vs_logit.csv")

    probabilities = pipeline.predict_proba(sample[features])[:, 1]
    local = {}
    for label, index in [("low_risk", int(np.argmin(probabilities))), ("high_risk", int(np.argmax(probabilities)))]:
        contributions = aggregated.iloc[index].sort_values(key=np.abs, ascending=False)
        local[label] = {
            "id": str(sample.loc[index, "id"]),
            "pd_raw": float(probabilities[index]),
            "pd_calibrated": float(calibrator.transform(np.array([probabilities[index]]))[0]),
            "log_odds": float(base_value + contributions.sum()),
            "top_contributions": [
                {
                    "feature": feature,
                    "shap": float(value),
                    "feature_value": _feature_value(sample.loc[index], feature),
                }
                for feature, value in contributions.head(10).items()
            ],
        }

    summary = {
        "experiment": "E05_shap",
        "method": "TreeSHAP（LightGBM pred_contrib 精确算法；环境无法安装 shap 包，绘图本地实现）",
        "model": metadata["model_label"],
        "n_explained": int(len(sample)),
        "base_value_log_odds": float(base_value),
        "base_value_probability": float(1 / (1 + np.exp(-base_value))),
        "importance": importance.head(25).to_dict(orient="records"),
        "top_feature_share": float(importance.head(5)["share"].sum()),
        "compare_with_logit": {
            "spearman_abs_coef_vs_shap": float(rho.statistic),
            "p_value": float(rho.pvalue),
            "sign_agreement": same_sign,
            "n_features": int(len(comparison)),
        },
        "local": local,
        "dependence": {
            feature: _dependence_summary(aggregated, values, feature)
            for feature in DEPENDENCE_FEATURES
            if feature in aggregated
        },
        "note": "SHAP 反映特征对模型预测的贡献，不等同于因果效应",
    }
    save_json(summary, "results/metrics/E05_shap.json")

    from experiments.E05_shap.figures import plot_shap

    plot_shap(importance, aggregated, values, base_value, local, probabilities)
    _write_interpretation(summary, importance)
    print(f"前五特征贡献占比：{summary['top_feature_share']:.1%}")
    print(f"与 Logit 系数排序的 Spearman 相关：{rho.statistic:.3f}（p={rho.pvalue:.3g}）")
    return summary


def _feature_value(row: pd.Series, feature: str) -> float | str:
    if feature.endswith(":缺失指示"):
        return "缺失标记"
    value = row.get(feature)
    if isinstance(value, (np.floating, float, np.integer, np.int64)):
        return float(value)
    return value if value is not None else "—"


def _dependence_summary(aggregated: pd.DataFrame, values: pd.DataFrame, feature: str, bins: int = 10) -> list[dict]:
    frame = pd.DataFrame({"shap": aggregated[feature], "value": values[feature]}).dropna()
    if frame["value"].nunique() < bins:
        frame["bin"] = frame["value"]
    else:
        frame["bin"] = pd.qcut(frame["value"], bins, duplicates="drop")
    grouped = frame.groupby("bin", observed=True).agg(
        mean_value=("value", "mean"), mean_shap=("shap", "mean"), n=("shap", "size")
    )
    return grouped.reset_index(drop=True).round(6).to_dict(orient="records")


def _write_interpretation(summary: dict, importance: pd.DataFrame) -> None:
    from src.utils.io import project_path

    top = importance.head(8)
    local = summary["local"]
    text = [
        "# E05 SHAP 可解释性：结果解读",
        "",
        f"解释样本：测试集随机 {summary['n_explained']:,} 笔；模型：{summary['model']}；"
        f"基线期望 log-odds = {summary['base_value_log_odds']:.3f}（概率 {summary['base_value_probability']:.2%}）。",
        "",
        "## 全局重要性（平均 |SHAP|）",
        "",
        "| 排名 | 特征 | 平均|SHAP| | 贡献占比 | 平均方向 |",
        "| ---: | --- | ---: | ---: | --- |",
    ]
    for row in top.itertuples():
        direction = "提升违约风险" if row.mean_shap > 0 else "降低违约风险"
        text.append(f"| {row.rank} | {row.feature} | {row.mean_abs_shap:.4f} | {row.share:.1%} | {direction} |")
    text += [
        "",
        f"前五个特征合计解释了模型平均绝对贡献的 {summary['top_feature_share']:.1%}。",
        "",
        "## 与 Logit 的一致性",
        "",
        f"在可比的 {summary['compare_with_logit']['n_features']} 个数值特征上，SHAP 重要性与 Logit 系数绝对值的"
        f"Spearman 相关为 {summary['compare_with_logit']['spearman_abs_coef_vs_shap']:.3f}"
        f"（p = {summary['compare_with_logit']['p_value']:.3g}），符号一致率 "
        f"{summary['compare_with_logit']['sign_agreement']:.0%}。",
        "符号一致率较高说明两种方法在主要风险方向上大体一致；但秩相关并不显著（可比特征仅十余个），",
        "排序差异提示树模型利用了线性模型未能捕捉的非线性与交互信息，不能据此宣称两者结论完全相同。",
        "",
        "## 局部解释",
        "",
        f"- 低风险样本（id={local['low_risk']['id']}）：校准后 PD = {local['low_risk']['pd_calibrated']:.2%}，"
        f"主要降低风险的特征为 {', '.join(item['feature'] for item in local['low_risk']['top_contributions'][:3])}。",
        f"- 高风险样本（id={local['high_risk']['id']}）：校准后 PD = {local['high_risk']['pd_calibrated']:.2%}，"
        f"主要提升风险的特征为 {', '.join(item['feature'] for item in local['high_risk']['top_contributions'][:3])}。",
        "",
        "SHAP 值满足可加性：各特征贡献之和（log-odds）加上基线期望即模型原始输出，概率由 sigmoid 变换得到，",
        "因此概率层面的边际贡献是非线性的。SHAP 表示模型预测的贡献分解，不能解释为因果效应。",
    ]
    project_path("results/tables/E05_interpretation.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    run_experiment()

