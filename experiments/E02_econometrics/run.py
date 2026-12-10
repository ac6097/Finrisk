"""E02 - binary Logit model estimated with statsmodels on application-time financial features.

The econometric specification keeps interpretable units (thousand USD, 100 FICO points, percentage
points) and dummy variables with explicit reference categories; high-cardinality state dummies are
excluded to keep the coefficient table readable (documented in the report).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.features.dataset import load_loans
from src.machine_learning.metrics import compute_metrics
from src.utils.io import banner, ensure_dir, load_config, project_path, save_json, save_table

SAMPLE_SIZE = 200_000
RARE_PURPOSE_SHARE = 0.005

NUMERIC_SPECS = {
    "loan_amnt_k": ("loan_amnt", 1 / 1000.0, "贷款金额（千美元）"),
    "annual_inc_log": ("annual_inc_log", 1.0, "年收入（对数）"),
    "loan_to_income": ("loan_to_income", 1.0, "贷款金额/年收入"),
    "dti": ("dti", 1.0, "债务收入比（百分点）"),
    "fico_100": ("fico_mid", 1 / 100.0, "FICO 评分（每100分）"),
    "revol_util": ("revol_util", 1.0, "循环额度使用率（%）"),
    "delinq_2yrs": ("delinq_2yrs", 1.0, "过去2年逾期次数"),
    "inq_last_6mths": ("inq_last_6mths", 1.0, "过去6个月信用查询次数"),
    "open_acc": ("open_acc", 1.0, "未结清信用账户数"),
    "total_acc": ("total_acc", 1.0, "信用账户总数"),
    "pub_rec": ("pub_rec", 1.0, "公共不良记录数"),
    "pub_rec_bankruptcies": ("pub_rec_bankruptcies", 1.0, "破产记录数"),
    "credit_history_years": ("credit_history_years", 1.0, "信用历史长度（年）"),
    "emp_length": ("emp_length", 1.0, "就业年限"),
}

DUMMY_LABELS = {
    "term_60m": "贷款期限=60个月",
    "home_rent": "住房=租赁（基准：按揭）",
    "home_own": "住房=自有（基准：按揭）",
    "verified": "收入已核验（基准：未核验）",
    "joint_app": "联合申请（基准：个人）",
    "purpose_credit_card": "用途=信用卡还款（基准：债务合并）",
    "purpose_home_improvement": "用途=家装（基准：债务合并）",
    "purpose_major_purchase": "用途=大额消费（基准：债务合并）",
    "purpose_small_business": "用途=小企业（基准：债务合并）",
    "purpose_other": "用途=其他（基准：债务合并）",
}


def _build_design(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    design = pd.DataFrame(index=frame.index)
    labels = {name: label for name, (_, _, label) in NUMERIC_SPECS.items()}
    for name, (source, factor, _) in NUMERIC_SPECS.items():
        design[name] = pd.to_numeric(frame[source], errors="coerce") * factor

    design["term_60m"] = (frame["term_months"] == 60).astype(float)
    design["home_rent"] = (frame["home_ownership"] == "RENT").astype(float)
    design["home_own"] = (frame["home_ownership"] == "OWN").astype(float)
    design["verified"] = (frame["verification_status"] == "Verified").astype(float)
    design["joint_app"] = (frame["application_type"] == "Joint App").astype(float)

    purpose_counts = frame["purpose"].value_counts(normalize=True)
    rare = set(purpose_counts[purpose_counts < RARE_PURPOSE_SHARE].index)
    purpose = frame["purpose"].where(~frame["purpose"].isin(rare), "other")
    for name, value in [
        ("purpose_credit_card", "credit_card"),
        ("purpose_home_improvement", "home_improvement"),
        ("purpose_major_purchase", "major_purchase"),
        ("purpose_small_business", "small_business"),
        ("purpose_other", "other"),
    ]:
        design[name] = (purpose == value).astype(float)
    labels.update(DUMMY_LABELS)
    return design, labels


def _drop_collinear(design: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    dropped: list[str] = []
    working = design.fillna(design.median(numeric_only=True))
    std = working.std()
    for column in std[std.fillna(0) == 0].index:
        dropped.append(column)
    working = working.drop(columns=dropped, errors="ignore")
    while working.shape[1] > 1:
        values = np.column_stack([np.ones(len(working)), working.to_numpy(dtype=float)])
        vifs = [variance_inflation_factor(values, i) for i in range(1, values.shape[1])]
        worst = int(np.argmax(vifs))
        if not np.isfinite(vifs[worst]) or vifs[worst] > 100:
            dropped.append(working.columns[worst])
            working = working.drop(columns=[working.columns[worst]])
        else:
            break
    return working, dropped


def run_experiment() -> dict:
    cfg = load_config("data")
    ensure_dir(cfg["paths"]["tables_dir"])
    frame = load_loans()
    full_design, labels = _build_design(frame)
    train = frame[frame["split"] == "train"].copy()
    if len(train) > SAMPLE_SIZE:
        train = train.sample(SAMPLE_SIZE, random_state=42).sort_values("issue_date")
    print(banner("E02 Logit 回归金融计量分析"))
    print(f"计量分析样本：训练集中随机抽取 {len(train):,} 笔（违约率 {train['default'].mean():.2%}）")

    design, dropped = _drop_collinear(full_design.loc[train.index])
    design_columns = design.columns.tolist()
    design_medians = design.median()
    y = train["default"].astype(float).to_numpy()

    X = sm.add_constant(design.astype(float))
    model = sm.Logit(y, X)
    result = model.fit(disp=0, maxiter=200, method="newton")
    robust = model.fit(disp=0, maxiter=200, method="newton", cov_type="HC1")

    params, bse = robust.params, robust.bse
    conf = robust.conf_int()
    coef_table = pd.DataFrame(
        {
            "variable": params.index,
            "description": ["常数项" if v == "const" else labels.get(v, v) for v in params.index],
            "coef": params.values,
            "std_err": bse.values,
            "z": robust.tvalues.values,
            "p_value": robust.pvalues.values,
            "ci_low": conf[0].values,
            "ci_high": conf[1].values,
        }
    )
    coef_table["odds_ratio"] = np.exp(coef_table["coef"])
    coef_table["or_ci_low"] = np.exp(coef_table["ci_low"])
    coef_table["or_ci_high"] = np.exp(coef_table["ci_high"])
    coef_table["significance"] = coef_table["p_value"].map(
        lambda p: "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
    )
    save_table(coef_table.round(6), "results/tables/T05_logit_coefficients.csv")

    marg = robust.get_margeff(at="overall")
    marg_frame = marg.summary_frame().reset_index()
    marg_frame.columns = ["variable", "dy_dx", "std_err", "z", "p_value", "ci_low", "ci_high"]
    marg_frame["description"] = marg_frame["variable"].map(lambda v: labels.get(v, v))
    marginal = marg_frame[["variable", "description", "dy_dx", "std_err", "z", "p_value", "ci_low", "ci_high"]]
    save_table(marginal.round(6), "results/tables/T05b_logit_marginal_effects.csv")

    vif_values = np.column_stack([np.ones(len(design)), design.to_numpy(dtype=float)])
    vif = pd.DataFrame(
        {
            "variable": design.columns,
            "vif": [variance_inflation_factor(vif_values, i) for i in range(1, vif_values.shape[1])],
        }
    ).sort_values("vif", ascending=False)
    save_table(vif.round(4), "results/tables/T05c_logit_vif.csv")

    llf, llnull = result.llf, result.llnull
    lr_stat = 2 * (llf - llnull)
    fit = pd.DataFrame(
        [
            {"statistic": "N", "value": len(train)},
            {"statistic": "Events (defaults)", "value": int(y.sum())},
            {"statistic": "Log-Likelihood", "value": llf},
            {"statistic": "Null Log-Likelihood", "value": llnull},
            {"statistic": "LR chi2", "value": lr_stat},
            {"statistic": "LR df", "value": int(result.df_model)},
            {"statistic": "LR p-value", "value": result.llr_pvalue},
            {"statistic": "McFadden Pseudo R2", "value": result.prsquared},
            {"statistic": "AIC", "value": result.aic},
            {"statistic": "BIC", "value": result.bic},
            {"statistic": "Dropped collinear columns", "value": ", ".join(dropped) if dropped else "无"},
        ]
    )
    save_table(fit.round(6), "results/tables/T05d_logit_fit.csv")

    probabilities = result.predict(X).to_numpy()
    metrics = compute_metrics(y, probabilities)

    # out-of-sample Logit scores for the approval simulation (E07) - model unchanged
    prediction_frames = []
    for split_name in ["validation", "test"]:
        subset = frame[frame["split"] == split_name]
        out_design = full_design.loc[subset.index].reindex(columns=design_columns, fill_value=0.0)
        out_design = out_design.fillna(design_medians)
        out_X = sm.add_constant(out_design.astype(float), has_constant="add")
        prediction_frames.append(
            pd.DataFrame(
                {
                    "id": subset["id"].to_numpy(),
                    "split": split_name,
                    "validation_part": subset["validation_part"].to_numpy(),
                    "default": subset["default"].to_numpy(),
                    "pd_logit": result.predict(out_X).to_numpy(),
                }
            )
        )
    logit_predictions = pd.concat(prediction_frames, ignore_index=True)
    logit_predictions.to_parquet(project_path("results/metrics/logit_predictions.parquet"), index=False)
    logit_holdout = compute_metrics(
        logit_predictions.loc[logit_predictions["split"] == "test", "default"].to_numpy(),
        logit_predictions.loc[logit_predictions["split"] == "test", "pd_logit"].to_numpy(),
    )

    summary = {
        "experiment": "E02_logit",
        "n": int(len(train)),
        "events": int(y.sum()),
        "default_rate": float(y.mean()),
        "sample_note": f"训练集随机抽取 {len(train):,} 笔（随机种子42），用于控制计量软件计算规模",
        "cov_type": "HC1 稳健标准误",
        "pseudo_r2": float(result.prsquared),
        "lr_chi2": float(lr_stat),
        "lr_df": int(result.df_model),
        "lr_p_value": float(result.llr_pvalue),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "auc": metrics["roc_auc"],
        "ks": metrics["ks"],
        "test_auc": logit_holdout["roc_auc"],
        "test_ks": logit_holdout["ks"],
        "coefficients": coef_table.to_dict(orient="records"),
        "marginal_effects": marginal.to_dict(orient="records"),
        "vif_max": float(vif["vif"].max()),
        "vif_table": vif.to_dict(orient="records"),
        "reference_categories": {
            "home_ownership": "MORTGAGE",
            "verification_status": "Not Verified",
            "application_type": "Individual",
            "purpose": "debt_consolidation",
            "term": "36 months",
        },
        "dropped_collinear": dropped,
    }
    save_json(summary, "results/metrics/E02_logit.json")

    from experiments.E02_econometrics.figures import plot_logit

    plot_logit(coef_table, marginal)
    _write_interpretation(summary, coef_table, marginal)
    print(
        coef_table[["variable", "coef", "std_err", "p_value", "odds_ratio", "significance"]]
        .head(25)
        .to_string(index=False)
    )
    print(f"McFadden R2 = {result.prsquared:.4f}, AUC = {metrics['roc_auc']:.4f}, VIF max = {vif['vif'].max():.2f}")
    return summary


def _write_interpretation(summary: dict, coef_table: pd.DataFrame, marginal: pd.DataFrame) -> None:
    merged = coef_table.merge(marginal[["variable", "dy_dx"]], on="variable", how="left")
    lookup = merged.set_index("variable")

    def sentence(variable: str, positive_text: str, negative_text: str) -> str:
        if variable not in lookup.index:
            return ""
        row = lookup.loc[variable]
        direction = positive_text if row["coef"] > 0 else negative_text
        return (
            f"- `{variable}`：系数 {row['coef']:.4f}（z={row['z']:.2f}，p={row['p_value']:.4g}），"
            f"Odds Ratio {row['odds_ratio']:.3f}，平均边际效应 {row['dy_dx']:+.4f}"
            f"（约 {row['dy_dx'] * 100:+.2f} 个百分点）；{direction}"
        )

    text = [
        "# E02 Logit 回归：结果解读",
        "",
        f"样本 {summary['n']:,} 笔，违约 {summary['events']:,} 笔（{summary['default_rate']:.2%}）；"
        f"McFadden Pseudo R² = {summary['pseudo_r2']:.4f}，LR χ²({summary['lr_df']}) = {summary['lr_chi2']:.1f}"
        f"（p = {summary['lr_p_value']:.3g}），模型整体显著。最大 VIF = {summary['vif_max']:.2f}。",
        "",
        "## 核心变量",
        "",
        sentence("fico_100", "信用评分越高，违约几率显著下降（信用质量效应）", "信用评分与违约正相关（与预期不符，需检查共线性）"),
        sentence("dti", "债务负担越重，违约概率上升（偿债能力恶化）", "DTI 与违约负相关（可能反映信贷配给）"),
        sentence("loan_to_income", "贷款相对收入越高，违约概率上升（杠杆效应）", "贷款收入比与违约负相关"),
        sentence("term_60m", "60 期贷款的全生命周期违约概率显著更高（时间窗口更长）", "长期贷款违约概率更低"),
        sentence("annual_inc_log", "收入越高，违约概率下降（还款能力增强）", "收入与违约正相关（可能受平台客群结构影响）"),
        sentence("revol_util", "循环额度使用率越高，流动性压力越大，违约上升", "额度使用率与违约负相关"),
        sentence("delinq_2yrs", "历史逾期次数越多，违约概率越高（还款意愿恶化）", "历史逾期与违约负相关"),
        sentence("pub_rec_bankruptcies", "破产记录显著提高违约概率", "破产记录与违约负相关"),
        sentence("purpose_small_business", "小企业借款用途风险更高（现金流不稳定）", "小企业用途风险更低"),
        "",
        "## 系数与边际效应的区别",
        "",
        "Logit 系数是潜变量（log-odds）上的线性效应，不能直接解释为违约概率的变化；",
        "表中“平均边际效应”（AME）才是各变量在样本平均意义上的概率变化（百分点）。",
        "例如 FICO 每提高 100 分，Odds Ratio 为 "
        f"{lookup.loc['fico_100', 'odds_ratio']:.3f}，而概率上的平均边际效应为 "
        f"{lookup.loc['fico_100', 'dy_dx'] * 100:+.2f} 个百分点。",
        "",
        "## 金融含义",
        "",
        "1. 信用评分、DTI、贷款收入比与历史逾期共同刻画了借款人的**偿债能力与还款意愿**，符号方向符合信用风险理论。",
        "2. 60 期贷款的高违约率包含**时间口径**因素：全生命周期窗口更长，暴露于收入冲击的时间更久。",
        "3. 收入核验状态、住房情况与用途的系数反映了平台客群结构与**信息不对称**：核验越充分，逆向选择空间越小。",
        "4. 线性 Logit 只能刻画单调关系与可加效应，对阈值型、交互型风险（如高 DTI 与低 FICO 的组合）识别能力有限，",
        "   这正是后续引入树模型与 SHAP 分析的动机。",
    ]
    target = project_path("results/tables/E02_interpretation.md")
    target.write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    run_experiment()


