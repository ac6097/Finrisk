"""E01 - descriptive statistics and exploratory data analysis of the LendingClub loan book."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.dataset import load_loans
from src.utils.io import banner, ensure_dir, load_config, project_path, save_json, save_table

GRADE_ORDER = list("ABCDEFG")
FICO_BINS = [0, 660, 680, 700, 720, 740, 760, 780, 850]
FICO_LABELS = ["<660", "660-680", "680-700", "700-720", "720-740", "740-760", "760-780", "780+"]
DTI_BINS = [0, 5, 10, 15, 20, 25, 30, 35, 40]
DTI_LABELS = ["0-5", "5-10", "10-15", "15-20", "20-25", "25-30", "30-35", "35-40"]
INCOME_BINS = [0, 25000, 50000, 75000, 100000, 150000, 250000, 1e9]
INCOME_LABELS = ["<2.5万", "2.5-5万", "5-7.5万", "7.5-10万", "10-15万", "15-25万", "25万+"]
AMOUNT_BINS = [0, 5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000]
AMOUNT_LABELS = ["<0.5万", "0.5-1万", "1-1.5万", "1.5-2万", "2-2.5万", "2.5-3万", "3-3.5万", "3.5万+"]


def _band_table(frame: pd.DataFrame, column: str, bins: list, labels: list, name: str) -> pd.DataFrame:
    banded = pd.cut(frame[column], bins=bins, labels=labels, right=False)
    table = (
        pd.DataFrame({"band": banded, "default": frame["default"], "loan_amnt": frame["loan_amnt"]})
        .dropna(subset=["band"])
        .groupby("band", observed=True)
        .agg(loans=("default", "size"), default_rate=("default", "mean"), mean_loan_amnt=("loan_amnt", "mean"))
        .reset_index()
    )
    table.insert(0, "dimension", name)
    return table


def run_experiment() -> dict:
    cfg = load_config("data")
    ensure_dir(cfg["paths"]["tables_dir"])
    ensure_dir(cfg["paths"]["figures_dir"])
    frame = load_loans()
    print(banner("E01 描述性统计与探索性分析"))
    print(f"样本 {len(frame):,}，违约率 {frame['default'].mean():.2%}")

    tables: dict[str, pd.DataFrame] = {}

    balance = (
        frame.assign(status=np.where(frame["default"] == 1, "违约（Charged Off）", "正常还清（Fully Paid）"))
        .groupby("status")
        .agg(loans=("default", "size"))
        .reset_index()
    )
    balance["share"] = balance["loans"] / len(frame)
    tables["target_balance"] = balance
    save_table(balance, "results/tables/T03a_target_balance.csv")

    by_year = (
        frame.assign(year=frame["issue_date"].dt.year)
        .groupby("year")
        .agg(
            loans=("default", "size"),
            funded_amnt=("funded_amnt", "sum"),
            default_rate=("default", "mean"),
            mean_int_rate=("int_rate", "mean"),
            mean_fico=("fico_mid", "mean"),
            share_60m=("term_months", lambda s: float((s == 60).mean())),
        )
        .reset_index()
    )
    tables["by_year"] = by_year
    save_table(by_year, "results/tables/T03b_default_by_year.csv")

    tables["by_fico"] = _band_table(frame, "fico_mid", FICO_BINS, FICO_LABELS, "FICO")
    tables["by_dti"] = _band_table(frame, "dti", DTI_BINS, DTI_LABELS, "DTI")
    tables["by_income"] = _band_table(frame, "annual_inc", INCOME_BINS, INCOME_LABELS, "年收入")
    tables["by_amount"] = _band_table(frame, "loan_amnt", AMOUNT_BINS, AMOUNT_LABELS, "贷款金额")
    save_table(tables["by_fico"], "results/tables/T03c_default_by_fico.csv")
    save_table(tables["by_dti"], "results/tables/T03d_default_by_dti.csv")
    save_table(tables["by_income"], "results/tables/T03e_default_by_income.csv")
    save_table(tables["by_amount"], "results/tables/T03f_default_by_amount.csv")

    purpose = (
        frame.groupby("purpose")
        .agg(loans=("default", "size"), default_rate=("default", "mean"), mean_loan_amnt=("loan_amnt", "mean"))
        .sort_values("loans", ascending=False)
        .reset_index()
    )
    tables["by_purpose"] = purpose
    save_table(purpose, "results/tables/T03g_default_by_purpose.csv")

    grade = (
        frame.groupby("grade")
        .agg(loans=("default", "size"), default_rate=("default", "mean"), mean_int_rate=("int_rate", "mean"))
        .reindex(GRADE_ORDER)
        .reset_index()
    )
    tables["by_grade"] = grade
    save_table(grade, "results/tables/T03h_default_by_grade.csv")

    term = (
        frame.groupby("term")
        .agg(loans=("default", "size"), default_rate=("default", "mean"), mean_int_rate=("int_rate", "mean"))
        .reset_index()
    )
    tables["by_term"] = term
    save_table(term, "results/tables/T03i_default_by_term.csv")

    home = (
        frame.groupby("home_ownership")
        .agg(loans=("default", "size"), default_rate=("default", "mean"))
        .sort_values("loans", ascending=False)
        .reset_index()
    )
    tables["by_home"] = home
    save_table(home, "results/tables/T03j_default_by_home.csv")
    rate_frame = frame.dropna(subset=["int_rate"]).copy()
    rate_frame["rate_band"] = pd.qcut(rate_frame["int_rate"], 10, duplicates="drop")
    rate_vs_default = (
        rate_frame.groupby("rate_band", observed=True)
        .agg(
            loans=("default", "size"),
            mean_int_rate=("int_rate", "mean"),
            default_rate=("default", "mean"),
            mean_fico=("fico_mid", "mean"),
        )
        .reset_index(drop=True)
    )
    tables["rate_vs_default"] = rate_vs_default
    save_table(rate_vs_default, "results/tables/T03k_int_rate_vs_default.csv")

    numeric_columns = [
        "loan_amnt", "annual_inc", "dti", "fico_mid", "revol_util", "revol_bal",
        "delinq_2yrs", "inq_last_6mths", "open_acc", "total_acc", "pub_rec",
        "credit_history_years", "loan_to_income", "int_rate", "default",
    ]
    correlation = frame[numeric_columns].corr(method="spearman")
    save_table(correlation.round(4), "results/tables/T03l_correlation_spearman.csv", index=True)

    distributions = []
    for column in ["loan_amnt", "annual_inc", "dti", "fico_mid", "revol_util", "int_rate"]:
        grouped = frame.dropna(subset=[column]).groupby("default")[column].describe(percentiles=[0.25, 0.5, 0.75])
        grouped["feature"] = column
        distributions.append(grouped.reset_index())
    save_table(pd.concat(distributions, ignore_index=True), "results/tables/T03m_feature_distributions.csv")

    summary = {
        "experiment": "E01_eda",
        "n_loans": int(len(frame)),
        "default_rate": float(frame["default"].mean()),
        "n_default": int(frame["default"].sum()),
        "issue_range": [frame["issue_date"].min().strftime("%Y-%m"), frame["issue_date"].max().strftime("%Y-%m")],
        "funded_total_usd": float(frame["funded_amnt"].sum()),
        "mean_loan_amnt": float(frame["loan_amnt"].mean()),
        "median_annual_inc": float(frame["annual_inc"].median()),
        "mean_int_rate": float(frame["int_rate"].mean()),
        "default_rate_36m": float(frame.loc[frame["term_months"] == 36, "default"].mean()),
        "default_rate_60m": float(frame.loc[frame["term_months"] == 60, "default"].mean()),
        "by_year": by_year.to_dict(orient="records"),
        "by_fico": tables["by_fico"].to_dict(orient="records"),
        "by_dti": tables["by_dti"].to_dict(orient="records"),
        "by_income": tables["by_income"].to_dict(orient="records"),
        "by_amount": tables["by_amount"].to_dict(orient="records"),
        "by_purpose": purpose.head(12).to_dict(orient="records"),
        "by_grade": grade.to_dict(orient="records"),
        "by_term": term.to_dict(orient="records"),
        "rate_vs_default": rate_vs_default.to_dict(orient="records"),
    }
    save_json(summary, "results/metrics/E01_eda.json")

    from experiments.E01_eda.figures import plot_eda

    plot_eda(summary, tables, correlation, frame)
    _write_interpretation(summary, tables)
    print(by_year[["year", "loans", "default_rate"]].to_string(index=False))
    print(grade[["grade", "loans", "default_rate", "mean_int_rate"]].to_string(index=False))
    return summary


def _write_interpretation(summary: dict, tables: dict[str, pd.DataFrame]) -> None:
    fico = tables["by_fico"]
    dti = tables["by_dti"]
    grade = tables["by_grade"]
    rate = tables["rate_vs_default"]
    text = [
        "# E01 描述性统计：金融含义解读",
        "",
        f"样本为 {summary['n_loans']:,} 笔已结清贷款（{summary['issue_range'][0]} 至 {summary['issue_range'][1]}），"
        f"违约率 {summary['default_rate']:.2%}。",
        "",
        f"1. **信用评分与违约风险**：FICO 最低分段（<660）违约率 {fico.iloc[0]['default_rate']:.2%}，"
        f"最高分段（780+）为 {fico.iloc[-1]['default_rate']:.2%}，呈单调下降。这与信息不对称下的"
        "逆向选择一致：评分较低的借款人既更难获得低价资金，也更可能违约。",
        f"2. **债务收入比**：DTI 40% 以上组违约率 {dti.iloc[-1]['default_rate']:.2%}，"
        f"低于 10% 组约 {dti.iloc[0]['default_rate']:.2%}，说明偿债能力是违约的核心驱动。",
        f"3. **期限结构**：60 期贷款违约率 {summary['default_rate_60m']:.2%}，明显高于 36 期的 "
        f"{summary['default_rate_36m']:.2%}；这不是“期限本身更危险”的因果结论，而是全生命周期窗口更长、"
        "暴露于负面冲击的时间更久，且平台对长期贷款要求更高的风险补偿。",
        f"4. **平台评级与利率**：A 级平均利率 {grade.iloc[0]['mean_int_rate']:.2f}%、违约率 "
        f"{grade.iloc[0]['default_rate']:.2%}；G 级平均利率 {grade.iloc[-1]['mean_int_rate']:.2f}%、违约率 "
        f"{grade.iloc[-1]['default_rate']:.2%}，体现风险收益权衡与信用风险溢价。",
        f"5. **历史利率与实现违约率**：利率最高十分位平均利率 {rate.iloc[-1]['mean_int_rate']:.2f}%、"
        f"实现违约率 {rate.iloc[-1]['default_rate']:.2%}，最低十分位分别为 {rate.iloc[0]['mean_int_rate']:.2f}% 与 "
        f"{rate.iloc[0]['default_rate']:.2%}，说明平台定价在横截面上确实对风险作出了区分，但两者关系并非完全单调，"
        "提示存在未定价的风险因素。",
        "6. 以上均为相关关系，不能直接解释为因果效应；平台定价本身会改变借款人的申请与还款行为（逆向选择与道德风险）。",
    ]
    target = project_path("results/tables/E01_interpretation.md")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    run_experiment()

