"""Compile every experiment artefact into a single results summary document."""
from __future__ import annotations

from src.utils.io import load_json, project_path


def md_table(rows: list[list[str]], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def build_summary() -> str:
    dataset = load_json("results/metrics/dataset_summary.json")
    audit = load_json("results/audit/audit_summary.json")
    eda = load_json("results/metrics/E01_eda.json")
    logit = load_json("results/metrics/E02_logit.json")
    e03 = load_json("results/metrics/E03_model_comparison.json")
    e04 = load_json("results/metrics/E04_ablation.json")
    e05 = load_json("results/metrics/E05_shap.json")
    e06 = load_json("results/metrics/E06_risk_pricing.json")
    e07 = load_json("results/metrics/E07_profit_simulation.json")

    lines: list[str] = ["# FinRisk 研究结果汇总", ""]
    lines += [
        "本文件由 `python -m report.build_summary` 从各实验输出的 JSON 结果自动生成，",
        "所有数字均可在 `results/metrics/` 与 `results/tables/` 中追溯。",
        "",
        "## 1. 数据与样本",
        "",
        f"- 原始数据：{audit['rows']:,} 笔贷款、{audit['field_count']} 个字段、{audit['file_bytes'] / 1024 ** 3:.2f} GB",
        "- 标签：Fully Paid = 0；Charged Off / Default = 1；Current / Late / In Grace Period 剔除",
        "- 观察期：放款日 + 期限 + 3 个月 ≤ 2018-12-31",
        f"- 建模样本：{dataset['n_total']:,} 笔，违约 {dataset['n_default']:,} 笔，违约率 {pct(dataset['default_rate'])}",
        f"- 划分（按放款时间 7:2:1）：训练 {dataset['train']['n']:,}，验证 {dataset['validation']:,}，测试 {dataset['test']:,}",
        f"- 训练期：{dataset['train']['issue_start']} 至 {dataset['train']['issue_end']}；测试期 2015-07 至 2015-09",
        "",
        "### 已知局限",
        "",
    ]
    lines += [f"- {item}" for item in dataset["limitations"]]
    lines += [
        "- 由于严格的到期要求，验证集与测试集仅包含 36 期贷款；60 期贷款的违约概率属于训练期识别结果的外推，未做样本外验证。",
        "",
    ]

    lines += ["## 2. E01 描述性统计", ""]
    rows = [
        [item["grade"], f"{item['loans']:,}", pct(item["default_rate"]), f"{item['mean_int_rate']:.2f}%"]
        for item in eda["by_grade"]
    ]
    lines += [md_table(rows, ["平台评级", "贷款笔数", "违约率", "平均利率"]), ""]
    rows = [[item["band"], f"{item['loans']:,}", pct(item["default_rate"])] for item in eda["by_fico"]]
    lines += ["按 FICO 分组的违约率：", "", md_table(rows, ["FICO 区间", "贷款笔数", "违约率"]), ""]
    rows = [[item["band"], f"{item['loans']:,}", pct(item["default_rate"])] for item in eda["by_dti"]]
    lines += ["按 DTI 分组的违约率：", "", md_table(rows, ["DTI 区间", "贷款笔数", "违约率"]), ""]
    lines += [
        f"- 36 期违约率 {pct(eda['default_rate_36m'])}，60 期违约率 {pct(eda['default_rate_60m'])}（时间口径不同，不能直接比较）",
        f"- 样本平均贷款利率 {eda['mean_int_rate']:.2f}%，平均贷款金额 ${eda['mean_loan_amnt']:,.0f}",
        "",
    ]

    lines += ["## 3. E02 Logit 回归", ""]
    coefficients = {item["variable"]: item for item in logit["coefficients"]}
    marginal = {item["variable"]: item for item in logit["marginal_effects"]}
    core = ["fico_100", "dti", "loan_to_income", "annual_inc_log", "term_60m",
            "purpose_small_business", "revol_util", "delinq_2yrs"]
    rows = []
    for key in core:
        item = coefficients.get(key)
        if not item:
            continue
        rows.append([
            key, f"{item['coef']:.4f}", f"{item['z']:.2f}", f"{item['odds_ratio']:.3f}",
            f"{marginal.get(key, {}).get('dy_dx', float('nan')) * 100:+.3f}", item["significance"],
        ])
    lines += [md_table(rows, ["变量", "系数", "z", "Odds Ratio", "AME(百分点)", "显著性"]), ""]
    lines += [
        f"- 样本 {logit['n']:,} 笔，McFadden Pseudo R² = {logit['pseudo_r2']:.4f}，LR χ² = {logit['lr_chi2']:.1f}（p = {logit['lr_p_value']:.3g}）",
        f"- 训练样本 AUC = {logit['auc']:.4f}；测试集 AUC = {logit['test_auc']:.4f}、KS = {logit['test_ks']:.4f}",
        f"- 最大 VIF = {logit['vif_max']:.2f}，无严重多重共线性",
        "",
    ]
    # __APPEND__

    lines += ["## 4. E03 模型对照与概率校准", ""]
    rows = []
    test_auc = {item["model"]: item for item in e03["test_comparison"]}
    for item in sorted(e03["comparison"], key=lambda x: -x["val_select_roc_auc"]):
        test = test_auc.get(item["model"], {})
        rows.append([
            item["model_label"], f"{item['val_roc_auc']:.4f}", f"{item['val_ks']:.4f}",
            f"{item['val_pr_auc']:.4f}", f"{item['val_brier']:.4f}",
            f"{test.get('roc_auc', float('nan')):.4f}", f"{test.get('ks', float('nan')):.4f}",
            f"{item['train_seconds']:.1f}",
        ])
    lines += [md_table(rows, ["模型", "验证AUC", "验证KS", "PR-AUC", "Brier", "测试AUC", "测试KS", "训练秒"]), ""]
    lines += [
        f"- 选定模型：{e03['selected_model']}（规则：{e03['selection_rule']}）",
        f"- 校准方式：{e03['calibration']['selected']}；部署校准器：{e03['calibration']['deployed']['label']}",
        f"- 测试集 Brier：未校准 {e03['test']['uncalibrated']['brier']:.4f} → 校准后 {e03['test']['calibrated']['brier']:.4f}",
        f"- 测试集（校准后）：AUC = {e03['test']['calibrated']['roc_auc']:.4f}，KS = {e03['test']['calibrated']['ks']:.4f}，"
        f"Log Loss = {e03['test']['calibrated']['log_loss']:.4f}，ECE = {e03['test']['calibrated']['ece']:.4f}",
        "",
    ]

    lines += ["## 5. E04 特征分组消融", ""]
    rows = [
        [item["label"], item["n_features"], f"{item['val_roc_auc']:.4f}",
         f"{item['delta_auc'] * 1000:+.1f}", f"{item['val_ks']:.4f}"]
        for item in e04["results"]
    ]
    lines += [md_table(rows, ["特征组合", "特征数", "验证AUC", "ΔAUC(千分点)", "验证KS"]), ""]
    lines += [
        f"- 平台评级（E 组）扩展：ΔAUC = {e04['platform_rating_extension']['delta_auc'] * 1000:+.1f} 千分点；"
        "评级含平台定价信息，仅作对照，不进入部署模型。",
        "",
    ]

    lines += ["## 6. E05 SHAP 可解释性", ""]
    rows = [
        [item["rank"], item["feature"], f"{item['mean_abs_shap']:.4f}", pct(item["share"], 1)]
        for item in e05["importance"][:10]
    ]
    lines += [md_table(rows, ["排名", "特征", "平均|SHAP|", "贡献占比"]), ""]
    lines += [
        f"- 前五特征合计贡献 {pct(e05['top_feature_share'])}；与 Logit 系数绝对值的 Spearman 相关 "
        f"{e05['compare_with_logit']['spearman_abs_coef_vs_shap']:.3f}，符号一致率 {pct(e05['compare_with_logit']['sign_agreement'], 0)}",
        f"- 低风险样本 PD = {pct(e05['local']['low_risk']['pd_calibrated'])}；"
        f"高风险样本 PD = {pct(e05['local']['high_risk']['pd_calibrated'])}",
        "",
    ]


    lines += ["## 7. E06 概率校准、预期损失与风险定价", ""]
    el_rows = {row["statistic"]: row["value"] for row in e06["expected_loss"]}
    for key, value in el_rows.items():
        lines.append(f"- {key}: {value:,.6f}" if isinstance(value, float) else f"- {key}: {value:,}")
    lines += [
        f"- 基准 LGD（历史估计）：{e06['lgd']['mean']:.4f}（中位数 {e06['lgd']['median']:.4f}；"
        f"36 期 {e06['lgd']['by_term'].get('36', float('nan')):.4f}，60 期 {e06['lgd']['by_term'].get('60', float('nan')):.4f}）",
        f"- 定价假设：资金成本 {pct(e06['pricing_assumptions']['funding_cost_annual'])}，"
        f"运营成本 {pct(e06['pricing_assumptions']['operating_cost_rate'])}，"
        f"目标利润 {pct(e06['pricing_assumptions']['target_profit_rate'])}",
        "",
    ]
    rows = [
        [row["statistic"], row["value"] if isinstance(row["value"], str) else f"{row['value']:,.4f}"]
        for row in e06["simulated_vs_historical"]
    ]
    lines += [md_table(rows, ["统计量", "数值"]), ""]
    rows = [
        [f"{row['lgd']:.4f}", row["label"], f"{row['el_rate']:.4%}",
         f"{row['mean_single_period_rate']:.4%}",
         f"{row['amortizing_rate_at_median_pd']:.4%}" if row["amortizing_rate_at_median_pd"] else "无解"]
        for row in e06["lgd_sensitivity"]
    ]
    lines += [md_table(rows, ["LGD", "类型", "EL/EAD", "单期模型均值", "分期模型(中位PD)"]), ""]
    lines += ["### 期限口径", ""]
    rows = [
        [row["term_months"], pct(row["mean_pd"]), f"{row['monthly_hazard']:.5f}", pct(row["implied_annual_pd"])]
        for row in e06["term_structure"]
    ]
    lines += [md_table(rows, ["期限(月)", "平均PD(全生命周期)", "月度风险率", "折算1年期PD"]), ""]

    lines += ["## 8. E07 审批策略与收益模拟", ""]
    rows = [
        [item["strategy"], pct(item["approval_rate"]), pct(item["actual_default_rate"]),
         f"${item['funded_total'] / 1e6:.1f}M", f"${item['expected_loss_total'] / 1e6:.2f}M",
         f"${item['realized_net_profit'] / 1e6:.2f}M", pct(item["realized_return_rate"])]
        for item in e07["main"]
    ]
    lines += [md_table(rows, ["策略", "通过率", "实际违约率", "资金投放", "预期损失", "事后净收益", "收益率"]), ""]
    lines += ["相同通过率（60%）公平对照：", ""]
    rows = [
        [item["strategy"], pct(item["actual_default_rate"]),
         f"${item['realized_net_profit'] / 1e6:.2f}M", pct(item["realized_return_rate"])]
        for item in e07["fair_comparison"]
    ]
    lines += [md_table(rows, ["策略", "实际违约率", "事后净收益", "收益率"]), ""]
    lines += [
        f"- 阈值（验证集确定）：Logit PD = {e07['thresholds']['logit_pd']:.4f}，"
        f"模型 PD = {e07['thresholds']['machine_learning_pd']:.4f}，收益门槛 = {e07['thresholds']['margin_threshold']:+.3f}",
        "",
        "## 9. 结论",
        "",
        "1. 违约风险由信用质量（FICO）、偿债能力（DTI、贷款收入比）与历史信用行为共同决定，方向与信用风险理论一致。",
        f"2. 四类模型中 {e03['selected_model']} 在验证集取得最高 AUC，测试集 AUC {e03['test']['calibrated']['roc_auc']:.4f}，"
        f"相对 Logit（{logit['test_auc']:.4f}）有所提升，但幅度有限，说明结构化申请特征的信息上限较为明显。",
        "3. SHAP 显示排名靠前的特征与 Logit 方向一致，同时存在非线性（如 DTI、FICO 的阈值效应）。",
        f"4. 校准后 PD 可用于预期损失与定价：测试集 EL/EAD = {pct(el_rows['EL / EAD'])}，模拟利率与历史利率相关系数 "
        f"{next(row['value'] for row in e06['simulated_vs_historical'] if row['statistic'] == '两者相关系数'):.3f}。",
        "5. 相同 60% 通过率下，机器学习筛选相对随机筛选降低了违约率并提高单位资金收益率，但提升幅度有限，",
        "   且属于对历史已发放贷款的反事实模拟。",
        "",
        "## 10. 局限",
        "",
        "- 仅保留已观察到最终状态的贷款，存在选择偏差；Fully Paid 可能包括提前还款，被拒绝申请人不可观测。",
        "- 按放款月份切分并不保证训练标签在验证或测试放款时已知；结果为回顾性时间切分，不构成严格历史时点回测。",
        "- 60 期贷款在 2018Q4 快照前已全部到期，验证/测试集仅含 36 期贷款，60 期 PD 属外推。",
        "- LGD 为静态历史回收估计且未折现；违约时点采用恒定月度风险率假设。",
        "- 定价未考虑利率变化对借款人需求与违约行为的内生影响。",
        "- 收益模拟不代表平台真实利润，也不能外推到全部申请人。",
    ]
    text = "\n".join(lines)
    target = project_path("report/研究结果汇总.md")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    print(f"结果汇总已写入：{target}")
    return text


if __name__ == "__main__":
    build_summary()

