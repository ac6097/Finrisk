"""E01 figures: academic-style, white background, black/grey/low-saturation blue palette."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.plotting import BLUE, DARK_BLUE, GRAY, LIGHT_BLUE, RED, configure_style, save_figure

configure_style()

PURPOSE_LABELS = {
    "debt_consolidation": "债务合并",
    "credit_card": "信用卡还款",
    "home_improvement": "家装",
    "other": "其他",
    "major_purchase": "大额消费",
    "medical": "医疗",
    "small_business": "小企业",
    "car": "汽车",
    "moving": "搬家",
    "vacation": "度假",
    "house": "购房",
    "wedding": "婚礼",
    "renewable_energy": "新能源",
    "educational": "教育",
}


def plot_eda(summary: dict, tables: dict[str, pd.DataFrame], correlation: pd.DataFrame, frame: pd.DataFrame) -> None:
    _plot_target_and_year(tables)
    _plot_gradients(tables)
    _plot_categorical(tables)
    _plot_term_and_rate(tables)
    _plot_correlation(correlation)
    _plot_distributions(frame)


def _plot_target_and_year(tables: dict[str, pd.DataFrame]) -> None:
    balance = tables["target_balance"]
    by_year = tables["by_year"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    axes[0].bar(balance["status"], balance["loans"], color=[BLUE, RED], width=0.5)
    for x, (loans, share) in enumerate(zip(balance["loans"], balance["share"])):
        axes[0].text(x, loans, f"{loans:,}\n({share:.1%})", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylabel("贷款笔数")
    axes[0].set_title("正常还款与违约样本分布")
    axes[0].set_ylim(0, balance["loans"].max() * 1.18)

    axes[1].bar(by_year["year"], by_year["loans"], color=LIGHT_BLUE, width=0.65, label="贷款笔数")
    axes[1].set_xlabel("放款年份")
    axes[1].set_ylabel("贷款笔数")
    axes[1].set_title("各年度贷款规模与违约率")
    twin = axes[1].twinx()
    twin.plot(by_year["year"], by_year["default_rate"], color=DARK_BLUE, marker="o", markersize=4, label="违约率")
    twin.set_ylabel("违约率")
    twin.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    twin.grid(False)
    handles = axes[1].get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    axes[1].legend(handles, ["贷款笔数", "违约率"], loc="upper left", fontsize=8.5)
    save_figure(fig, "results/figures/F02_target_and_year.png")


def _plot_gradients(tables: dict[str, pd.DataFrame]) -> None:
    specs = [
        ("by_fico", "FICO 评分区间", "FICO 评分与违约率"),
        ("by_dti", "DTI 区间（%）", "债务收入比与违约率"),
        ("by_income", "年收入区间（美元）", "收入水平与违约率"),
        ("by_amount", "贷款金额区间（美元）", "贷款金额与违约率"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.4))
    for ax, (key, xlabel, title) in zip(axes.ravel(), specs):
        table = tables[key]
        positions = np.arange(len(table))
        ax.bar(positions, table["default_rate"], color=BLUE, width=0.62)
        ax.set_xticks(positions, table["band"].astype(str), rotation=30, ha="right", fontsize=8.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("违约率")
        ax.set_title(title)
        ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
        for x, value in zip(positions, table["default_rate"]):
            ax.text(x, value, f"{value:.1%}", ha="center", va="bottom", fontsize=7.2, color="#333333")
        ax.set_ylim(0, table["default_rate"].max() * 1.22)
    fig.tight_layout(h_pad=2.8, w_pad=2.0)
    save_figure(fig, "results/figures/F02_risk_gradients.png")


def _plot_categorical(tables: dict[str, pd.DataFrame]) -> None:
    purpose = tables["by_purpose"].head(10).iloc[::-1]
    grade = tables["by_grade"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    axes[0].barh(purpose["purpose"], purpose["default_rate"], color=BLUE, height=0.62)
    axes[0].set_yticks(
        range(len(purpose)),
        [PURPOSE_LABELS.get(value, value) for value in purpose["purpose"]],
        fontsize=9,
    )
    axes[0].set_xlabel("违约率")
    axes[0].set_title("不同贷款用途的违约率")
    axes[0].xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    for y, value in enumerate(purpose["default_rate"]):
        axes[0].text(value, y, f" {value:.1%}", va="center", fontsize=8)
    axes[0].set_xlim(0, purpose["default_rate"].max() * 1.25)

    positions = np.arange(len(grade))
    axes[1].bar(positions, grade["default_rate"], color=LIGHT_BLUE, width=0.6, label="违约率")
    axes[1].set_xticks(positions, grade["grade"])
    axes[1].set_xlabel("平台信用等级")
    axes[1].set_ylabel("违约率")
    axes[1].set_title("平台信用等级：违约率与历史利率")
    axes[1].yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    twin = axes[1].twinx()
    twin.plot(positions, grade["mean_int_rate"], color=RED, marker="o", markersize=5, label="平均利率")
    twin.set_ylabel("平均贷款利率（%）")
    twin.grid(False)
    handles = axes[1].get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    axes[1].legend(handles, ["违约率", "平均利率"], loc="upper left", fontsize=8.5)
    save_figure(fig, "results/figures/F02_categorical_risk.png")


def _plot_term_and_rate(tables: dict[str, pd.DataFrame]) -> None:
    term = tables["by_term"]
    rate = tables["rate_vs_default"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    positions = np.arange(len(term))
    axes[0].bar(positions, term["default_rate"], color=[BLUE, DARK_BLUE], width=0.45)
    axes[0].set_xticks(positions, term["term"])
    axes[0].set_xlabel("贷款期限")
    axes[0].set_ylabel("违约率")
    axes[0].set_title("不同贷款期限的违约率")
    axes[0].yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    for x, value in zip(positions, term["default_rate"]):
        axes[0].text(x, value, f"{value:.1%}", ha="center", va="bottom", fontsize=9)

    axes[1].plot(rate["mean_int_rate"], rate["default_rate"], color=BLUE, marker="o", markersize=5)
    for _, row in rate.iterrows():
        axes[1].annotate(
            f"{row['loans'] / 1000:.0f}k", (row["mean_int_rate"], row["default_rate"]), fontsize=7, color=GRAY
        )
    axes[1].set_xlabel("历史贷款平均利率（%，按利率十分位分组）")
    axes[1].set_ylabel("实际违约率")
    axes[1].set_title("历史利率与实际违约率")
    axes[1].yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    save_figure(fig, "results/figures/F02_term_and_rate.png")


def _plot_correlation(correlation: pd.DataFrame) -> None:
    labels = {
        "loan_amnt": "贷款金额", "annual_inc": "年收入", "dti": "DTI", "fico_mid": "FICO",
        "revol_util": "额度使用率", "revol_bal": "循环余额", "delinq_2yrs": "2年逾期",
        "inq_last_6mths": "6月查询", "open_acc": "开放账户", "total_acc": "账户总数",
        "pub_rec": "公共记录", "credit_history_years": "信用历史", "loan_to_income": "贷款收入比",
        "int_rate": "利率", "default": "违约",
    }
    frame = correlation.rename(index=labels, columns=labels)
    fig, ax = plt.subplots(figsize=(8.6, 7.0))
    image = ax.imshow(frame.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(frame)), frame.columns, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(frame)), frame.index, fontsize=8.5)
    for i in range(len(frame)):
        for j in range(len(frame)):
            value = frame.iloc[i, j]
            if abs(value) >= 0.12:
                ax.text(
                    j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.6,
                    color="white" if abs(value) > 0.45 else "#222222",
                )
    ax.grid(False)
    ax.set_title("主要数值特征 Spearman 相关系数")
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    save_figure(fig, "results/figures/F02_correlation.png")


def _plot_distributions(frame: pd.DataFrame) -> None:
    specs = [
        ("fico_mid", "FICO 评分", (600, 850)),
        ("dti", "债务收入比 DTI（%）", (0, 45)),
        ("annual_inc", "年收入（万美元）", None),
        ("revol_util", "循环额度使用率（%）", (0, 100)),
        ("loan_amnt", "贷款金额（万美元）", None),
        ("int_rate", "历史贷款利率（%）", (0, 32)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.8))
    for ax, (column, label, limits) in zip(axes.ravel(), specs):
        data = frame[[column, "default"]].dropna()
        values = data[column].astype(float)
        if column in {"annual_inc", "loan_amnt"}:
            values = values / 10000
            limits = (0, 25) if column == "annual_inc" else (0, 4)
        groups = [values[data["default"] == 0], values[data["default"] == 1]]
        box = ax.boxplot(groups, patch_artist=True, widths=0.45, showfliers=False, medianprops={"color": "#111111"})
        for patch, color in zip(box["boxes"], [LIGHT_BLUE, "#C9A0A0"]):
            patch.set_facecolor(color)
            patch.set_edgecolor("#555555")
        ax.set_xticks([1, 2], ["正常", "违约"])
        ax.set_ylabel(label)
        if limits:
            ax.set_ylim(*limits)
        ax.set_title(label.replace("（", " ").replace("）", ""))
    fig.suptitle("主要特征在正常与违约样本间的分布差异", fontsize=13)
    fig.tight_layout()
    save_figure(fig, "results/figures/F02_distributions.png")

