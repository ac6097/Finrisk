"""E07 figures: strategy comparison, fair comparison, risk-return frontier and cumulative profit."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.plotting import BLUE, DARK_BLUE, GRAY, LIGHT_BLUE, RED, configure_style, save_figure

configure_style()
STRATEGY_COLORS = [GRAY, LIGHT_BLUE, BLUE, DARK_BLUE]


def plot_simulation(main: pd.DataFrame, fair: pd.DataFrame, sweep: pd.DataFrame, curve: pd.DataFrame) -> None:
    _plot_main(main)
    _plot_fair(fair)
    _plot_frontier(sweep)
    _plot_curve(curve)


def _plot_main(main: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    positions = np.arange(len(main))
    axes[0].bar(positions, main["actual_default_rate"], color=STRATEGY_COLORS, width=0.55)
    axes[0].set_xticks(positions, [s.split(" ")[0] + "\n" + " ".join(s.split(" ")[1:]) for s in main["strategy"]], fontsize=8.2)
    axes[0].set_ylabel("实际违约率")
    axes[0].yaxis.set_major_formatter(lambda x, _: f"{x:.1%}")
    axes[0].set_title("不同审批策略的违约率")
    for x, value in zip(positions, main["actual_default_rate"]):
        axes[0].text(x, value, f"{value:.2%}", ha="center", va="bottom", fontsize=8.5)

    axes[1].bar(positions, main["realized_return_rate"], color=STRATEGY_COLORS, width=0.55)
    axes[1].set_xticks(positions, [s.split(" ")[0] + "\n" + " ".join(s.split(" ")[1:]) for s in main["strategy"]], fontsize=8.2)
    axes[1].set_ylabel("实际资金收益率")
    axes[1].yaxis.set_major_formatter(lambda x, _: f"{x:.1%}")
    axes[1].set_title("不同审批策略的事后资金收益率")
    for x, value in zip(positions, main["realized_return_rate"]):
        axes[1].text(x, value, f"{value:.2%}", ha="center", va="bottom", fontsize=8.5)
    save_figure(fig, "results/figures/F08_strategy_comparison.png")


def _plot_fair(fair: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    positions = np.arange(len(fair))
    labels = [s.replace("Strategy ", "S") for s in fair["strategy"]]
    axes[0].bar(positions, fair["actual_default_rate"], color=STRATEGY_COLORS, width=0.55)
    axes[0].set_xticks(positions, labels, fontsize=8.4)
    axes[0].set_ylabel("实际违约率")
    axes[0].yaxis.set_major_formatter(lambda x, _: f"{x:.1%}")
    axes[0].set_title("公平对照：相同通过率（60%）下的违约率")
    for x, value in zip(positions, fair["actual_default_rate"]):
        axes[0].text(x, value, f"{value:.2%}", ha="center", va="bottom", fontsize=8.5)

    axes[1].bar(positions, fair["realized_net_profit"] / 1e6, color=STRATEGY_COLORS, width=0.55)
    axes[1].set_xticks(positions, labels, fontsize=8.4)
    axes[1].set_ylabel("事后净收益（百万美元）")
    axes[1].set_title("相同通过率下的事后净收益")
    for x, value in zip(positions, fair["realized_net_profit"] / 1e6):
        axes[1].text(x, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8.5)
    save_figure(fig, "results/figures/F08_fair_comparison.png")


def _plot_frontier(sweep: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.plot(sweep["approval_rate"], sweep["actual_default_rate"], color=BLUE, marker="o", markersize=4, label="实际违约率")
    ax.plot(sweep["approval_rate"], sweep["expected_default_rate"], color=GRAY, linestyle="--", linewidth=1.3, label="平均预测 PD")
    ax.set_xlabel("贷款通过率")
    ax.set_ylabel("违约率")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.1%}")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.set_title("审批通过率与违约率的关系（以机器学习 PD 排序）")
    ax2 = ax.twinx()
    ax2.plot(sweep["approval_rate"], sweep["realized_return_rate"], color=RED, marker="s", markersize=3.5, label="事后资金收益率")
    ax2.set_ylabel("事后资金收益率")
    ax2.yaxis.set_major_formatter(lambda x, _: f"{x:.1%}")
    ax2.grid(False)
    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(handles, ["实际违约率", "平均预测 PD", "事后资金收益率"], loc="upper left", fontsize=8.5)
    save_figure(fig, "results/figures/F08_risk_return_tradeoff.png")


def _plot_curve(curve: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(curve["approved_share"], curve["cum_realized_profit"] / 1e6, color=BLUE, label="累计事后净收益")
    ax.plot(curve["approved_share"], curve["cum_expected_profit"] / 1e6, color=GRAY, linestyle="--", label="累计预期净收益")
    ax.axvline(0.60, color=RED, linestyle=":", linewidth=1.2, label="60% 通过率")
    ax.set_xlabel("按预测 PD 从低到高批准的比例")
    ax.set_ylabel("累计净收益（百万美元）")
    ax.set_title("贷款排序与累计收益")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.legend(fontsize=8.5, loc="upper left")
    save_figure(fig, "results/figures/F08_profit_curve.png")

