"""E06 figures: calibration curves, PD-rate curves, term/cost sensitivity, simulated vs historical."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.plotting import BLUE, DARK_BLUE, GRAY, LIGHT_BLUE, RED, configure_style, save_figure

configure_style()
LGD_COLORS = ["#8FAAC4", "#2E5C8A", "#4F6D8F", "#A63A3A"]


def plot_pricing(
    calibration: pd.DataFrame,
    loan_pricing: pd.DataFrame,
    curves: dict,
    cost_curves: dict,
    term_curves: dict,
    base_lgd: float,
    el: np.ndarray,
) -> None:
    _plot_calibration(calibration)
    _plot_pd_curves(curves, base_lgd)
    _plot_sensitivities(cost_curves, term_curves, base_lgd)
    _plot_simulated_vs_historical(loan_pricing)
    _plot_el(loan_pricing, el)


def _plot_calibration(calibration: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    colors = {"uncalibrated": GRAY, "platt": BLUE, "isotonic": DARK_BLUE}
    labels = {"uncalibrated": "未校准", "platt": "Platt Scaling", "isotonic": "Isotonic"}
    for method, frame in calibration.groupby("method"):
        ax.plot(
            frame["mean_predicted_pd"], frame["observed_default_rate"],
            marker="o", markersize=4, color=colors.get(method, GRAY), label=labels.get(method, method),
        )
    limit = float(calibration["mean_predicted_pd"].max()) * 1.05
    ax.plot([0, limit], [0, limit], linestyle=":", color="#999999", linewidth=1, label="完美校准")
    ax.set_xlabel("预测违约概率（分箱均值）")
    ax.set_ylabel("实际违约率")
    ax.set_title("概率校准效果（验证集）")
    ax.legend(loc="upper left", fontsize=8.5)
    save_figure(fig, "results/figures/F07_calibration.png")


def _plot_pd_curves(curves: dict, base_lgd: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
    for color, (lgd, curve) in zip(LGD_COLORS, sorted(curves.items())):
        label = f"LGD={lgd:.2f}" + ("（历史估计）" if abs(lgd - base_lgd) < 0.01 else "")
        axes[0].plot(curve["pd"], curve["amortizing"] * 100, color=color, label=label)
    axes[0].set_xlabel("全生命周期违约概率 PD")
    axes[0].set_ylabel("模拟年化利率（%）")
    axes[0].set_title("分期现金流模型：PD 与模拟利率")
    axes[0].xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    axes[0].legend(fontsize=8.5)

    primary = curves[min(curves, key=lambda key: abs(key - base_lgd))]
    axes[1].plot(primary["pd"], primary["single_period"] * 100, color=GRAY, linestyle="--", label="单期简化模型")
    axes[1].plot(primary["pd"], primary["amortizing"] * 100, color=BLUE, label="分期现金流模型（36期）")
    axes[1].set_xlabel("全生命周期违约概率 PD")
    axes[1].set_ylabel("模拟年化利率（%）")
    axes[1].set_title("两种定价模型对照（LGD = 历史估计）")
    axes[1].xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    axes[1].legend(fontsize=8.5)
    save_figure(fig, "results/figures/F07_pd_rate_curves.png")


def _plot_sensitivities(cost_curves: dict, term_curves: dict, base_lgd: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
    for color, (cost, curve) in zip(LGD_COLORS, sorted(cost_curves.items())):
        axes[0].plot(curve["pd"], curve["amortizing"] * 100, color=color, label=f"资金成本 {cost:.0%}")
    axes[0].set_xlabel("全生命周期违约概率 PD")
    axes[0].set_ylabel("模拟年化利率（%）")
    axes[0].set_title("资金成本敏感性（36期）")
    axes[0].xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    axes[0].legend(fontsize=8.5)

    for color, (term, curve) in zip([BLUE, RED], sorted(term_curves.items())):
        axes[1].plot(curve["pd"], curve["amortizing"] * 100, color=color, label=f"{term} 期")
    axes[1].set_xlabel("全生命周期违约概率 PD")
    axes[1].set_ylabel("模拟年化利率（%）")
    axes[1].set_title("期限结构差异（LGD = 历史估计）")
    axes[1].xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    axes[1].legend(fontsize=8.5)
    save_figure(fig, "results/figures/F07_pricing_sensitivity.png")


def _plot_simulated_vs_historical(loan_pricing: pd.DataFrame) -> None:
    frame = loan_pricing.dropna(subset=["annual_rate"]).copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    axes[0].scatter(frame["historical_rate"], frame["annual_rate"] * 100, s=4, alpha=0.25, color=BLUE, linewidths=0)
    low = min(frame["historical_rate"].min(), frame["annual_rate"].min() * 100)
    high = max(frame["historical_rate"].max(), frame["annual_rate"].max() * 100)
    axes[0].plot([low, high], [low, high], color=RED, linestyle="--", linewidth=1, label="45° 线")
    axes[0].set_xlabel("LendingClub 历史利率（%）")
    axes[0].set_ylabel("模拟年化利率（%）")
    axes[0].set_title("模拟定价与历史定价对照（测试集）")
    axes[0].legend(fontsize=8.5, loc="upper left")

    difference = (frame["annual_rate"] * 100 - frame["historical_rate"])
    axes[1].hist(difference, bins=50, color=LIGHT_BLUE, edgecolor="white")
    axes[1].axvline(0, color=RED, linestyle="--", linewidth=1)
    axes[1].axvline(difference.mean(), color=DARK_BLUE, linewidth=1.4, label=f"均值 {difference.mean():+.2f}pp")
    axes[1].set_xlabel("模拟利率 - 历史利率（百分点）")
    axes[1].set_ylabel("贷款笔数")
    axes[1].set_title("定价差异分布")
    axes[1].legend(fontsize=8.5)
    save_figure(fig, "results/figures/F07_simulated_vs_historical.png")


def _plot_el(loan_pricing: pd.DataFrame, el: np.ndarray) -> None:
    frame = loan_pricing.copy()
    frame["el_rate"] = el / frame["ead"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for label, color in [(0, LIGHT_BLUE), (1, RED)]:
        subset = frame[frame["default"] == label]["el_rate"]
        ax.hist(subset, bins=50, alpha=0.65, color=color, label="实际正常" if label == 0 else "实际违约", density=True)
    ax.set_xlabel("预期损失率 EL / EAD")
    ax.set_ylabel("密度")
    ax.set_title("贷款层面预期信用损失分布")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.legend(fontsize=8.5)
    save_figure(fig, "results/figures/F07_expected_loss.png")

