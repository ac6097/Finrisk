"""E02 figures: Logit coefficient / odds-ratio plot and average marginal effects."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.plotting import BLUE, DARK_BLUE, GRAY, RED, configure_style, save_figure

configure_style()


def plot_logit(coef_table: pd.DataFrame, marginal: pd.DataFrame) -> None:
    _plot_coefficients(coef_table)
    _plot_marginal_effects(marginal)


def _plot_coefficients(coef_table: pd.DataFrame) -> None:
    frame = coef_table[coef_table["variable"] != "const"].copy()
    frame = frame.reindex(frame["coef"].abs().sort_values(ascending=False).index).head(14).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    positions = np.arange(len(frame))
    colors = [RED if value > 0 else BLUE for value in frame["coef"]]
    ax.hlines(positions, frame["ci_low"], frame["ci_high"], color=colors, linewidth=2)
    ax.scatter(frame["coef"], positions, color=colors, s=28, zorder=3)
    ax.axvline(0, color="#666666", linewidth=0.9, linestyle="--")
    ax.set_yticks(positions, [f"{row.description}" for row in frame.itertuples()], fontsize=8.4)
    ax.set_xlabel("Logit 系数（对数几率），误差线为 95% 置信区间")
    ax.set_title("Logit 回归系数（按绝对影响排序，前 14 项）")
    save_figure(fig, "results/figures/F04_logit_coefficients.png")


def _plot_marginal_effects(marginal: pd.DataFrame) -> None:
    frame = marginal.copy()
    frame = frame.reindex(frame["dy_dx"].abs().sort_values(ascending=False).index).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    positions = np.arange(len(frame))
    colors = [RED if value > 0 else BLUE for value in frame["dy_dx"]]
    ax.hlines(positions, frame["ci_low"] * 100, frame["ci_high"] * 100, color=colors, linewidth=2)
    ax.scatter(frame["dy_dx"] * 100, positions, color=colors, s=28, zorder=3)
    ax.axvline(0, color="#666666", linewidth=0.9, linestyle="--")
    ax.set_yticks(positions, [row.description for row in frame.itertuples()], fontsize=8.4)
    ax.set_xlabel("平均边际效应（违约概率变化，百分点）")
    ax.set_title("平均边际效应（AME）：解释变量对违约概率的影响")
    save_figure(fig, "results/figures/F04_marginal_effects.png")
