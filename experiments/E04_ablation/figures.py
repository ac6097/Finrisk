"""E04 figure: feature-group ablation performance and delta to the full model."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.plotting import BLUE, DARK_BLUE, GRAY, LIGHT_BLUE, RED, configure_style, save_figure

configure_style()


def plot_ablation(table: pd.DataFrame) -> None:
    frame = table.iloc[::-1].reset_index(drop=True)
    colors = [DARK_BLUE if config == "base" else (BLUE if config != "with_E" else LIGHT_BLUE) for config in frame["config"]]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.55, 1]})
    positions = np.arange(len(frame))
    axes[0].barh(positions, frame["val_roc_auc"], color=colors, height=0.62)
    axes[0].set_yticks(positions, frame["label"], fontsize=8.6)
    baseline = float(table.loc[table["config"] == "base", "val_roc_auc"].iloc[0])
    axes[0].axvline(baseline, color=GRAY, linestyle="--", linewidth=1)
    axes[0].set_xlim(min(frame["val_roc_auc"]) - 0.02, max(frame["val_roc_auc"]) + 0.012)
    axes[0].set_xlabel("验证集 ROC-AUC")
    axes[0].set_title("特征分组消融：风险区分能力")
    for y, value in zip(positions, frame["val_roc_auc"]):
        axes[0].text(value, y, f" {value:.4f}", va="center", fontsize=8, color="#333333")

    delta = (frame["val_roc_auc"] - baseline) * 1000
    bar_colors = [RED if value < 0 else BLUE for value in delta]
    axes[1].barh(positions, delta, color=bar_colors, height=0.62)
    axes[1].axvline(0, color="#555555", linewidth=1)
    axes[1].set_yticks(positions, [""] * len(frame))
    axes[1].set_xlabel("相对完整基础特征的 AUC 变化（千分点）")
    axes[1].set_title("信息缺失的边际代价")
    for y, value in zip(positions, delta):
        axes[1].text(value, y, f" {value:+.2f}", va="center", fontsize=8, color="#333333")
    save_figure(fig, "results/figures/F05_feature_ablation.png")
