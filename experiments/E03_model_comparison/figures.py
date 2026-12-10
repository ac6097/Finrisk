"""Figures for E03: ROC/PR curves, KS curve, confusion matrices, timing and calibration curves."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.machine_learning.metrics import ks_curve
from src.utils.plotting import BLUE, DARK_BLUE, GRAY, GREEN, LIGHT_BLUE, RED, configure_style, save_figure

configure_style()
COLORS = [BLUE, RED, GREEN, GRAY]


def plot_model_comparison(
    comparison: pd.DataFrame,
    test_comparison: pd.DataFrame,
    eval_predictions: dict[str, np.ndarray],
    y_eval: np.ndarray,
    y_test: np.ndarray,
    test_predictions: np.ndarray,
    calibration_comparison: pd.DataFrame,
    calibration_tables: list[pd.DataFrame],
    metrics_test: dict,
) -> None:
    _plot_curves(eval_predictions, y_eval, comparison)
    _plot_ks(y_test, test_predictions)
    _plot_confusion(metrics_test)
    _plot_timing(comparison)
    _plot_calibration(calibration_tables)
    _plot_metric_bars(comparison, test_comparison)


def _plot_curves(eval_predictions: dict[str, np.ndarray], y_eval: np.ndarray, comparison: pd.DataFrame) -> None:
    labels = dict(zip(comparison["model"], comparison["model_label"]))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for color, (model, probabilities) in zip(COLORS, eval_predictions.items()):
        fpr, tpr, _ = roc_curve(y_eval, probabilities)
        auc = roc_auc_score(y_eval, probabilities)
        axes[0].plot(fpr, tpr, color=color, label=f"{labels.get(model, model)} (AUC={auc:.3f})")
        precision, recall, _ = precision_recall_curve(y_eval, probabilities)
        ap = average_precision_score(y_eval, probabilities)
        keep = recall >= 0.01
        axes[1].plot(recall[keep], precision[keep], color=color, label=f"{labels.get(model, model)} (AP={ap:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle=":", color="#999999", linewidth=1)
    axes[0].set_xlabel("假阳性率 FPR")
    axes[0].set_ylabel("真阳性率 TPR")
    axes[0].set_title("ROC 曲线（验证集）")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[1].set_xlabel("召回率 Recall")
    axes[1].set_ylabel("精确率 Precision")
    axes[1].set_title("PR 曲线（验证集）")
    axes[1].legend(loc="upper right", fontsize=8.5)
    save_figure(fig, "results/figures/F03_roc_pr_curves.png")


def _plot_ks(y_test: np.ndarray, probabilities: np.ndarray) -> None:
    curve = ks_curve(y_test, probabilities, bins=50)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    population = curve["bucket"] / curve["bucket"].max()
    ax.plot(population, curve["cum_bad_rate"], color=RED, label="累计违约占比")
    ax.plot(population, curve["cum_good_rate"], color=BLUE, label="累计正常占比")
    peak = curve["ks"].idxmax()
    ax.vlines(
        population.iloc[peak],
        curve["cum_good_rate"].iloc[peak],
        curve["cum_bad_rate"].iloc[peak],
        color=GRAY,
        linestyle="--",
    )
    ax.annotate(
        f"KS = {curve['ks'].max():.3f}",
        (population.iloc[peak], (curve["cum_bad_rate"].iloc[peak] + curve["cum_good_rate"].iloc[peak]) / 2),
        textcoords="offset points",
        xytext=(8, 0),
        fontsize=9,
        color="#333333",
    )
    ax.set_xlabel("按预测违约概率从高到低累计的样本占比")
    ax.set_ylabel("累计占比")
    ax.set_title("KS 曲线（测试集）")
    ax.legend(loc="lower right")
    save_figure(fig, "results/figures/F03_ks_curve.png")


def _plot_confusion(metrics: dict) -> None:
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=float)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(matrix, cmap="Blues", alpha=0.85)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(matrix[i, j]):,}", ha="center", va="center", fontsize=12, color="#1B1B1B")
    ax.set_xticks([0, 1], ["预测正常", "预测违约"])
    ax.set_yticks([0, 1], ["实际正常", "实际违约"])
    ax.set_title(f"混淆矩阵（测试集，阈值 {metrics['threshold']:.2f}）")
    ax.grid(False)
    save_figure(fig, "results/figures/F03_confusion_matrix.png")


def _plot_timing(comparison: pd.DataFrame) -> None:
    frame = comparison.sort_values("train_seconds")
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    positions = np.arange(len(frame))
    ax.barh(positions, frame["train_seconds"], color=LIGHT_BLUE, height=0.6)
    ax.set_yticks(positions, frame["model_label"])
    ax.set_xlabel("单次训练耗时（秒，含预处理）")
    ax.set_title("模型训练耗时对照")
    for y, value in zip(positions, frame["train_seconds"]):
        ax.text(value, y, f" {value:.1f}s", va="center", fontsize=8.5, color="#333333")
    save_figure(fig, "results/figures/F03_training_time.png")


def _plot_calibration(tables: list[pd.DataFrame]) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    colors = {"uncalibrated": GRAY, "platt": BLUE, "isotonic": DARK_BLUE}
    labels = {"uncalibrated": "未校准", "platt": "Platt Scaling", "isotonic": "Isotonic"}
    for table in tables:
        method = str(table["calibration_method"].iloc[0])
        ax.plot(
            table["mean_predicted_pd"],
            table["observed_default_rate"],
            marker="o",
            markersize=4,
            color=colors.get(method, GRAY),
            label=labels.get(method, method),
        )
    ax.plot([0, 0.6], [0, 0.6], linestyle=":", color="#999999", linewidth=1, label="完美校准")
    ax.set_xlabel("预测违约概率（分箱均值）")
    ax.set_ylabel("实际违约率")
    ax.set_title("概率校准曲线（验证集）")
    ax.legend(loc="upper left", fontsize=8.5)
    save_figure(fig, "results/figures/F03_calibration_curve.png")


def _plot_metric_bars(comparison: pd.DataFrame, test_comparison: pd.DataFrame) -> None:
    order = [m for m in comparison["model_label"] if m in set(test_comparison["model_label"])]
    frame = comparison.set_index("model_label").loc[order]
    test_ordered = test_comparison.set_index("model_label").reindex(frame.index)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    positions = np.arange(len(frame))
    axes[0].bar(positions - 0.2, frame["val_roc_auc"], width=0.38, color=LIGHT_BLUE, label="验证集 AUC")
    axes[0].bar(positions + 0.2, test_ordered["roc_auc"], width=0.38, color=BLUE, label="测试集 AUC")
    axes[0].set_xticks(positions, frame.index, rotation=12)
    axes[0].set_ylim(0.5, max(frame["val_roc_auc"].max(), test_ordered["roc_auc"].max()) + 0.05)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("风险区分能力对照")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[1].bar(positions - 0.2, frame["val_ks"], width=0.38, color=LIGHT_BLUE, label="验证集 KS")
    axes[1].bar(positions + 0.2, test_ordered["ks"], width=0.38, color=BLUE, label="测试集 KS")
    axes[1].set_xticks(positions, frame.index, rotation=12)
    axes[1].set_ylabel("KS")
    axes[1].set_title("KS 统计量对照")
    axes[1].legend(fontsize=8.5, loc="lower right")
    save_figure(fig, "results/figures/F03_model_metric_comparison.png")

