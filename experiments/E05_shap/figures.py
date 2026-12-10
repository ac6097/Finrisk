"""E05 figures: SHAP importance bar, beeswarm, dependence plots and local waterfall plots."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from src.utils.plotting import BLUE, DARK_BLUE, GRAY, LIGHT_GRAY, RED, configure_style, save_figure

configure_style()

FEATURE_LABELS = {
    "fico_mid": "FICO 评分",
    "dti": "债务收入比 DTI",
    "loan_to_income": "贷款/收入",
    "annual_inc": "年收入",
    "annual_inc_log": "年收入（对数）",
    "revol_util": "循环额度使用率",
    "revol_bal": "循环信用余额",
    "loan_amnt": "贷款金额",
    "term": "贷款期限",
    "purpose": "贷款用途",
    "home_ownership": "住房情况",
    "verification_status": "收入核验",
    "emp_length": "就业年限",
    "addr_state": "所在州",
    "application_type": "申请类型",
    "delinq_2yrs": "2年逾期次数",
    "inq_last_6mths": "6月信用查询",
    "open_acc": "开放账户数",
    "total_acc": "账户总数",
    "pub_rec": "公共不良记录",
    "pub_rec_bankruptcies": "破产记录",
    "credit_history_years": "信用历史长度",
    "tax_liens": "税务留置",
    "chargeoff_within_12_mths": "12月内核销",
    "acc_now_delinq": "当前逾期账户",
    "delinq_amnt": "逾期金额",
    "disposable_income_log": "可支配收入（对数）",
    "mths_since_last_delinq": "距上次逾期月数",
    "mths_since_last_record": "距上次公共记录月数",
}


def _label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def plot_shap(
    importance: pd.DataFrame,
    aggregated: pd.DataFrame,
    values: pd.DataFrame,
    base_value: float,
    local: dict,
    probabilities: np.ndarray,
) -> None:
    _plot_importance(importance)
    _plot_beeswarm(importance, aggregated, values)
    _plot_dependence(aggregated, values)
    _plot_local(aggregated, base_value, local, probabilities)


def _plot_importance(importance: pd.DataFrame) -> None:
    frame = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    positions = np.arange(len(frame))
    ax.barh(positions, frame["mean_abs_shap"], color=BLUE, height=0.65)
    ax.set_yticks(positions, [_label(f) for f in frame["feature"]], fontsize=9)
    ax.set_xlabel("平均 |SHAP|（log-odds）")
    ax.set_title("SHAP 全局特征重要性（前 15）")
    total = frame["share"].sum()
    for y, (value, share) in enumerate(zip(frame["mean_abs_shap"], frame["share"])):
        ax.text(value, y, f" {value:.3f} ({share:.1%})", va="center", fontsize=7.8, color="#333333")
    ax.set_xlim(0, frame["mean_abs_shap"].max() * 1.28)
    ax.text(0.98, 0.03, f"图示特征合计贡献 {total:.1%}", transform=ax.transAxes, ha="right", fontsize=8, color=GRAY)
    save_figure(fig, "results/figures/F06_shap_importance.png")


def _swarm_offsets(values: np.ndarray, width: float = 0.34, bins: int = 55, seed: int = 42) -> np.ndarray:
    """Deterministic vertical jitter so that dense regions appear darker (strip/beeswarm hybrid)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-width, width, size=len(values))


def _plot_beeswarm(importance: pd.DataFrame, aggregated: pd.DataFrame, values: pd.DataFrame) -> None:
    frame = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.4, 6.4))
    norm = Normalize(vmin=0.05, vmax=0.95)
    for position, feature in enumerate(frame["feature"]):
        shap_values = aggregated[feature].to_numpy()
        raw = values[feature].to_numpy(dtype=float)
        finite = np.isfinite(raw)
        low, high = np.nanquantile(raw[finite], [0.05, 0.95]) if finite.any() else (0.0, 1.0)
        normalized = np.clip((raw - low) / max(high - low, 1e-9), 0, 1)
        offsets = _swarm_offsets(shap_values)
        colors = plt.cm.Blues(norm(normalized))
        colors[~finite] = np.array([0.75, 0.75, 0.75, 1.0])
        ax.scatter(shap_values, position + offsets, c=colors, s=4.5, alpha=0.85, linewidths=0)
    ax.axvline(0, color=GRAY, linewidth=0.9)
    ax.set_yticks(range(len(frame)), [_label(f) for f in frame["feature"]], fontsize=9)
    ax.set_xlabel("SHAP 值（log-odds）  蓝色越深表示特征取值越大")
    ax.set_title("SHAP Summary Beeswarm（测试集样本）")
    sm = plt.cm.ScalarMappable(cmap="Blues", norm=norm)
    colorbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    colorbar.set_label("特征取值分位（0–1）", fontsize=8.5)
    save_figure(fig, "results/figures/F06_shap_beeswarm.png")


def _plot_dependence(aggregated: pd.DataFrame, values: pd.DataFrame) -> None:
    features = [f for f in ["fico_mid", "dti", "loan_to_income", "revol_util"] if f in aggregated.columns]
    if not features:
        return
    columns = 2
    rows = int(np.ceil(len(features) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(11.0, 3.9 * rows), squeeze=False)
    for ax, feature in zip(axes.ravel(), features):
        raw = values[feature].to_numpy(dtype=float)
        shap_values = aggregated[feature].to_numpy(dtype=float)
        ax.scatter(raw, shap_values, s=5, color=BLUE, alpha=0.32, linewidths=0)
        frame = pd.DataFrame({"x": raw, "y": shap_values}).dropna()
        frame["bin"] = pd.qcut(frame["x"], 12, duplicates="drop")
        grouped = frame.groupby("bin", observed=True).agg(x=("x", "mean"), y=("y", "mean")).reset_index(drop=True)
        ax.plot(grouped["x"], grouped["y"], color=RED, linewidth=2, marker="o", markersize=3)
        ax.axhline(0, color=GRAY, linewidth=0.8, linestyle=":")
        ax.set_xlabel(_label(feature))
        ax.set_ylabel("SHAP 值（log-odds）")
        ax.set_title(f"{_label(feature)} 对违约风险的边际贡献")
    for ax in axes.ravel()[len(features):]:
        ax.set_visible(False)
    save_figure(fig, "results/figures/F06_shap_dependence.png")


def _plot_local(aggregated: pd.DataFrame, base_value: float, local: dict, probabilities: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    for ax, key, title in zip(axes, ["low_risk", "high_risk"], ["低风险借款人（局部解释）", "高风险借款人（局部解释）"]):
        contributions = local[key]["top_contributions"][::-1]
        labels = [_label(item["feature"]) for item in contributions]
        values = [item["shap"] for item in contributions]
        colors = [RED if value > 0 else BLUE for value in values]
        positions = np.arange(len(values))
        ax.barh(positions, values, color=colors, height=0.62)
        ax.set_yticks(positions, labels, fontsize=8.6)
        ax.axvline(0, color="#555555", linewidth=0.9)
        ax.set_xlabel("SHAP 值（log-odds）")
        ax.set_title(f"{title}\n校准后 PD = {local[key]['pd_calibrated']:.2%}", fontsize=11)
        for y, value in zip(positions, values):
            ax.text(value, y, f" {value:+.3f}", va="center", fontsize=7.6, color="#333333")
    fig.suptitle(f"基线期望 log-odds = {base_value:.3f}（红色提升风险，蓝色降低风险）", fontsize=10, color=GRAY)
    save_figure(fig, "results/figures/F06_shap_local.png")

