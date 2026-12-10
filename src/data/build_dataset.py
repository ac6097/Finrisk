"""Phase 1 - build the leakage-controlled modelling dataset and the chronological 7:2:1 split.

Run:  python -m src.data.build_dataset

Outputs
-------
data/processed/loans.parquet          features + label + split assignment
data/processed/loan_outcomes.parquet  post-origination outcomes (E7 only, never model input)
data/processed/lgd_reference.json     historical LGD estimate used by the pricing module
results/tables/T01_split_summary.csv  split sizes / default rates / issue-date ranges
results/metrics/dataset_summary.json  machine-readable dataset audit + split record
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.features.spec import (
    META_COLUMNS,
    OUTCOME_COLUMNS,
    RAW_FEATURE_COLUMNS,
    clean_loan_frame,
    engineer_features,
)
from src.utils.io import banner, ensure_dir, load_config, save_json, save_table


def _stringify_id(value) -> str | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return str(int(value))
    return str(value)


def _load_eligible(cfg: dict, chunk_size: int = 200000) -> pd.DataFrame:
    """Chunked read + label definition + maturity filter (raw file is never modified)."""
    raw_path = cfg["paths"]["raw_file"]
    usecols = sorted(set(RAW_FEATURE_COLUMNS + META_COLUMNS + OUTCOME_COLUMNS))
    positives = list(cfg["label"]["positive_statuses"])
    negatives = list(cfg["label"]["negative_statuses"])
    snapshot = pd.Timestamp(cfg["dataset"]["snapshot_date"])
    buffer = pd.DateOffset(months=int(cfg["dataset"]["maturity_buffer_months"]))

    parts: list[pd.DataFrame] = []
    scanned = 0
    for chunk in pd.read_csv(raw_path, usecols=usecols, chunksize=chunk_size, low_memory=False):
        scanned += len(chunk)
        frame = clean_loan_frame(chunk)
        resolved = frame["loan_status"].isin(positives + negatives)
        maturity = frame["issue_date"] + frame["term_months"].apply(
            lambda t: pd.DateOffset(months=int(t)) if pd.notna(t) else pd.NaT
        ) + buffer
        keep = resolved & maturity.le(snapshot) & frame["issue_date"].notna() & frame["term_months"].notna()
        frame = frame.loc[keep].copy()
        if frame.empty:
            continue
        frame["default"] = frame["loan_status"].isin(positives).astype("int8")
        frame["id"] = frame["id"].map(_stringify_id)
        parts.append(frame)
        print(f"  scanned {scanned:,} rows | eligible {sum(len(p) for p in parts):,}", flush=True)

    data = pd.concat(parts, ignore_index=True)
    return data.sort_values(["issue_date", "id"], kind="stable").reset_index(drop=True)


def _assign_splits(data: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    n = len(data)
    train_ratio = float(cfg["split"]["train"])
    val_ratio = float(cfg["split"]["validation"])
    train_end = int(round(n * train_ratio))
    val_end = int(round(n * (train_ratio + val_ratio)))
    split = np.full(n, "test", dtype=object)
    split[:train_end] = "train"
    split[train_end:val_end] = "validation"
    data["split"] = split

    # validation is internally split into model-selection / calibration-fit / calibration-evaluation
    rng = np.random.default_rng(int(cfg["split"]["seed"]))
    val_idx = np.where(split == "validation")[0]
    parts = cfg["split"]["validation_parts"]
    order = rng.permutation(val_idx)
    n_sel = int(len(order) * float(parts["select"]))
    n_cal = int(len(order) * float(parts["calibrate"]))
    assignment = np.array(["select"] * len(order), dtype=object)
    assignment[n_sel : n_sel + n_cal] = "calibrate"
    assignment[n_sel + n_cal :] = "evaluate"
    data["validation_part"] = None
    data.loc[order, "validation_part"] = assignment
    return data


def build_dataset(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config("data")
    processed = ensure_dir(cfg["paths"]["processed_dir"])
    tables_dir = ensure_dir(cfg["paths"]["tables_dir"])
    metrics_dir = ensure_dir(cfg["paths"]["metrics_dir"])

    print("读取原始数据（分块）...")
    data = _load_eligible(cfg)
    data = _assign_splits(data, cfg)
    print(f"符合条件的已结清样本：{len(data):,}")

    train_mask = data["split"] == "train"
    income_cap = float(data.loc[train_mask, "annual_inc"].quantile(0.999))
    data = engineer_features(data, annual_inc_cap=income_cap)

    feature_columns = [
        "id", "issue_date", "issue_d", "loan_status", "default", "split", "validation_part",
        "term_months", "int_rate", "funded_amnt", "loan_amnt",
    ] + [c for c in RAW_FEATURE_COLUMNS if c in data.columns] + [
        "annual_inc_log", "loan_to_income", "disposable_income_log", "fico_mid", "credit_history_years",
    ]
    feature_columns = list(dict.fromkeys(feature_columns))
    loans = data[feature_columns].copy()
    for column in ["loan_status", "term", "purpose", "home_ownership", "verification_status",
                   "application_type", "addr_state", "grade", "sub_grade", "issue_d"]:
        loans[column] = loans[column].astype(str)
    loans["issue_date"] = pd.to_datetime(loans["issue_date"])
    loans.to_parquet(processed / "loans.parquet", index=False)

    outcome_columns = [
        "id", "issue_date", "split", "validation_part", "default", "loan_amnt", "funded_amnt",
        "term_months", "int_rate", "installment", "grade",
    ] + OUTCOME_COLUMNS
    outcome_columns = list(dict.fromkeys(outcome_columns))
    outcomes = data[[c for c in outcome_columns if c in data.columns]].copy()
    outcomes["issue_date"] = pd.to_datetime(outcomes["issue_date"])
    outcomes.to_parquet(processed / "loan_outcomes.parquet", index=False)

    # ---- historical LGD estimate (training split only) -------------------
    train = data[train_mask]
    charged = train[train["default"] == 1].copy()
    recovered = (
        charged["total_rec_prncp"].fillna(0)
        + charged["recoveries"].fillna(0)
        - charged["collection_recovery_fee"].fillna(0)
    )
    lgd = (1.0 - recovered / charged["funded_amnt"].replace(0, np.nan)).clip(
        float(cfg["label"].get("lgd_floor", 0.05)), float(cfg["label"].get("lgd_cap", 0.95))
    )
    lgd_info = {
        "definition": "LGD = 1 - (已回收本金 + 回收金额 - 催收费用) / 放款金额，单笔截断于 [0.05, 0.95]",
        "sample": "训练集内 Charged Off 贷款",
        "n_defaulted_loans": int(len(charged)),
        "mean": float(lgd.mean()),
        "median": float(lgd.median()),
        "p25": float(lgd.quantile(0.25)),
        "p75": float(lgd.quantile(0.75)),
        "by_term": {str(int(k)): float(v) for k, v in lgd.groupby(charged["term_months"]).mean().items()},
        "caveat": "回收金额与催收费用为平台最终口径，未折现；该估计反映历史回收结果而非未来情景，定价中使用情景敏感性分析",
    }
    save_json(lgd_info, processed / "lgd_reference.json")

    # ---- split record ----------------------------------------------------
    def _range(frame: pd.DataFrame) -> tuple[str, str]:
        return (
            frame["issue_date"].min().strftime("%Y-%m"),
            frame["issue_date"].max().strftime("%Y-%m"),
        )

    rows = []
    for split_name in ["train", "validation", "test"]:
        subset = data[data["split"] == split_name]
        start, end = _range(subset)
        rows.append(
            {
                "split": split_name,
                "n": len(subset),
                "share": len(subset) / len(data),
                "default_rate": subset["default"].mean(),
                "issue_start": start,
                "issue_end": end,
                "term_36_share": (subset["term_months"] == 36).mean(),
            }
        )
    split_summary = pd.DataFrame(rows)
    save_table(split_summary, tables_dir / "T01_split_summary.csv")

    part_rows = []
    for part in ["select", "calibrate", "evaluate"]:
        subset = data[data["validation_part"] == part]
        part_rows.append(
            {"part": part, "n": len(subset), "share_of_validation": len(subset) / max(len(data[data["split"] == "validation"]), 1),
             "default_rate": subset["default"].mean()}
        )
    save_table(pd.DataFrame(part_rows), tables_dir / "T01b_validation_parts.csv")

    train_start, train_end = _range(data[train_mask])
    summary = {
        "raw_file": cfg["paths"]["raw_file"],
        "label_definition": {
            "positive": cfg["label"]["positive_statuses"],
            "negative": cfg["label"]["negative_statuses"],
            "excluded": cfg["label"]["excluded_statuses"],
            "maturity_rule": "issue_d + term + 3 个月缓冲 <= 2018-12-31，且状态已结清",
        },
        "n_total": int(len(data)),
        "default_rate": float(data["default"].mean()),
        "n_default": int(data["default"].sum()),
        "train": {"n": int((data["split"] == "train").sum()), "issue_start": train_start, "issue_end": train_end},
        "validation": int((data["split"] == "validation").sum()),
        "test": int((data["split"] == "test").sum()),
        "annual_inc_cap_train_p999": income_cap,
        "seed": int(cfg["split"]["seed"]),
        "split_rule": "按放款日期（issue_date, id）升序排序后按 70%/20%/10% 顺序切分，验证集内部再随机分为 select/calibrate/evaluate",
        "limitations": [
            "仅保留已观察到最终状态的贷款，排除了仍在还款或状态未确定的样本；Fully Paid 可能包括提前还款，存在选择偏差",
            "按放款时间排序不能保证训练标签在验证或测试放款时已可观测；这是回顾性时间切分，不是严格历史时点回测",
            "时间外推假设特征-违约关系在验证/测试期保持稳定，若宏观环境变化则可能失效",
            "标签为贷款全生命周期违约，36/60 期时间口径不同，已在风险定价阶段按期限折算月度风险率",
        ],
    }
    save_json(summary, metrics_dir / "dataset_summary.json")
    print(json.dumps({k: summary[k] for k in ["n_total", "default_rate", "train", "validation", "test"]}, indent=2))
    return summary


if __name__ == "__main__":
    print(banner("Phase 1 数据集构建"))
    build_dataset()

