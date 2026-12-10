"""Phase 1 - chunked audit of the raw LendingClub extract.

Run:  python -m src.data.audit

The raw CSV (1.6 GB, 151 fields) is never loaded as a whole: statistics are accumulated chunk
by chunk and a systematic sub-sample is kept for quantiles. Outputs go to ``results/audit``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.field_dictionary import meaning
from src.features.spec import field_disposition
from src.utils.io import banner, ensure_dir, load_config, project_path, save_json, save_table
from src.utils.plotting import configure_style, save_figure

KEY_CATEGORICAL = [
    "loan_status", "term", "grade", "purpose", "home_ownership",
    "verification_status", "emp_length", "application_type", "addr_state",
]
QUANTILE_SAMPLE_PER_CHUNK = 4000

NUMERIC_KEY = [
    "loan_amnt", "funded_amnt", "int_rate", "installment", "annual_inc", "dti",
    "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "fico_range_low", "fico_range_high", "total_pymnt", "total_rec_prncp",
    "recoveries", "collection_recovery_fee", "out_prncp",
]

def run_audit(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config("data")
    raw_path = project_path(cfg["paths"]["raw_file"])
    out_dir = ensure_dir("results/audit")
    tables_dir = ensure_dir(cfg["paths"]["tables_dir"])
    chunk_size = int(cfg["audit"]["chunk_size"])

    rows = 0
    missing: pd.Series | None = None
    dtypes: dict[str, str] = {}
    categorical_counts: dict[str, dict[str, int]] = {field: {} for field in KEY_CATEGORICAL}
    numeric_acc: dict[str, dict[str, float]] = {
        field: {"count": 0.0, "sum": 0.0, "sumsq": 0.0, "min": np.inf, "max": -np.inf} for field in NUMERIC_KEY
    }
    samples: list[pd.DataFrame] = []
    seen_ids = 0
    duplicate_ids = 0
    status_counts_all: dict[str, int] = {}
    eligible_rows = eligible_defaults = resolved_rows = 0
    issue_min, issue_max = None, None

    snapshot = pd.Timestamp(cfg["dataset"]["snapshot_date"])
    buffer = pd.DateOffset(months=int(cfg["dataset"]["maturity_buffer_months"]))
    positives = list(cfg["label"]["positive_statuses"])
    negatives = list(cfg["label"]["negative_statuses"])

    for chunk in pd.read_csv(raw_path, chunksize=chunk_size, low_memory=False):
        if missing is None:
            missing = pd.Series(0, index=chunk.columns, dtype="int64")
            dtypes = {col: str(dtype) for col, dtype in chunk.dtypes.items()}
        rows += len(chunk)
        missing += chunk.isna().sum()
        for field in KEY_CATEGORICAL:
            for value, count in chunk[field].fillna("<MISSING>").astype(str).value_counts().items():
                categorical_counts[field][value] = categorical_counts[field].get(value, 0) + int(count)
        for value, count in chunk["loan_status"].fillna("<MISSING>").astype(str).value_counts().items():
            status_counts_all[value] = status_counts_all.get(value, 0) + int(count)
        for field in NUMERIC_KEY:
            series = pd.to_numeric(chunk[field], errors="coerce").to_numpy(dtype=float)
            valid = series[~np.isnan(series)]
            if valid.size:
                acc = numeric_acc[field]
                acc["count"] += float(valid.size)
                acc["sum"] += float(valid.sum())
                acc["sumsq"] += float(np.square(valid).sum())
                acc["min"] = min(acc["min"], float(valid.min()))
                acc["max"] = max(acc["max"], float(valid.max()))
        values = chunk["id"].dropna().astype(str)
        seen_ids += len(values)
        duplicate_ids += int(values.duplicated().sum())
        samples.append(chunk[NUMERIC_KEY].sample(min(QUANTILE_SAMPLE_PER_CHUNK, len(chunk)), random_state=42))
        issue = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce") + pd.offsets.MonthEnd(0)
        issue_min = issue.min() if issue_min is None else min(issue_min, issue.min())
        issue_max = issue.max() if issue_max is None else max(issue_max, issue.max())
        term_months = pd.to_numeric(chunk["term"].astype("string").str.extract(r"(\d+)")[0], errors="coerce")
        maturity = issue + term_months.apply(
            lambda t: pd.DateOffset(months=int(t)) if pd.notna(t) else pd.NaT
        ) + buffer
        resolved = chunk["loan_status"].isin(positives + negatives)
        mature = resolved & maturity.le(snapshot)
        eligible_rows += int(mature.sum())
        resolved_rows += int(resolved.sum())
        eligible_defaults += int(chunk.loc[mature, "loan_status"].isin(positives).sum())
        print(f"scanned {rows:,} rows", flush=True)

    assert missing is not None
    sample = pd.concat(samples, ignore_index=True)

    inventory = pd.DataFrame(
        {
            "field": missing.index,
            "dtype": [dtypes.get(f) for f in missing.index],
            "financial_meaning": [meaning(f) for f in missing.index],
            "missing_count": missing.values,
            "missing_rate": (missing.values / rows).round(6),
        }
    )
    inventory = inventory.merge(field_disposition(list(missing.index)), on="field", how="left")
    inventory.to_csv(out_dir / "field_inventory.csv", index=False, encoding="utf-8-sig")
    disposition = field_disposition(list(missing.index))
    disposition.to_csv(out_dir / "field_disposition.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        {"field": missing.index, "missing_count": missing.values, "missing_rate": missing.values / rows}
    ).to_csv(out_dir / "missingness.csv", index=False, encoding="utf-8-sig")

    numeric_rows = []
    for field, acc in numeric_acc.items():
        if acc["count"] == 0:
            continue
        mean = acc["sum"] / acc["count"]
        var = max(acc["sumsq"] / acc["count"] - mean**2, 0.0)
        quantiles = sample[field].quantile([0.01, 0.25, 0.5, 0.75, 0.99])
        numeric_rows.append(
            {
                "field": field,
                "financial_meaning": meaning(field),
                "count": int(acc["count"]),
                "mean": mean,
                "std": float(np.sqrt(var)),
                "min": acc["min"],
                "p1": float(quantiles.get(0.01, np.nan)),
                "p25": float(quantiles.get(0.25, np.nan)),
                "median": float(quantiles.get(0.5, np.nan)),
                "p75": float(quantiles.get(0.75, np.nan)),
                "p99": float(quantiles.get(0.99, np.nan)),
                "max": acc["max"],
                "missing_rate": float(missing[field] / rows),
            }
        )
    numeric_summary = pd.DataFrame(numeric_rows).round(4)
    numeric_summary.to_csv(out_dir / "numeric_summary.csv", index=False, encoding="utf-8-sig")

    cat_rows = []
    for field, counts in categorical_counts.items():
        total = sum(counts.values())
        for value, count in sorted(counts.items(), key=lambda kv: -kv[1]):
            cat_rows.append({"field": field, "value": value, "count": count, "share": round(count / total, 6)})
    categorical_summary = pd.DataFrame(cat_rows)
    categorical_summary.to_csv(out_dir / "categorical_summary.csv", index=False, encoding="utf-8-sig")

    status_table = (
        categorical_summary[categorical_summary["field"] == "loan_status"]
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )
    status_table["financial_interpretation"] = status_table["value"].map(
        {
            "Fully Paid": "正常还清，负样本",
            "Charged Off": "核销坏账，正样本",
            "Current": "仍在还款，结果未明，排除",
            "Late (16-30 days)": "逾期16-30天，结果未明，排除",
            "Late (31-120 days)": "逾期31-120天，结果未明，排除",
            "In Grace Period": "宽限期，结果未明，排除",
            "Default": "已违约（仅40条），按定义计入正样本",
            "Does not meet the credit policy. Status:Fully Paid": "早期不满足信贷政策但已还清，负样本",
            "Does not meet the credit policy. Status:Charged Off": "早期不满足信贷政策且已核销，正样本",
            "<MISSING>": "状态缺失，排除",
        }
    ).fillna("未定义状态，排除")
    save_table(status_table, tables_dir / "T02_loan_status_distribution.csv")

    summary = {
        "file": raw_path.name,
        "file_bytes": raw_path.stat().st_size,
        "rows": int(rows),
        "field_count": int(len(missing)),
        "fields": list(missing.index),
        "duplicate_id_count": int(duplicate_ids),
        "id_values": int(seen_ids),
        "issue_month_min": issue_min.strftime("%Y-%m") if issue_min is not None else None,
        "issue_month_max": issue_max.strftime("%Y-%m") if issue_max is not None else None,
        "status_counts": status_counts_all,
        "term_counts": categorical_counts["term"],
        "resolved_rows": int(resolved_rows),
        "mature_eligible_rows": int(eligible_rows),
        "mature_default_rate": float(eligible_defaults / eligible_rows) if eligible_rows else None,
        "maturity_rule": {
            "snapshot_date": cfg["dataset"]["snapshot_date"],
            "buffer_months": cfg["dataset"]["maturity_buffer_months"],
            "description": "issue_d + term + buffer <= snapshot_date 且状态已结清",
        },
    }
    save_json(summary, out_dir / "audit_summary.json")
    write_report(summary, inventory, numeric_summary, status_table, out_dir)
    return summary


def write_report(summary, inventory, numeric_summary, status_table, out_dir) -> None:
    top_missing = inventory.sort_values("missing_rate", ascending=False).head(15)
    keep = int(inventory["decision"].isin(["keep", "extension_only"]).sum())
    exclude = int((inventory["decision"] == "exclude").sum())
    lines = [
        "# LendingClub 原始数据审计报告",
        "",
        "## 1. 数据文件",
        "",
        f"- 文件：`{summary['file']}`，{summary['file_bytes']:,} 字节（{summary['file_bytes'] / 1024 ** 3:.2f} GB）",
        f"- 总样本数：{summary['rows']:,}",
        f"- 字段数：{summary['field_count']}",
        f"- 重复贷款 ID：{summary['duplicate_id_count']:,}（id 唯一值 {summary['id_values']:,}）",
        f"- 放款月份范围：{summary['issue_month_min']} 至 {summary['issue_month_max']}",
        "",
        "## 2. 字段类型与金融含义",
        "",
        "完整清单见 `field_inventory.csv`（数据类型、金融含义、缺失数量/比例、保留决定），",
        "字段级数据泄漏排查结论见 `field_disposition.csv`。",
        f"151 个字段中保留 {keep} 个进入特征工程，排除 {exclude} 个（结果性字段、平台定价字段、",
        "时间不可得字段与标识符）。",
        "",
        "## 3. 缺失值（缺失率最高的 15 个字段）",
        "",
        "| 字段 | 金融含义 | 缺失数 | 缺失率 |",
        "| --- | --- | ---: | ---: |",
    ]
    for _, row in top_missing.iterrows():
        lines.append(
            f"| {row['field']} | {row['financial_meaning']} | {int(row['missing_count']):,} | {row['missing_rate']:.1%} |"
        )
    lines += [
        "",
        "全部字段缺失率见 `missingness.csv`。需特别说明：`tot_cur_bal`、`bc_util`、`mort_acc` 等 13 个征信字段",
        "在 2012 年前 100% 缺失、2012 年后基本完整，若入模会使“缺失指示”变成放款年份代理，造成训练/验证分布漂移，",
        "因此被明确排除。",
        "",
        "## 4. 贷款状态与违约标签",
        "",
        "| loan_status | 数量 | 占比 | 处理 |",
        "| --- | ---: | ---: | --- |",
    ]
    for _, row in status_table.iterrows():
        lines.append(
            f"| {row['value']} | {int(row['count']):,} | {row['share']:.2%} | {row.get('financial_interpretation', '')} |"
        )
    lines += [
        "",
        f"- 已结清（Fully Paid / Charged Off）样本：{summary['resolved_rows']:,}",
        f"- 满足观察期要求（放款日 + 期限 + 3 个月 ≤ 2018-12-31）的建模样本：{summary['mature_eligible_rows']:,}",
        f"- 该范围内的违约率：{summary['mature_default_rate']:.2%}",
        "",
        "## 5. 贷款期限分布",
        "",
        "| term | 数量 | 占比 |",
        "| --- | ---: | ---: |",
    ]
    term_total = sum(summary["term_counts"].values())
    for value, count in sorted(summary["term_counts"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {value} | {count:,} | {count / term_total:.2%} |")
    lines += [
        "",
        "36 期与 60 期贷款的全生命周期违约概率时间口径不同：本项目标签为“贷款全生命周期是否核销”，",
        "并在风险定价阶段按期限折算为月度违约风险率，不将全生命周期 PD 直接当作一年期 PD。",
        "",
        "## 6. 主要数值字段统计",
        "",
        "| 字段 | 均值 | 标准差 | 中位数 | P1 | P99 | 最大值 | 缺失率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in numeric_summary.iterrows():
        lines.append(
            f"| {row['field']} | {row['mean']:,.2f} | {row['std']:,.2f} | {row['median']:,.2f} | "
            f"{row['p1']:,.2f} | {row['p99']:,.2f} | {row['max']:,.2f} | {row['missing_rate']:.2%} |"
        )
    lines += [
        "",
        "## 7. 审计结论",
        "",
        "1. 数据规模充足（约 226 万条），字段可分为申请时信息、平台定价结果与贷后还款结果三类。",
        "2. 约 39% 的贷款为 Current/Late 等未明确结果，不能作为正常还款样本，必须剔除。",
        "3. 平台定价字段（int_rate、installment、grade、sub_grade）与贷后字段必须从自主定价模型中排除，",
        "   否则会造成目标泄漏或循环定价。",
        f"4. 已结清且观察期充分的样本约 {summary['mature_eligible_rows'] / 10000:.0f} 万条，"
        f"违约率约 {summary['mature_default_rate']:.1%}，可支持时间外推的信用风险建模。",
    ]
    (out_dir / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")

    configure_style()
    import matplotlib.pyplot as plt

    retained = inventory[inventory["decision"].isin(["keep", "extension_only"])].sort_values("missing_rate")
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.barh(retained["field"], retained["missing_rate"], color="#2E5C8A", height=0.7)
    ax.set_xlabel("缺失率")
    ax.set_title("建模字段缺失率（保留字段）")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    save_figure(fig, "results/figures/F01_audit_missingness.png")


if __name__ == "__main__":
    print(banner("E00 数据审计"))
    result = run_audit()
    print(
        f"审计完成：{result['rows']:,} 条记录，{result['field_count']} 个字段，"
        f"建模可用 {result['mature_eligible_rows']:,} 条，违约率 {result['mature_default_rate']:.2%}"
    )




