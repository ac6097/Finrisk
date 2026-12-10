"""E04 - financial feature-group ablation experiment.

The production model family and hyper-parameters are reused unchanged so that the only difference
between runs is the information set. Groups:
A borrower profile, B income & debt capacity, C credit history, D loan request, E platform rating.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.features.dataset import features_for_groups, load_loans, make_splits
from src.features.spec import FEATURE_GROUPS, GROUP_LABELS
from src.machine_learning.metrics import compute_metrics
from src.machine_learning.models import pipeline_from_metadata
from src.utils.io import banner, load_json, save_json, save_table

CONFIGS: list[tuple[str, str, list[str]]] = [
    ("base", "A+B+C+D 完整基础特征", ["A", "B", "C", "D"]),
    ("without_A", "移除 A 组（借款人基本信息）", ["B", "C", "D"]),
    ("without_B", "移除 B 组（收入与偿债能力）", ["A", "C", "D"]),
    ("without_C", "移除 C 组（历史信用信息）", ["A", "B", "D"]),
    ("without_D", "移除 D 组（贷款申请信息）", ["A", "B", "C"]),
    ("with_E", "A+B+C+D+E（扩展：加入平台评级）", ["A", "B", "C", "D", "E"]),
]


def run_experiment() -> dict:
    metadata = load_json("models/production/metadata.json")
    frame = load_loans()
    bundle = make_splits(frame)
    y_eval = bundle.evaluate["default"].to_numpy(dtype=int)
    y_test = bundle.test["default"].to_numpy(dtype=int)
    print(banner("E04 金融特征分组消融实验"))
    print(f"使用模型：{metadata['model_label']}，参数固定为 E03 验证集最优参数")

    rows, results = [], {}
    for key, label, groups in CONFIGS:
        features = features_for_groups(groups)
        pipeline = pipeline_from_metadata(metadata, features)
        started = time.perf_counter()
        pipeline.fit(*bundle.xy("train", features))
        train_seconds = time.perf_counter() - started
        eval_prob = pipeline.predict_proba(bundle.xy("evaluate", features)[0])[:, 1]
        test_prob = pipeline.predict_proba(bundle.xy("test", features)[0])[:, 1]
        eval_metrics = compute_metrics(y_eval, eval_prob)
        test_metrics = compute_metrics(y_test, test_prob)
        rows.append(
            {
                "config": key,
                "label": label,
                "groups": "+".join(groups),
                "n_features": len(features),
                "val_roc_auc": eval_metrics["roc_auc"],
                "val_ks": eval_metrics["ks"],
                "val_pr_auc": eval_metrics["pr_auc"],
                "val_brier": eval_metrics["brier"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_ks": test_metrics["ks"],
                "test_pr_auc": test_metrics["pr_auc"],
                "train_seconds": train_seconds,
            }
        )
        results[key] = {"features": features, "eval": eval_metrics, "test": test_metrics}
        print(
            f"{label}: AUC={eval_metrics['roc_auc']:.4f} KS={eval_metrics['ks']:.4f} "
            f"Brier={eval_metrics['brier']:.4f} ({train_seconds:.1f}s)"
        )

    table = pd.DataFrame(rows)
    baseline = table.loc[table["config"] == "base"].iloc[0]
    table["delta_auc"] = table["val_roc_auc"] - baseline["val_roc_auc"]
    table["delta_ks"] = table["val_ks"] - baseline["val_ks"]
    table["delta_auc_pct"] = table["delta_auc"] / baseline["val_roc_auc"]
    save_table(table.round(6), "results/tables/T06_feature_ablation.csv")

    summary = {
        "experiment": "E04_ablation",
        "model": metadata["model_name"],
        "feature_groups": {f"{k}-{GROUP_LABELS[k]}": v for k, v in FEATURE_GROUPS.items()},
        "results": table.to_dict(orient="records"),
        "baseline": {
            "val_roc_auc": float(baseline["val_roc_auc"]),
            "val_ks": float(baseline["val_ks"]),
            "test_roc_auc": float(baseline["test_roc_auc"]),
        },
        "largest_drop_group": str(table.loc[table["config"].str.startswith("without"), "delta_auc"].idxmin()),
        "interpretation": [],
    }
    drops = table[table["config"].str.startswith("without")].sort_values("delta_auc")
    for _, row in drops.iterrows():
        summary["interpretation"].append(
            {
                "removed": row["label"],
                "delta_auc": float(row["delta_auc"]),
                "delta_ks": float(row["delta_ks"]),
            }
        )
    extension = table.loc[table["config"] == "with_E"].iloc[0]
    summary["platform_rating_extension"] = {
        "delta_auc": float(extension["delta_auc"]),
        "delta_ks": float(extension["delta_ks"]),
        "note": "平台评级是平台已有定价与评级的综合结果，加入后性能提升反映其信息含量，但不用于自主定价模型",
    }
    save_json(summary, "results/metrics/E04_ablation.json")

    from experiments.E04_ablation.figures import plot_ablation

    plot_ablation(table)
    print(table[["label", "n_features", "val_roc_auc", "delta_auc", "val_ks"]].to_string(index=False))
    return summary


if __name__ == "__main__":
    run_experiment()
