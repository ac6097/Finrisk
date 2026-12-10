"""Final acceptance checks for the FinRisk project (run: python -m scripts.verify_project)."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.features.dataset import base_features, load_loans, make_splits
from src.features.inference import build_inference_frame
from src.utils.io import load_config, load_json, project_path, save_json

FORBIDDEN = {
    "int_rate", "installment", "grade", "sub_grade", "total_pymnt", "total_rec_prncp",
    "total_rec_int", "recoveries", "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt",
    "next_pymnt_d", "out_prncp", "last_fico_range_high", "last_fico_range_low", "funded_amnt",
}
REQUIRED_OUTPUTS = [
    "results/audit/audit_report.md",
    "results/audit/field_disposition.csv",
    "data/processed/loans.parquet",
    "results/metrics/dataset_summary.json",
    "results/metrics/E01_eda.json",
    "results/metrics/E02_logit.json",
    "results/metrics/E03_model_comparison.json",
    "results/metrics/E04_ablation.json",
    "results/metrics/E05_shap.json",
    "results/metrics/E06_risk_pricing.json",
    "results/metrics/E07_profit_simulation.json",
    "models/production/model.joblib",
    "models/production/calibrator.joblib",
    "models/production/metadata.json",
    "report/研究结果汇总.md",
    "report/FinRisk_课程汇报.pptx",
    "frontend/dist/index.html",
]


def main() -> int:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    cfg = load_config("data")
    raw = project_path(cfg["paths"]["raw_file"])
    add(
        "原始数据存在且未被修改",
        raw.exists() and raw.stat().st_size == int(cfg["audit"]["raw_bytes"]),
        f"{raw.name} {raw.stat().st_size:,} bytes（期望 {int(cfg['audit']['raw_bytes']):,}）",
    )

    missing = [path for path in REQUIRED_OUTPUTS if not project_path(path).exists()]
    add("全部交付文件存在", not missing, f"缺失 {missing}" if missing else f"{len(REQUIRED_OUTPUTS)} 个文件均存在")

    frame = load_loans()
    bundle = make_splits(frame)
    total = len(frame)
    proportions = {name: len(getattr(bundle, name)) / total for name in ["train", "validation", "test"]}
    add(
        "7:2:1 时间划分",
        abs(proportions["train"] - 0.7) < 0.005 and abs(proportions["validation"] - 0.2) < 0.005
        and abs(proportions["test"] - 0.1) < 0.005,
        f"train={proportions['train']:.4f} val={proportions['validation']:.4f} test={proportions['test']:.4f}",
    )
    chronological = bundle.train["issue_date"].max() <= bundle.test["issue_date"].min()
    add("训练期早于测试期", chronological,
        f"train_end={bundle.train['issue_date'].max():%Y-%m} test_start={bundle.test['issue_date'].min():%Y-%m}")

    overlap = (
        set(bundle.train["id"]) & set(bundle.test["id"])
        or set(bundle.train["id"]) & set(bundle.validation["id"])
        or set(bundle.test["id"]) & set(bundle.validation["id"])
    )
    add("划分互不重叠", not overlap, "id 无交集" if not overlap else f"{len(overlap)} 个重复 id")

    metadata = load_json("models/production/metadata.json")
    leaked = FORBIDDEN & set(metadata["features"])
    add("无数据泄漏字段", not leaked, "未使用平台定价/贷后字段" if not leaked else f"泄漏字段 {leaked}")
    add("特征与规范一致", metadata["features"] == base_features(), f"{len(metadata['features'])} 个基础特征")

    model = joblib.load(project_path("models/production/model.joblib"))
    estimator_class = type(model.named_steps["clf"]).__name__
    expected_class = {
        "xgboost": "XGBClassifier",
        "lightgbm": "LGBMClassifier",
        "random_forest": "RandomForestClassifier",
        "logistic_regression": "LogisticRegression",
    }.get(metadata["model_name"])
    add("生产模型与元数据一致", estimator_class == expected_class,
        f"joblib={estimator_class} metadata={metadata['model_name']}")

    calibrator = joblib.load(project_path("models/production/calibrator.joblib"))
    grid = np.linspace(0.01, 0.99, 100)
    monotonic = bool(np.all(np.diff(calibrator.transform(grid)) >= -1e-9))
    add("概率校准器可加载且单调", monotonic, f"method={calibrator.method}")

    payload = json.loads(project_path("tests/fixtures/example_application.json").read_text(encoding="utf-8"))
    frame_infer = build_inference_frame(payload, metadata["features"])
    p1 = calibrator.transform(model.predict_proba(frame_infer)[:, 1])[0]
    payload_bad = dict(payload, fico_score=620, dti=42, revol_util=90, delinq_2yrs=3)
    p2 = calibrator.transform(model.predict_proba(build_inference_frame(payload_bad, metadata["features"]))[:, 1])[0]
    add("不同输入得到不同 PD", p2 > p1, f"good={p1:.4f} risky={p2:.4f}")

    metrics = load_json("results/metrics/E03_model_comparison.json")
    test_metrics = metrics["test"]["calibrated"]
    add("测试集指标合理", 0.5 < test_metrics["roc_auc"] < 1 and test_metrics["n"] == len(bundle.test),
        f"AUC={test_metrics['roc_auc']:.4f} n={test_metrics['n']:,}")

    predictions = pd.read_parquet(project_path("results/metrics/predictions_test.parquet"))
    add("测试集预测与数据集对齐", set(predictions["id"]) == set(bundle.test["id"]),
        f"{len(predictions):,} 条预测")

    pricing = load_json("results/metrics/E06_risk_pricing.json")
    term = {row["term_months"]: row for row in pricing["term_structure"]}
    unit_ok = term[60]["implied_annual_pd"] < term[60]["lifecycle_pd"]
    add("定价时间口径正确", unit_ok,
        f"60期 生命周期PD={term[60]['lifecycle_pd']:.2%} 折算1年={term[60]['implied_annual_pd']:.2%}")

    passed = sum(item["passed"] for item in checks)
    print("\n最终验收检查")
    print("-" * 96)
    for item in checks:
        print(f"[{'PASS' if item['passed'] else 'FAIL'}] {item['check']:<26} | {item['detail']}")
    print("-" * 96)
    print(f"{passed}/{len(checks)} 项通过")
    save_json({"checks": checks, "passed": passed, "total": len(checks)}, "results/metrics/final_verification.json")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
