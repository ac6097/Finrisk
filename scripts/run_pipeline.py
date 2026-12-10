"""Unified, resumable experiment runner.

Examples
--------
python -m scripts.run_pipeline --stages audit dataset
python -m scripts.run_pipeline --from e01 --to e07
python -m scripts.run_pipeline --stages e03 --force

Every stage declares the files it produces; existing outputs are reused unless ``--force``
is given, so the pipeline can always resume from the last finished stage without retraining.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
import traceback
from pathlib import Path

# Windows 控制台默认 GBK，无法输出“−/≥”等符号；统一改为 UTF-8，避免实验因打印而中断
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # pragma: no cover - 仅影响日志可读性
        pass

from src.utils.io import banner, project_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STAGE_ORDER = ["audit", "dataset", "e01", "e02", "e03", "e04", "e05", "e06", "e07", "ppt"]

STAGES = {
    "audit": {
        "module": "src.data.audit",
        "function": "run_audit",
        "outputs": ["results/audit/audit_report.md"],
        "title": "Phase 1-A 原始数据审计",
    },
    "dataset": {
        "module": "src.data.build_dataset",
        "function": "build_dataset",
        "outputs": ["data/processed/loans.parquet", "data/processed/loan_outcomes.parquet"],
        "title": "Phase 1-B 数据集构建与 7:2:1 划分",
    },
    "e01": {
        "module": "experiments.E01_eda.run",
        "function": "run_experiment",
        "outputs": ["results/metrics/E01_eda.json"],
        "title": "E01 描述性统计与探索性分析",
    },
    "e02": {
        "module": "experiments.E02_econometrics.run",
        "function": "run_experiment",
        "outputs": ["results/metrics/E02_logit.json"],
        "title": "E02 Logit 回归金融计量分析",
    },
    "e03": {
        "module": "experiments.E03_model_comparison.run",
        "function": "run_experiment",
        "outputs": ["models/production/model.joblib", "results/metrics/E03_model_comparison.json"],
        "title": "E03 四模型对照实验与概率校准",
    },
    "e04": {
        "module": "experiments.E04_ablation.run",
        "function": "run_experiment",
        "outputs": ["results/metrics/E04_ablation.json"],
        "title": "E04 金融特征分组消融",
    },
    "e05": {
        "module": "experiments.E05_shap.run",
        "function": "run_experiment",
        "outputs": ["results/metrics/E05_shap.json"],
        "title": "E05 SHAP 可解释性分析",
    },
    "e06": {
        "module": "experiments.E06_risk_pricing.run",
        "function": "run_experiment",
        "outputs": ["results/metrics/E06_risk_pricing.json"],
        "title": "E06 概率校准、信用风险量化与贷款定价",
    },
    "e07": {
        "module": "experiments.E07_profit_simulation.run",
        "function": "run_experiment",
        "outputs": ["results/metrics/E07_profit_simulation.json"],
        "title": "E07 审批策略与金融收益模拟",
    },
    "ppt": {
        "module": "report.build_ppt",
        "function": "build_presentation",
        "outputs": ["report/FinRisk_课程汇报.pptx"],
        "title": "Phase 8 课程汇报 PPT 生成",
    },
}


def _outputs_ready(stage: str) -> bool:
    return all(project_path(path).exists() for path in STAGES[stage]["outputs"])


def run_stages(stages: list[str], force: bool = False, keep_going: bool = False) -> int:
    failures = 0
    for stage in stages:
        spec = STAGES[stage]
        if not force and _outputs_ready(stage):
            print(banner(f"跳过 {spec['title']}（输出已存在，使用 --force 可重跑）"))
            continue
        print(banner(f"开始 {spec['title']}"))
        started = time.perf_counter()
        try:
            module = importlib.import_module(spec["module"])
            getattr(module, spec["function"])()
        except Exception:
            failures += 1
            traceback.print_exc()
            print(f"阶段 {stage} 失败")
            if not keep_going:
                return failures
            continue
        print(f"完成 {spec['title']}（{time.perf_counter() - started:.1f} 秒）")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FinRisk experiment pipeline")
    parser.add_argument("--stages", nargs="*", default=None, help="要运行的阶段（默认按顺序全部运行）")
    parser.add_argument("--from", dest="start", default=None, choices=STAGE_ORDER)
    parser.add_argument("--to", dest="end", default=None, choices=STAGE_ORDER)
    parser.add_argument("--force", action="store_true", help="忽略已有输出强制重跑")
    parser.add_argument("--keep-going", action="store_true", help="某阶段失败后继续执行后续阶段")
    parser.add_argument("--list", action="store_true", help="列出可用阶段")
    args = parser.parse_args(argv)

    if args.list:
        for stage in STAGE_ORDER:
            print(f"{stage:>8} | {'✓' if _outputs_ready(stage) else ' '} | {STAGES[stage]['title']}")
        return 0

    if args.stages:
        stages = args.stages
    else:
        start = STAGE_ORDER.index(args.start) if args.start else 0
        end = STAGE_ORDER.index(args.end) + 1 if args.end else len(STAGE_ORDER)
        stages = STAGE_ORDER[start:end]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        parser.error(f"未知阶段：{', '.join(unknown)}")
    return run_stages(stages, force=args.force, keep_going=args.keep_going)


if __name__ == "__main__":
    raise SystemExit(main())
