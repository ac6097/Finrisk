"""E03 - four-model comparison, probability calibration and production artefact export."""
from __future__ import annotations

import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from src.features.dataset import base_features, load_loans, make_splits
from src.features.spec import CATEGORICAL_FEATURES, FEATURE_GROUPS, GROUP_LABELS
from src.machine_learning.calibration import CALIBRATION_LABELS, ProbabilityCalibrator, evaluate_calibration
from src.machine_learning.metrics import compute_metrics, confusion_frame, ks_curve
from src.machine_learning.models import MODEL_LABELS, search_model
from src.utils.io import (
    banner,
    ensure_dir,
    get_logger,
    load_config,
    load_json,
    project_path,
    save_json,
    save_table,
)


def _prepare(force: bool) -> tuple[pd.DataFrame, object, list[str]]:
    frame = load_loans()
    bundle = make_splits(frame)
    features = base_features()
    return frame, bundle, features


def run_experiment(force: bool = False) -> dict:
    cfg_data = load_config("data")
    cfg = load_config("training")
    pricing_cfg = load_config("pricing")
    seed = int(cfg["project"]["seed"])
    n_jobs = int(cfg["resources"]["n_jobs_trees"])
    logger = get_logger("E03", "results/logs/E03_training.log")
    ensure_dir("models/candidates")
    ensure_dir("models/production")

    print(banner("E03 机器学习模型对照实验"))
    frame = load_loans()
    bundle = make_splits(frame)
    features = base_features()
    feature_cfg = cfg["features"]

    X_train, y_train = bundle.xy("train", features)
    X_select, y_select = bundle.xy("select", features)
    X_eval, y_eval = bundle.xy("evaluate", features)
    logger.info(
        "train=%d (%.2f%% default) select=%d eval=%d test=%d features=%d",
        len(y_train), 100 * y_train.mean(), len(y_select), len(y_eval), len(bundle.test), len(features),
    )

    comparison_rows: list[dict] = []
    search_logs: list[pd.DataFrame] = []
    fitted: dict[str, object] = {}
    selection: dict[str, dict] = {}

    for name, spec in cfg["models"].items():
        if not spec.get("enabled", True):
            continue
        pipeline, best, log = search_model(
            name=name,
            grid=spec["grid"],
            features=features,
            feature_cfg=feature_cfg,
            train=(X_train, y_train),
            select=(X_select, y_select),
            n_iter=int(cfg["search"]["n_iter"]),
            seed=seed,
            n_jobs=n_jobs,
            log_prefix="  ",
        )
        log.to_csv(project_path(f"results/tables/T04_search_{name}.csv"), index=False, encoding="utf-8-sig")
        joblib.dump(pipeline, project_path(f"models/candidates/{name}.joblib"))
        fitted[name] = pipeline

        # inference speed measured on a fixed 20k-row validation sample
        sample = X_eval.head(20000)
        started = time.perf_counter()
        probabilities = pipeline.predict_proba(sample)[:, 1]
        inference_ms = (time.perf_counter() - started) * 1000
        eval_prob = pipeline.predict_proba(X_eval)[:, 1]
        eval_metrics = compute_metrics(y_eval, eval_prob)
        select_metrics = compute_metrics(y_select, pipeline.predict_proba(X_select)[:, 1])
        comparison_rows.append(
            {
                "model": name,
                "model_label": MODEL_LABELS[name],
                "best_params": str({k.replace("clf__", ""): v for k, v in best["params"].items()}),
                "val_select_roc_auc": select_metrics["roc_auc"],
                "val_select_ks": select_metrics["ks"],
                "val_roc_auc": eval_metrics["roc_auc"],
                "val_pr_auc": eval_metrics["pr_auc"],
                "val_ks": eval_metrics["ks"],
                "val_accuracy": eval_metrics["accuracy"],
                "val_precision": eval_metrics["precision"],
                "val_recall": eval_metrics["recall"],
                "val_f1": eval_metrics["f1"],
                "val_brier": eval_metrics["brier"],
                "val_log_loss": eval_metrics["log_loss"],
                "val_ece": eval_metrics["ece"],
                "train_seconds": float(log["train_seconds"].iloc[-1]),
                "search_total_seconds": float(log["train_seconds"].sum()),
                "inference_ms_per_20k": inference_ms,
                "inference_us_per_row": inference_ms * 1000 / len(sample),
                "n_features_raw": len(features),
            }
        )
        selection[name] = {
            "params": {k.replace("clf__", ""): v for k, v in best["params"].items()},
            "select_roc_auc": select_metrics["roc_auc"],
            "select_ks": select_metrics["ks"],
            "eval_roc_auc": eval_metrics["roc_auc"],
            "eval_brier": eval_metrics["brier"],
        }
        logger.info("trained %s | AUC=%.4f KS=%.4f Brier=%.4f", name, eval_metrics["roc_auc"], eval_metrics["ks"], eval_metrics["brier"])
        search_logs.append(log)

    comparison = pd.DataFrame(comparison_rows).sort_values("val_select_roc_auc", ascending=False)
    save_table(comparison, "results/tables/T04_model_comparison.csv")
    pd.concat(search_logs, ignore_index=True).to_csv(
        project_path("results/metrics/E03_search_log.csv"), index=False, encoding="utf-8-sig"
    )

    # ---- model selection uses validation only (AUC primary, KS secondary) ----
    ranking = comparison.sort_values(
        ["val_select_roc_auc", "val_select_ks"], ascending=False
    ).reset_index(drop=True)
    selected_name = str(ranking.loc[0, "model"])
    logger.info("selected model: %s", selected_name)
    selected_pipeline = fitted[selected_name]
    X_cal, y_cal = bundle.xy("calibrate", features)
    X_val, y_val = bundle.xy("validation", features)
    X_test, y_test = bundle.xy("test", features)
    raw_cal = selected_pipeline.predict_proba(X_cal)[:, 1]
    raw_eval = selected_pipeline.predict_proba(X_eval)[:, 1]
    raw_test = selected_pipeline.predict_proba(X_test)[:, 1]

    calibration_rows, calibration_tables = [], []
    for method in cfg["calibration"]["methods"]:
        calibrator = ProbabilityCalibrator(method).fit(raw_cal, y_cal)
        metrics, table = evaluate_calibration(
            y_eval, raw_eval, calibrator, bins=int(cfg["evaluation"]["calibration_bins"])
        )
        calibration_rows.append(
            {
                "calibration_method": method,
                "calibration_label": CALIBRATION_LABELS[method],
                **{k: metrics[k] for k in ["brier", "log_loss", "ece", "roc_auc", "ks", "mean_predicted_pd", "default_rate"]},
            }
        )
        calibration_tables.append(table)
    calibration_comparison = pd.DataFrame(calibration_rows)
    save_table(calibration_comparison, "results/tables/T04b_calibration_comparison.csv")

    best_calibration = calibration_comparison.sort_values("brier").iloc[0]["calibration_method"]
    logger.info("selected calibration: %s", best_calibration)
    deployed_calibrator = ProbabilityCalibrator(best_calibration).fit(
        selected_pipeline.predict_proba(X_val)[:, 1], y_val
    )
    joblib.dump(deployed_calibrator, project_path("models/production/calibrator.joblib"))
    joblib.dump(selected_pipeline, project_path("models/production/model.joblib"))

    test_metrics_raw = compute_metrics(y_test, raw_test)
    test_metrics_cal = compute_metrics(y_test, deployed_calibrator.transform(raw_test))
    eval_metrics_raw = compute_metrics(y_eval, raw_eval)
    eval_metrics_cal = compute_metrics(y_eval, deployed_calibrator.transform(raw_eval))

    test_rows = []
    for model_name, pipeline in fitted.items():
        metrics = compute_metrics(y_test, pipeline.predict_proba(X_test)[:, 1])
        test_rows.append(
            {
                "model": model_name,
                "model_label": MODEL_LABELS[model_name],
                **{k: metrics[k] for k in ["roc_auc", "pr_auc", "ks", "brier", "log_loss", "accuracy", "precision", "recall", "f1"]},
            }
        )
    test_comparison = pd.DataFrame(test_rows).sort_values("roc_auc", ascending=False)
    save_table(test_comparison, "results/tables/T04c_test_metrics.csv")

    prediction_frame = bundle.validation[
        ["id", "issue_date", "split", "validation_part", "default", "term_months", "int_rate", "grade", "loan_amnt"]
    ].copy()
    prediction_frame["pd_raw"] = selected_pipeline.predict_proba(X_val)[:, 1]
    prediction_frame["pd_calibrated"] = deployed_calibrator.transform(prediction_frame["pd_raw"].to_numpy())
    prediction_frame.to_parquet(project_path("results/metrics/predictions_validation.parquet"), index=False)

    test_prediction = bundle.test[
        ["id", "issue_date", "split", "default", "term_months", "int_rate", "grade", "loan_amnt", "funded_amnt"]
    ].copy()
    test_prediction["pd_raw"] = raw_test
    test_prediction["pd_calibrated"] = deployed_calibrator.transform(raw_test)
    test_prediction.to_parquet(project_path("results/metrics/predictions_test.parquet"), index=False)

    eval_curve_data = {name: pipeline.predict_proba(X_eval)[:, 1] for name, pipeline in fitted.items()}

    summary = {
        "experiment": "E03_model_comparison",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data": {
            "n_train": int(len(y_train)),
            "n_validation_select": int(len(y_select)),
            "n_validation_calibrate": int(len(y_cal)),
            "n_validation_evaluate": int(len(y_eval)),
            "n_test": int(len(y_test)),
            "default_rate_train": float(y_train.mean()),
            "default_rate_test": float(y_test.mean()),
            "features": features,
            "feature_groups": {k: v for k, v in FEATURE_GROUPS.items() if k != "E"},
        },
        "search": {"n_iter": int(cfg["search"]["n_iter"]), "seed": seed, "n_jobs": n_jobs},
        "models": selection,
        "comparison": comparison.to_dict(orient="records"),
        "test_comparison": test_comparison.to_dict(orient="records"),
        "selected_model": selected_name,
        "selection_rule": "验证集模型选择子集 ROC-AUC 优先、KS 次之；测试集不参与模型选择与校准方式选择",
        "calibration": {
            "comparison": calibration_comparison.to_dict(orient="records"),
            "selected": best_calibration,
            "deployed": deployed_calibrator.describe(),
            "validation_evaluate_raw": eval_metrics_raw,
            "validation_evaluate_calibrated": eval_metrics_cal,
        },
        "test": {"uncalibrated": test_metrics_raw, "calibrated": test_metrics_cal},
        "confusion_matrix_test": confusion_frame(test_metrics_cal).to_dict(),
        "ks_curve_test": ks_curve(
            y_test, deployed_calibrator.transform(raw_test), bins=int(cfg["evaluation"]["ks_bins"])
        ).to_dict(orient="records"),
    }

    lgd = load_json("data/processed/lgd_reference.json")
    metadata = {
        "model_name": selected_name,
        "model_label": MODEL_LABELS[selected_name],
        "created_at": summary["created_at"],
        "features": features,
        "categorical_features": [f for f in features if f in CATEGORICAL_FEATURES],
        "feature_groups": {f"{k}-{GROUP_LABELS[k]}": v for k, v in FEATURE_GROUPS.items() if k != "E"},
        "params": selection[selected_name]["params"],
        "calibration": deployed_calibrator.describe(),
        "metrics": {
            "validation_evaluate_uncalibrated": eval_metrics_raw,
            "validation_evaluate_calibrated": eval_metrics_cal,
            "test_uncalibrated": test_metrics_raw,
            "test_calibrated": test_metrics_cal,
        },
        "training": {
            "n_train": int(len(y_train)),
            "n_validation": int(len(y_val)),
            "n_test": int(len(y_test)),
            "default_rate_train": float(y_train.mean()),
            "seed": seed,
            "search_n_iter": int(cfg["search"]["n_iter"]),
            "train_seconds": float(comparison.loc[comparison["model"] == selected_name, "train_seconds"].iloc[0]),
            "onehot_min_frequency": float(feature_cfg["onehot_min_frequency"]),
            "winsorize_quantiles": list(feature_cfg["winsorize_quantiles"]),
        },
        "pricing": pricing_cfg,
        "lgd": lgd,
        "dataset_summary": load_json("results/metrics/dataset_summary.json"),
        "limitations": [
            "模型仅使用申请/审批时可得信息，int_rate、installment、grade 未进入基础模型",
            "标签为全生命周期违约，36/60 期时间口径在定价阶段按期限折算",
            "概率校准在验证集上拟合，测试集仅用于最终评价",
        ],
    }
    save_json(metadata, "models/production/metadata.json")
    save_json(summary, "results/metrics/E03_model_comparison.json")
    from experiments.E03_model_comparison.figures import plot_model_comparison

    plot_model_comparison(
        comparison=comparison,
        test_comparison=test_comparison,
        eval_predictions=eval_curve_data,
        y_eval=y_eval,
        y_test=y_test,
        test_predictions=deployed_calibrator.transform(raw_test),
        calibration_comparison=calibration_comparison,
        calibration_tables=calibration_tables,
        metrics_test=test_metrics_cal,
    )
    print(
        comparison[["model_label", "val_select_roc_auc", "val_roc_auc", "val_ks", "val_brier", "train_seconds"]]
        .to_string(index=False)
    )
    print(f"选定模型：{MODEL_LABELS[selected_name]}，校准方式：{best_calibration}")
    print(
        f"测试集（校准后）：AUC={test_metrics_cal['roc_auc']:.4f} KS={test_metrics_cal['ks']:.4f} "
        f"Brier={test_metrics_cal['brier']:.4f}"
    )
    return summary


if __name__ == "__main__":
    run_experiment()



