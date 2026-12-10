"""Consistency tests between the saved artefacts, the dataset split and the inference path."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.dataset import base_features, load_loans, make_splits
from src.features.inference import build_inference_frame
from src.utils.io import load_json, project_path

MODEL_PATH = project_path("models/production/model.joblib")
METADATA_PATH = project_path("models/production/metadata.json")

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="需要先运行 E03 训练模型")


def test_metadata_features_match_spec():
    metadata = load_json("models/production/metadata.json")
    assert metadata["features"] == base_features()
    assert "int_rate" not in metadata["features"]
    assert "grade" not in metadata["features"]


def test_split_is_disjoint_and_chronological():
    frame = load_loans()
    counts = frame["split"].value_counts()
    total = len(frame)
    assert counts["train"] / total == pytest.approx(0.70, abs=0.005)
    assert counts["validation"] / total == pytest.approx(0.20, abs=0.005)
    assert counts["test"] / total == pytest.approx(0.10, abs=0.005)
    assert set(frame["split"]) == {"train", "validation", "test"}

    ids = {name: set(frame.loc[frame["split"] == name, "id"]) for name in ["train", "validation", "test"]}
    assert ids["train"].isdisjoint(ids["validation"])
    assert ids["train"].isdisjoint(ids["test"])
    assert ids["validation"].isdisjoint(ids["test"])

    train_end = frame.loc[frame["split"] == "train", "issue_date"].max()
    test_start = frame.loc[frame["split"] == "test", "issue_date"].min()
    assert train_end <= test_start


def test_label_matches_status_definition():
    frame = load_loans()
    positive = {"Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"}
    expected = frame["loan_status"].isin(positive).astype(int)
    assert (frame["default"] == expected).all()


def test_saved_pipeline_reproduces_inference_pd():
    pipeline = joblib.load(MODEL_PATH)
    calibrator = joblib.load(project_path("models/production/calibrator.joblib"))
    metadata = load_json("models/production/metadata.json")
    payload = {
        "annual_inc": 60000, "loan_amnt": 15000, "term_months": 36, "purpose": "debt_consolidation",
        "emp_length": 5, "home_ownership": "MORTGAGE", "verification_status": "Verified",
        "application_type": "Individual", "addr_state": "CA", "dti": 18.0, "fico_score": 700,
        "revol_util": 45, "revol_bal": 12000, "delinq_2yrs": 0, "inq_last_6mths": 1, "open_acc": 10,
        "total_acc": 22, "pub_rec": 0, "pub_rec_bankruptcies": 0, "tax_liens": 0,
        "acc_now_delinq": 0, "delinq_amnt": 0, "chargeoff_within_12_mths": 0,
        "mths_since_last_delinq": None, "mths_since_last_record": None, "credit_history_years": 12,
    }
    frame = build_inference_frame(payload, metadata["features"])
    raw = pipeline.predict_proba(frame)[:, 1]
    calibrated = calibrator.transform(raw)
    assert 0 < raw[0] < 1
    assert 0 < calibrated[0] < 1


def test_calibrator_is_monotonic():
    calibrator = joblib.load(project_path("models/production/calibrator.joblib"))
    grid = np.linspace(0.01, 0.99, 200)
    calibrated = calibrator.transform(grid)
    assert np.all(np.diff(calibrated) >= -1e-9)


def test_metrics_are_finite_and_reasonable():
    metrics = load_json("results/metrics/E03_model_comparison.json")
    test_metrics = metrics["test"]["calibrated"]
    assert 0.5 < test_metrics["roc_auc"] < 1.0
    assert 0 < test_metrics["ks"] < 1.0
    assert 0 < test_metrics["brier"] < 0.25
    assert test_metrics["n"] > 10000


def test_validation_predictions_align_with_dataset():
    predictions = pd.read_parquet(project_path("results/metrics/predictions_validation.parquet"))
    frame = load_loans()
    validation_ids = set(frame.loc[frame["split"] == "validation", "id"])
    assert set(predictions["id"]).issubset(validation_ids)
    assert predictions["pd_calibrated"].between(0, 1).all()


def test_splits_bundle_parts_are_disjoint():
    bundle = make_splits(load_loans())
    assert len(bundle.select) + len(bundle.calibrate) + len(bundle.evaluate) == len(bundle.validation)
    assert set(bundle.select["id"]).isdisjoint(set(bundle.calibrate["id"]))
    assert set(bundle.select["id"]).isdisjoint(set(bundle.evaluate["id"]))
