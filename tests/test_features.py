"""Tests for feature engineering, leakage rules and the inference feature builder."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.inference import build_inference_frame
from src.features.spec import (
    BASE_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_GROUPS,
    clean_emp_length,
    engineer_features,
    feature_matrix,
    field_disposition,
)


def test_feature_groups_are_disjoint_and_complete():
    seen: list[str] = []
    for features in FEATURE_GROUPS.values():
        seen.extend(features)
    assert len(seen) == len(set(seen)), "特征分组存在重复字段"
    assert set(BASE_FEATURES) == set(seen) - set(FEATURE_GROUPS["E"])


def test_platform_pricing_fields_are_not_in_base_model():
    forbidden = {"int_rate", "installment", "grade", "sub_grade", "funded_amnt", "total_pymnt", "recoveries"}
    assert forbidden.isdisjoint(set(BASE_FEATURES))


def test_field_disposition_covers_every_raw_field():
    raw = ["id", "loan_amnt", "int_rate", "grade", "total_pymnt", "issue_d", "fico_range_low", "emp_length"]
    table = field_disposition(raw)
    assert set(table["field"]) == set(raw)
    decisions = dict(zip(table["field"], table["decision"]))
    assert decisions["int_rate"] == "exclude"
    assert decisions["total_pymnt"] == "exclude"
    assert decisions["grade"] == "extension_only"
    assert decisions["loan_amnt"] == "keep"


def test_clean_emp_length_mapping():
    values = pd.Series(["< 1 year", "3 years", "10+ years", np.nan])
    cleaned = clean_emp_length(values)
    assert cleaned.iloc[0] == 0
    assert cleaned.iloc[1] == 3
    assert cleaned.iloc[2] == 10
    assert np.isnan(cleaned.iloc[3])


def test_engineer_features_formulas():
    frame = pd.DataFrame(
        {
            "issue_d": ["Jan-2015"],
            "earliest_cr_line": ["Jan-2005"],
            "annual_inc": [60000.0],
            "loan_amnt": [15000.0],
            "dti": [20.0],
            "fico_range_low": [690.0],
            "fico_range_high": [694.0],
            "term": [" 36 months"],
            "purpose": ["debt_consolidation"],
            "home_ownership": ["RENT"],
            "verification_status": ["Verified"],
            "application_type": ["Individual"],
            "addr_state": ["CA"],
            "emp_length": [5.0],
            "grade": ["B"],
            "sub_grade": ["B2"],
        }
    )
    engineered = engineer_features(frame)
    assert engineered.loc[0, "loan_to_income"] == pytest.approx(0.25)
    assert engineered.loc[0, "fico_mid"] == pytest.approx(692.0)
    assert engineered.loc[0, "annual_inc_log"] == pytest.approx(np.log1p(60000))
    assert engineered.loc[0, "credit_history_years"] == pytest.approx(10, abs=0.1)
    assert engineered.loc[0, "disposable_income_log"] == pytest.approx(np.log1p(48000))


def test_feature_matrix_dtypes():
    frame = pd.DataFrame(
        {"loan_amnt": ["15000"], "term": ["36 months"], "purpose": ["car"], "emp_length": [3.0],
         "home_ownership": ["RENT"], "verification_status": ["Verified"], "application_type": ["Individual"],
         "addr_state": ["CA"], "annual_inc": [50000.0], "annual_inc_log": [10.8], "dti": [12.0],
         "loan_to_income": [0.3], "disposable_income_log": [10.0], "revol_bal": [1000.0], "revol_util": [20.0],
         "fico_mid": [700.0], "delinq_2yrs": [0.0], "acc_now_delinq": [0.0], "delinq_amnt": [0.0],
         "inq_last_6mths": [1.0], "open_acc": [5.0], "total_acc": [10.0], "pub_rec": [0.0],
         "pub_rec_bankruptcies": [0.0], "tax_liens": [0.0], "chargeoff_within_12_mths": [0.0],
         "mths_since_last_delinq": [np.nan], "mths_since_last_record": [np.nan],
         "credit_history_years": [8.0]}
    )
    features = [f for f in BASE_FEATURES if f in frame.columns]
    matrix = feature_matrix(frame, features)
    assert matrix["loan_amnt"].dtype == float
    assert matrix["term"].iloc[0] == "36 months"
    assert all(matrix[column].dtype == float for column in features if column not in CATEGORICAL_FEATURES)


def test_inference_frame_matches_feature_schema():
    payload = {
        "annual_inc": 72000, "loan_amnt": 18000, "term_months": 60, "purpose": "credit_card",
        "emp_length": 4, "home_ownership": "RENT", "verification_status": "Source Verified",
        "application_type": "Individual", "addr_state": "ny", "dti": 22.5, "fico_score": 688,
        "revol_util": 63, "revol_bal": 9000, "delinq_2yrs": 0, "inq_last_6mths": 2,
        "open_acc": 9, "total_acc": 17, "pub_rec": 0, "pub_rec_bankruptcies": 0, "tax_liens": 0,
        "acc_now_delinq": 0, "delinq_amnt": 0, "chargeoff_within_12_mths": 0,
        "mths_since_last_delinq": None, "mths_since_last_record": None, "credit_history_years": 9.5,
    }
    frame = build_inference_frame(payload, BASE_FEATURES)
    assert list(frame.columns) == BASE_FEATURES
    assert frame.shape == (1, len(BASE_FEATURES))
    assert frame.loc[0, "term"] == "60 months"
    assert frame.loc[0, "addr_state"] == "NY"
    assert frame.loc[0, "loan_to_income"] == pytest.approx(18000 / 72000)
    assert np.isnan(frame.loc[0, "mths_since_last_delinq"])
    assert frame.notna().sum().sum() >= len(BASE_FEATURES) - 3
