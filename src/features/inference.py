"""Build the exact model input row from raw application fields (shared by the API and tests)."""
from __future__ import annotations

import math

import pandas as pd

from src.features.spec import CATEGORICAL_FEATURES, MISSING_CATEGORY

NUMERIC_DEFAULTS: dict[str, float] = {
    "emp_length": 5.0,
    "annual_inc": 60000.0,
    "dti": 15.0,
    "revol_bal": 12000.0,
    "revol_util": 45.0,
    "delinq_2yrs": 0.0,
    "acc_now_delinq": 0.0,
    "delinq_amnt": 0.0,
    "inq_last_6mths": 1.0,
    "open_acc": 10.0,
    "total_acc": 22.0,
    "pub_rec": 0.0,
    "pub_rec_bankruptcies": 0.0,
    "tax_liens": 0.0,
    "chargeoff_within_12_mths": 0.0,
    "loan_amnt": 15000.0,
    "fico_score": 700.0,
    "credit_history_years": 12.0,
}


def _number(payload: dict, key: str) -> float:
    value = payload.get(key)
    if value is None or value == "":
        return float("nan")
    return float(value)


def build_inference_frame(payload: dict, features: list[str]) -> pd.DataFrame:
    """Map the API payload onto the persisted feature schema, computing all derived features."""
    annual_inc = _number(payload, "annual_inc")
    loan_amnt = _number(payload, "loan_amnt")
    dti = _number(payload, "dti")
    fico = _number(payload, "fico_score")
    term_months = int(payload.get("term_months") or 36)

    values: dict[str, object] = {
        "emp_length": _number(payload, "emp_length"),
        "home_ownership": str(payload.get("home_ownership") or MISSING_CATEGORY),
        "verification_status": str(payload.get("verification_status") or MISSING_CATEGORY),
        "application_type": str(payload.get("application_type") or "Individual"),
        "addr_state": str(payload.get("addr_state") or MISSING_CATEGORY).upper(),
        "annual_inc": annual_inc,
        "dti": dti,
        "revol_bal": _number(payload, "revol_bal"),
        "revol_util": _number(payload, "revol_util"),
        "fico_mid": fico,
        "delinq_2yrs": _number(payload, "delinq_2yrs"),
        "acc_now_delinq": _number(payload, "acc_now_delinq"),
        "delinq_amnt": _number(payload, "delinq_amnt"),
        "inq_last_6mths": _number(payload, "inq_last_6mths"),
        "open_acc": _number(payload, "open_acc"),
        "total_acc": _number(payload, "total_acc"),
        "pub_rec": _number(payload, "pub_rec"),
        "pub_rec_bankruptcies": _number(payload, "pub_rec_bankruptcies"),
        "tax_liens": _number(payload, "tax_liens"),
        "chargeoff_within_12_mths": _number(payload, "chargeoff_within_12_mths"),
        "mths_since_last_delinq": _number(payload, "mths_since_last_delinq"),
        "mths_since_last_record": _number(payload, "mths_since_last_record"),
        "credit_history_years": _number(payload, "credit_history_years"),
        "loan_amnt": loan_amnt,
        "term": f"{term_months} months",
        "purpose": str(payload.get("purpose") or MISSING_CATEGORY),
    }

    # derived features (identical formulas to src.features.spec.engineer_features)
    values["annual_inc_log"] = math.log1p(annual_inc) if annual_inc > 0 else float("nan")
    values["loan_to_income"] = loan_amnt / annual_inc if annual_inc and annual_inc > 0 else float("nan")
    if dti == dti and annual_inc == annual_inc:
        disposable = max(annual_inc * (1.0 - dti / 100.0), 0.0)
        values["disposable_income_log"] = math.log1p(disposable)
    else:
        values["disposable_income_log"] = float("nan")

    row = {feature: values.get(feature) for feature in features}
    frame = pd.DataFrame([row], columns=features)
    for column in features:
        if column in CATEGORICAL_FEATURES:
            frame[column] = frame[column].astype("string").fillna(MISSING_CATEGORY).astype(str)
        else:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    return frame
