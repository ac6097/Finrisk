"""Export the real category vocabularies of the modelling dataset for the frontend form."""
from __future__ import annotations

import json

from src.features.dataset import load_loans
from src.utils.io import project_path


def export_ui_options() -> dict:
    frame = load_loans()
    payload = {
        "term_months": [36, 60],
        "purpose": frame["purpose"].value_counts().head(14).index.tolist(),
        "home_ownership": frame["home_ownership"].value_counts().index.tolist(),
        "verification_status": ["Verified", "Source Verified", "Not Verified"],
        "application_type": frame["application_type"].value_counts().index.tolist(),
        "addr_state": frame["addr_state"].value_counts().head(52).index.tolist(),
        "feature_ranges": {
            "annual_inc": [float(frame["annual_inc"].quantile(0.01)), float(frame["annual_inc"].quantile(0.99))],
            "loan_amnt": [float(frame["loan_amnt"].min()), float(frame["loan_amnt"].max())],
            "dti": [0.0, float(frame["dti"].quantile(0.99))],
            "fico_mid": [float(frame["fico_mid"].quantile(0.01)), float(frame["fico_mid"].quantile(0.99))],
            "revol_util": [0.0, float(frame["revol_util"].quantile(0.99))],
        },
        "example_application": {
            "annual_inc": 65000.0,
            "loan_amnt": 15000.0,
            "term_months": 36,
            "purpose": "debt_consolidation",
            "emp_length": 6.0,
            "home_ownership": "MORTGAGE",
            "verification_status": "Verified",
            "application_type": "Individual",
            "addr_state": "CA",
            "dti": 18.5,
            "fico_score": 700.0,
            "revol_util": 48.0,
            "revol_bal": 12000.0,
            "delinq_2yrs": 0.0,
            "inq_last_6mths": 1.0,
            "open_acc": 10.0,
            "total_acc": 24.0,
            "pub_rec": 0.0,
            "pub_rec_bankruptcies": 0.0,
            "tax_liens": 0.0,
            "acc_now_delinq": 0.0,
            "delinq_amnt": 0.0,
            "chargeoff_within_12_mths": 0.0,
            "mths_since_last_delinq": None,
            "mths_since_last_record": None,
            "credit_history_years": 14.0,
        },
    }
    target = project_path("frontend/public/form_options.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"写入 {target}")
    return payload


if __name__ == "__main__":
    export_ui_options()
