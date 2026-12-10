"""End-to-end API tests against the real persisted model artefacts."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app import app
from src.utils.io import project_path

pytestmark = pytest.mark.skipif(
    not project_path("models/production/model.joblib").exists(), reason="需要先运行 E03 训练模型"
)

GOOD_APPLICATION = {
    "annual_inc": 95000,
    "loan_amnt": 12000,
    "term_months": 36,
    "purpose": "debt_consolidation",
    "emp_length": 8,
    "home_ownership": "MORTGAGE",
    "verification_status": "Verified",
    "application_type": "Individual",
    "addr_state": "CA",
    "dti": 9.5,
    "fico_score": 780,
    "revol_util": 18,
    "revol_bal": 4000,
    "delinq_2yrs": 0,
    "inq_last_6mths": 0,
    "open_acc": 12,
    "total_acc": 28,
    "pub_rec": 0,
    "pub_rec_bankruptcies": 0,
    "tax_liens": 0,
    "acc_now_delinq": 0,
    "delinq_amnt": 0,
    "chargeoff_within_12_mths": 0,
    "mths_since_last_delinq": None,
    "mths_since_last_record": None,
    "credit_history_years": 20,
}

RISKY_APPLICATION = {
    **GOOD_APPLICATION,
    "annual_inc": 21000,
    "loan_amnt": 35000,
    "term_months": 60,
    "purpose": "small_business",
    "home_ownership": "RENT",
    "verification_status": "Not Verified",
    "dti": 42,
    "fico_score": 625,
    "revol_util": 92,
    "revol_bal": 26000,
    "delinq_2yrs": 3,
    "inq_last_6mths": 6,
    "open_acc": 20,
    "pub_rec": 1,
    "pub_rec_bankruptcies": 1,
    "mths_since_last_delinq": 4,
    "credit_history_years": 2,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_finite_pricing(client):
    response = client.post("/api/pricing/predict", json=GOOD_APPLICATION)
    assert response.status_code == 200, response.text
    body = response.json()
    assert 0 < body["pd"] < 1
    assert body["annual_rate"] is not None
    assert 0.005 <= body["annual_rate"] <= 0.60
    assert body["monthly_payment"] > 0
    assert body["expected_loss"] == pytest.approx(body["pd"] * body["lgd"] * body["ead"], rel=1e-6)
    assert body["risk_band"] in {"低", "中低", "中高", "高"}


def test_riskier_application_has_higher_pd_and_rate(client):
    good = client.post("/api/pricing/predict", json=GOOD_APPLICATION).json()
    risky = client.post("/api/pricing/predict", json=RISKY_APPLICATION).json()
    assert risky["pd"] > good["pd"]
    assert risky["expected_loss"] > good["expected_loss"]
    if risky["annual_rate"] is not None and good["annual_rate"] is not None:
        assert risky["annual_rate"] > good["annual_rate"]


def test_invalid_payload_is_rejected(client):
    bad = dict(GOOD_APPLICATION)
    bad["fico_score"] = 1200
    response = client.post("/api/pricing/predict", json=bad)
    assert response.status_code == 422


def test_optional_fields_can_be_missing(client):
    payload = dict(GOOD_APPLICATION)
    payload.pop("mths_since_last_delinq")
    response = client.post("/api/pricing/predict", json=payload)
    assert response.status_code == 200
