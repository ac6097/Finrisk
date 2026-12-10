"""Unit tests for the pricing and expected-loss mathematics."""
from __future__ import annotations

import numpy as np
import pytest

from src.finance.pricing import (
    PricingAssumptions,
    amortization_schedule,
    annuity_payment,
    annualize_pd_from_hazard,
    expected_loss,
    expected_npv,
    monthly_hazard_from_lifetime_pd,
    npv_of_expected_flows,
    price_amortizing_loan,
    price_amortizing_loans_batch,
    single_period_rate,
)


def test_single_period_identity_holds():
    pd_value, lgd, cf, co, margin = 0.12, 0.55, 0.04, 0.01, 0.02
    rate = single_period_rate(pd_value, lgd, cf, co, margin)
    left = (1 - pd_value) * rate - pd_value * lgd - cf - co
    assert left == pytest.approx(margin, abs=1e-12)


def test_expected_loss_definition():
    assert expected_loss(0.2, 0.5, 10000) == pytest.approx(1000.0)
    assert expected_loss(0.0, 0.9, 10000) == 0.0


def test_annuity_payment_matches_closed_form():
    principal, annual_rate, term = 15000.0, 0.12, 36
    monthly = annual_rate / 12
    expected = principal * monthly / (1 - (1 + monthly) ** (-term))
    assert annuity_payment(principal, annual_rate, term) == pytest.approx(expected)


def test_amortization_reaches_zero_and_interest_declines():
    opening, interest = amortization_schedule(10000.0, 0.1, 36)
    assert np.all(np.diff(opening) < 0)
    assert np.all(np.diff(interest) < 0)
    assert opening[0] == pytest.approx(10000.0)
    assert opening[-1] < 400


def test_hazard_conversion_is_consistent():
    hazard = monthly_hazard_from_lifetime_pd(0.25, 36)
    cumulative = 1 - (1 - hazard) ** 36
    assert cumulative == pytest.approx(0.25, abs=1e-9)
    assert annualize_pd_from_hazard(hazard, 12) == pytest.approx(1 - (1 - hazard) ** 12)


def test_solution_delivers_target_profit():
    assumptions = PricingAssumptions(lgd=0.53)
    result = price_amortizing_loan(15000.0, 0.15, assumptions, term_months=36)
    assert result["status"] == "ok"
    npv = npv_of_expected_flows(15000.0, result["annual_rate"], 36, 0.15, assumptions)
    assert npv == pytest.approx(assumptions.target_profit_rate * 15000.0, abs=1e-5)


def test_rate_increases_with_pd_and_lgd():
    base = price_amortizing_loan(15000.0, 0.05, PricingAssumptions(lgd=0.5))["annual_rate"]
    higher_pd = price_amortizing_loan(15000.0, 0.25, PricingAssumptions(lgd=0.5))["annual_rate"]
    higher_lgd = price_amortizing_loan(15000.0, 0.05, PricingAssumptions(lgd=0.8))["annual_rate"]
    assert higher_pd > base
    assert higher_lgd > base


def test_zero_pd_rate_covers_costs_and_profit():
    assumptions = PricingAssumptions(lgd=0.9)
    result = price_amortizing_loan(15000.0, 0.0, assumptions)
    assert result["status"] == "ok"
    assert result["annual_rate"] > assumptions.funding_cost_annual
    assert result["annual_rate"] < 0.15


def test_extreme_risk_reports_no_solution():
    result = price_amortizing_loan(15000.0, 0.999, PricingAssumptions(lgd=0.95))
    assert result["status"] == "no_solution_rate_too_high"
    assert result["annual_rate"] is None
    assert "风险过高" in result["message"]


def test_batch_matches_scalar():
    assumptions = PricingAssumptions(lgd=0.53)
    principals = np.array([5000.0, 15000.0, 25000.0])
    pds = np.array([0.03, 0.15, 0.35])
    terms = np.array([36, 36, 60])
    lgds = np.array([0.52, 0.52, 0.62])
    batch = price_amortizing_loans_batch(principals, pds, terms, lgds, assumptions)
    for index in range(len(principals)):
        scalar = price_amortizing_loan(
            float(principals[index]),
            float(pds[index]),
            PricingAssumptions(lgd=float(lgds[index])),
            term_months=int(terms[index]),
        )
        assert batch.loc[index, "annual_rate"] == pytest.approx(scalar["annual_rate"], rel=1e-6)


def test_expected_npv_is_positive_at_solved_rate():
    assumptions = PricingAssumptions(lgd=0.53)
    principal = np.array([12000.0])
    pds = np.array([0.2])
    npv = expected_npv(principal, np.array([0.15]), pds, np.array([0.53]), np.array([36]), assumptions)
    assert npv[0] > 0
