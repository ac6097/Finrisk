"""Credit risk quantification and loan risk pricing.

Two pricing models are implemented:

1. ``single_period_rate`` - the one-period break-even identity
   ``(1 - PD) * r - PD * LGD - cf - co = m``  =>  ``r = (cf + co + PD * LGD + m) / (1 - PD)``
   used to explain how default risk becomes a credit risk premium.

2. ``price_amortizing_loan`` - a monthly amortising cash-flow model. The lifetime PD predicted by
   the machine-learning model is converted into a constant monthly default hazard
   ``h = 1 - (1 - PD) ** (1 / T)`` (no reliable default-timing data, assumption stated explicitly),
   expected cash flows are discounted at the funding cost, and the annual contract rate is solved
   numerically so that NPV equals the required target profit.

Accounting identities are kept explicit to avoid double counting the funding cost:
``cf`` is only a discount rate, while ``co`` and ``m`` are explicit cash requirements.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq


@dataclass
class PricingAssumptions:
    funding_cost_annual: float = 0.040
    operating_cost_rate: float = 0.010
    target_profit_rate: float = 0.020
    lgd: float = 0.53
    term_months: int = 36
    min_annual_rate: float = 0.005
    max_annual_rate: float = 0.600
    tolerance: float = 1e-8

    def to_dict(self) -> dict:
        return asdict(self)


def expected_loss(pd_lifetime: float, lgd: float, ead: float) -> float:
    """EL = PD x LGD x EAD (single-period expected credit loss in currency units)."""
    return float(np.clip(pd_lifetime, 0.0, 1.0) * np.clip(lgd, 0.0, 1.0) * max(ead, 0.0))


def single_period_rate(
    pd_lifetime: float,
    lgd: float,
    funding_cost: float,
    operating_cost: float,
    target_profit: float,
) -> float:
    """Closed-form single-period rate required to achieve the target margin."""
    pd_lifetime = float(np.clip(pd_lifetime, 0.0, 0.999))
    return (funding_cost + operating_cost + pd_lifetime * lgd + target_profit) / (1.0 - pd_lifetime)


def annualize_pd_from_hazard(monthly_hazard: float, months: int = 12) -> float:
    """Convert a constant monthly hazard into a cumulative default probability over ``months``."""
    return float(1.0 - (1.0 - monthly_hazard) ** months)


def monthly_hazard_from_lifetime_pd(pd_lifetime: float, term_months: int) -> float:
    """Constant monthly hazard consistent with the predicted lifetime default probability."""
    pd_lifetime = float(np.clip(pd_lifetime, 0.0, 0.999999))
    return float(1.0 - (1.0 - pd_lifetime) ** (1.0 / term_months))


def annuity_payment(principal: float, annual_rate: float, term_months: int) -> float:
    """Equal monthly payment (annuity) for a fully amortising loan."""
    monthly = annual_rate / 12.0
    if abs(monthly) < 1e-12:
        return principal / term_months
    return principal * monthly / (1.0 - (1.0 + monthly) ** (-term_months))


def amortization_schedule(principal: float, annual_rate: float, term_months: int) -> tuple[np.ndarray, np.ndarray]:
    """Scheduled opening balances and interest payments (no prepayment, no default)."""
    payment = annuity_payment(principal, annual_rate, term_months)
    monthly = annual_rate / 12.0
    opening = np.empty(term_months)
    interest = np.empty(term_months)
    balance = principal
    for month in range(term_months):
        opening[month] = balance
        interest[month] = balance * monthly
        balance = balance + interest[month] - payment
        if balance < 0:
            balance = 0.0
    return opening, interest


def expected_cash_flows(
    principal: float,
    annual_rate: float,
    term_months: int,
    pd_lifetime: float,
    lgd: float,
    funding_cost_annual: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Probability-weighted expected cash flows and their present values."""
    hazard = monthly_hazard_from_lifetime_pd(pd_lifetime, term_months)
    payment = annuity_payment(principal, annual_rate, term_months)
    opening, _ = amortization_schedule(principal, annual_rate, term_months)
    survival = (1.0 - hazard) ** np.arange(term_months)
    recovery_base = (1.0 - float(np.clip(lgd, 0.0, 1.0))) * opening
    inflows = survival * ((1.0 - hazard) * payment + hazard * recovery_base)
    discount = (1.0 + funding_cost_annual / 12.0) ** -(np.arange(term_months) + 1)
    return inflows, discount, np.full(term_months, payment)


def npv_of_expected_flows(
    principal: float,
    annual_rate: float,
    term_months: int,
    pd_lifetime: float,
    assumptions: PricingAssumptions,
) -> float:
    """NPV net of principal and operating costs, in currency units."""
    inflows, discount, _ = expected_cash_flows(
        principal, annual_rate, term_months, pd_lifetime, assumptions.lgd, assumptions.funding_cost_annual
    )
    return float(np.sum(inflows * discount) - principal - assumptions.operating_cost_rate * principal)


def price_amortizing_loan(
    principal: float,
    pd_lifetime: float,
    assumptions: PricingAssumptions,
    term_months: int | None = None,
) -> dict:
    """Solve for the annual contract rate that delivers target profit (NPV = m x principal).

    ``status`` is one of ``ok``, ``no_solution_rate_too_high`` (risk cannot be priced inside the
    simulated rate range) or ``no_solution_rate_below_floor``.
    """
    term = int(term_months or assumptions.term_months)
    pd_lifetime = float(np.clip(pd_lifetime, 0.0, 0.999))
    target_amount = assumptions.target_profit_rate * principal

    def objective(rate: float) -> float:
        return npv_of_expected_flows(principal, rate, term, pd_lifetime, assumptions) - target_amount

    low, high = assumptions.min_annual_rate, assumptions.max_annual_rate
    f_low, f_high = objective(low), objective(high)
    hazard = monthly_hazard_from_lifetime_pd(pd_lifetime, term)
    base = {
        "pd_lifetime": pd_lifetime,
        "monthly_hazard": hazard,
        "annual_default_probability": annualize_pd_from_hazard(hazard),
        "term_months": term,
        "ead": float(principal),
        "lgd": assumptions.lgd,
        "expected_loss": expected_loss(pd_lifetime, assumptions.lgd, principal),
        "assumptions": assumptions.to_dict(),
    }

    if f_low >= 0:
        rate, status = low, "no_solution_rate_below_floor"
    elif f_high <= 0:
        return {
            **base,
            "status": "no_solution_rate_too_high",
            "annual_rate": None,
            "monthly_rate": None,
            "monthly_payment": None,
            "npv": float(f_high + target_amount),
            "message": "在模拟利率上限内无法覆盖预期损失与目标收益，该笔贷款风险过高，建议拒绝或要求增信",
        }
    else:
        rate = brentq(objective, low, high, xtol=assumptions.tolerance, maxiter=200)
        status = "ok"

    payment = annuity_payment(principal, rate, term)
    inflow, discount, _ = expected_cash_flows(
        principal, rate, term, pd_lifetime, assumptions.lgd, assumptions.funding_cost_annual
    )
    npv = float(np.sum(inflow * discount) - principal - assumptions.operating_cost_rate * principal)
    return {
        **base,
        "status": status,
        "annual_rate": float(rate),
        "monthly_rate": float(rate / 12.0),
        "monthly_payment": float(payment),
        "npv": npv,
        "expected_present_inflow": float(np.sum(inflow * discount)),
        "message": "定价成功" if status == "ok" else "所需利率低于模拟区间下限，按区间下限报价",
    }


def _expected_npv_batch(
    annual_rate: float,
    principal: np.ndarray,
    pd_lifetime: np.ndarray,
    lgds: np.ndarray,
    term_months: int,
    funding_cost_annual: float,
    operating_cost_rate: float,
) -> np.ndarray:
    """Vectorised NPV of expected cash flows for many loans of the same term."""
    hazard = 1.0 - (1.0 - np.clip(pd_lifetime, 0.0, 0.999999)) ** (1.0 / term_months)
    monthly = np.asarray(annual_rate, dtype=float) / 12.0
    with np.errstate(divide="ignore", invalid="ignore"):
        payment = principal * monthly / (1.0 - (1.0 + monthly) ** (-term_months))
    opening = principal.copy()
    survival = np.ones_like(principal)
    npv = np.zeros_like(principal)
    discount_rate = 1.0 + funding_cost_annual / 12.0
    for month in range(1, term_months + 1):
        interest = opening * monthly
        principal_paid = payment - interest
        inflow = survival * ((1.0 - hazard) * payment + hazard * (1.0 - lgds) * opening)
        npv += inflow / discount_rate**month
        survival = survival * (1.0 - hazard)
        opening = np.maximum(opening - principal_paid, 0.0)
    return npv - principal - operating_cost_rate * principal


def price_amortizing_loans_batch(
    principal: np.ndarray,
    pd_lifetime: np.ndarray,
    term_months: np.ndarray,
    lgd: np.ndarray,
    assumptions: PricingAssumptions,
) -> pd.DataFrame:
    """Vectorised pricing of many loans (bisection on the NPV identity), grouped by term."""
    principal = np.asarray(principal, dtype=float)
    pd_lifetime = np.asarray(pd_lifetime, dtype=float)
    term_months = np.asarray(term_months, dtype=int)
    lgd = np.asarray(lgd, dtype=float)
    result = pd.DataFrame(
        {
            "status": np.array(["ok"] * len(principal), dtype=object),
            "annual_rate": np.full(len(principal), np.nan),
            "monthly_payment": np.full(len(principal), np.nan),
            "npv": np.full(len(principal), np.nan),
        }
    )
    for term in np.unique(term_months):
        mask = term_months == term
        p = principal[mask]
        pdm = np.clip(pd_lifetime[mask], 0.0, 0.999)
        lgdm = lgd[mask]
        target = assumptions.target_profit_rate * p
        low, high = assumptions.min_annual_rate, assumptions.max_annual_rate

        def objective(rate: float) -> np.ndarray:
            return (
                _expected_npv_batch(
                    rate, p, pdm, lgdm, int(term), assumptions.funding_cost_annual, assumptions.operating_cost_rate
                )
                - target
            )

        f_low, f_high = objective(low), objective(high)
        too_high = f_high <= 0
        below_floor = f_low >= 0
        rates = np.full(p.shape, np.nan)
        rates[below_floor] = low
        bisect = ~(too_high | below_floor)
        if bisect.any():
            lo = np.full(p.shape, low)
            hi = np.full(p.shape, high)
            idx = np.where(bisect)[0]
            for _ in range(90):
                mid = (lo + hi) / 2.0
                f_mid = objective(mid)
                negative = f_mid < 0
                lo[idx] = np.where(negative, mid, lo)[idx]
                hi[idx] = np.where(negative, hi, mid)[idx]
            rates[bisect] = (lo[bisect] + hi[bisect]) / 2.0

        monthly = rates / 12.0
        with np.errstate(divide="ignore", invalid="ignore"):
            payments = np.where(
                np.abs(monthly) < 1e-12, p / term, p * monthly / (1.0 - (1.0 + monthly) ** (-term))
            )
        status = np.array(["ok"] * p.size, dtype=object)
        status[below_floor] = "no_solution_rate_below_floor"
        status[too_high] = "no_solution_rate_too_high"
        index = np.where(mask)[0]
        result.loc[index, "status"] = status
        result.loc[index, "annual_rate"] = rates
        result.loc[index, "monthly_payment"] = payments
        result.loc[index, "npv"] = objective(np.where(np.isnan(rates), low, rates)) + target
    return result


def expected_npv(
    principal: np.ndarray,
    annual_rate: np.ndarray,
    pd_lifetime: np.ndarray,
    lgd: np.ndarray,
    term_months: np.ndarray,
    assumptions: PricingAssumptions,
) -> np.ndarray:
    """Expected NPV (net of principal and operating cost) for many loans at a given contract rate."""
    principal = np.asarray(principal, dtype=float)
    annual_rate = np.asarray(annual_rate, dtype=float)
    pd_lifetime = np.asarray(pd_lifetime, dtype=float)
    lgd = np.asarray(lgd, dtype=float)
    term_months = np.asarray(term_months, dtype=int)
    output = np.full(principal.shape, np.nan)
    for term in np.unique(term_months):
        mask = term_months == term
        output[mask] = _expected_npv_batch(
            annual_rate[mask],
            principal[mask],
            pd_lifetime[mask],
            lgd[mask],
            int(term),
            assumptions.funding_cost_annual,
            assumptions.operating_cost_rate,
        )
    return output


def price_curve(
    pd_grid: np.ndarray,
    lgd: float,
    funding_cost: float,
    operating_cost: float,
    target_profit: float,
    term_months: int = 36,
    principal: float = 15000.0,
) -> dict:
    """Single-period and amortising rates over a PD grid (used by E06 curves)."""
    assumptions = PricingAssumptions(
        funding_cost_annual=funding_cost,
        operating_cost_rate=operating_cost,
        target_profit_rate=target_profit,
        lgd=lgd,
        term_months=term_months,
    )
    single = [single_period_rate(p, lgd, funding_cost, operating_cost, target_profit) for p in pd_grid]
    amortizing, statuses = [], []
    for p in pd_grid:
        result = price_amortizing_loan(principal, float(p), assumptions, term_months=term_months)
        amortizing.append(result["annual_rate"] if result["annual_rate"] is not None else np.nan)
        statuses.append(result["status"])
    return {
        "pd": pd_grid,
        "single_period": np.array(single),
        "amortizing": np.array(amortizing),
        "status": statuses,
    }

