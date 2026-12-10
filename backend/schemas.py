"""Pydantic request/response schemas for the FinRisk pricing API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LoanApplication(BaseModel):
    """Raw loan application fields (all derivable features are computed by the backend)."""

    model_config = ConfigDict(extra="ignore")

    annual_inc: float = Field(..., ge=1000, le=10_000_000, description="年收入（美元）")
    loan_amnt: float = Field(..., ge=500, le=40000, description="贷款金额（美元）")
    term_months: Literal[36, 60] = Field(..., description="贷款期限（月）")
    purpose: str = Field(..., min_length=2, max_length=40, description="贷款用途")
    emp_length: float = Field(5, ge=0, le=10, description="就业年限（年，10 表示 10 年以上）")
    home_ownership: str = Field(..., min_length=2, max_length=20, description="住房情况")
    verification_status: str = Field(..., min_length=2, max_length=30, description="收入核验状态")
    application_type: str = Field("Individual", max_length=20, description="申请类型")
    addr_state: str = Field(..., min_length=2, max_length=2, description="所在州（两位代码）")
    dti: float = Field(..., ge=0, le=100, description="债务收入比（%）")
    fico_score: float = Field(..., ge=300, le=850, description="FICO 信用评分")
    revol_util: float = Field(..., ge=0, le=150, description="循环信用额度使用率（%）")
    revol_bal: float = Field(12000, ge=0, le=5_000_000, description="循环信用余额（美元）")
    delinq_2yrs: float = Field(0, ge=0, le=50, description="过去2年逾期次数")
    inq_last_6mths: float = Field(0, ge=0, le=100, description="过去6个月信用查询次数")
    open_acc: float = Field(10, ge=0, le=100, description="未结清信用账户数")
    total_acc: float = Field(22, ge=0, le=200, description="信用账户总数")
    pub_rec: float = Field(0, ge=0, le=50, description="公共不良记录数")
    pub_rec_bankruptcies: float = Field(0, ge=0, le=20, description="破产记录数")
    tax_liens: float = Field(0, ge=0, le=50, description="税务留置数量")
    acc_now_delinq: float = Field(0, ge=0, le=20, description="当前逾期账户数")
    delinq_amnt: float = Field(0, ge=0, le=1_000_000, description="逾期金额（美元）")
    chargeoff_within_12_mths: float = Field(0, ge=0, le=20, description="12个月内核销账户数")
    mths_since_last_delinq: float | None = Field(None, ge=0, le=600, description="距上次逾期月数（无逾期留空）")
    mths_since_last_record: float | None = Field(None, ge=0, le=600, description="距上次公共记录月数")
    credit_history_years: float = Field(..., ge=0, le=80, description="信用历史长度（年）")


class ModelInfo(BaseModel):
    name: str
    calibration: str
    roc_auc: float
    ks: float
    version: str


class PricingResponse(BaseModel):
    status: str = Field(..., description="ok / no_solution_rate_too_high / no_solution_rate_below_floor")
    message: str
    annual_rate: float | None
    monthly_payment: float | None
    pd: float
    pd_raw: float
    expected_loss: float
    ead: float
    lgd: float
    term_months: int
    annual_default_probability: float
    monthly_hazard: float
    risk_band: str
    single_period_rate: float
    assumptions: dict
    model: ModelInfo


class HealthResponse(BaseModel):
    status: str
    model: str
    calibration: str
