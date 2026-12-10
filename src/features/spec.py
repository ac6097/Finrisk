"""Feature specification: leakage control, financial feature groups and derived variables.

Every field of the raw LendingClub extract is classified as retained (with its financial
feature group) or excluded (with an explicit reason), producing the auditable
field-disposition table required by the course project.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MISSING_CATEGORY = "MISSING"

GROUP_LABELS = {
    "A": "借款人基本信息",
    "B": "收入与偿债能力",
    "C": "历史信用信息",
    "D": "贷款申请信息",
    "E": "平台已有信用评级",
}

# ---------------------------------------------------------------------------
# Retained application-time features, grouped by financial meaning
# ---------------------------------------------------------------------------
GROUP_A = ["emp_length", "home_ownership", "verification_status", "application_type", "addr_state"]
GROUP_B = [
    "annual_inc", "annual_inc_log", "dti", "loan_to_income", "disposable_income_log",
    "revol_bal", "revol_util",
]
GROUP_C = [
    "fico_mid", "delinq_2yrs", "acc_now_delinq", "delinq_amnt", "inq_last_6mths",
    "open_acc", "total_acc", "pub_rec", "pub_rec_bankruptcies", "tax_liens",
    "chargeoff_within_12_mths", "mths_since_last_delinq", "mths_since_last_record",
    "credit_history_years",
]
GROUP_D = ["loan_amnt", "term", "purpose"]
GROUP_E = ["grade", "sub_grade"]

FEATURE_GROUPS: dict[str, list[str]] = {"A": GROUP_A, "B": GROUP_B, "C": GROUP_C, "D": GROUP_D, "E": GROUP_E}
BASE_GROUPS = ["A", "B", "C", "D"]
BASE_FEATURES: list[str] = [f for group in BASE_GROUPS for f in FEATURE_GROUPS[group]]
ALL_FEATURES: list[str] = BASE_FEATURES + GROUP_E

CATEGORICAL_FEATURES = [
    "emp_length", "home_ownership", "verification_status", "application_type", "addr_state",
    "term", "purpose", "grade", "sub_grade",
]
NUMERIC_FEATURES = [f for f in ALL_FEATURES if f not in CATEGORICAL_FEATURES]

RAW_FEATURE_COLUMNS = [
    "emp_length", "home_ownership", "verification_status", "application_type", "addr_state",
    "annual_inc", "dti", "revol_bal", "revol_util",
    "fico_range_low", "fico_range_high", "delinq_2yrs", "acc_now_delinq", "delinq_amnt",
    "inq_last_6mths", "open_acc", "total_acc", "pub_rec", "pub_rec_bankruptcies",
    "tax_liens", "chargeoff_within_12_mths", "mths_since_last_delinq",
    "mths_since_last_record", "earliest_cr_line",
    "loan_amnt", "term", "purpose", "grade", "sub_grade",
]
META_COLUMNS = ["id", "issue_d", "loan_status", "int_rate", "funded_amnt"]
OUTCOME_COLUMNS = [
    "funded_amnt", "total_pymnt", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee", "installment", "int_rate", "out_prncp",
]

# ---------------------------------------------------------------------------
# Excluded fields with explicit reasons (data-leakage audit)
# ---------------------------------------------------------------------------
LEAKAGE_REASONS: dict[str, str] = {}


def _mark(fields: list[str], reason: str) -> None:
    for field in fields:
        LEAKAGE_REASONS[field] = reason


_mark(
    [
        "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv", "total_rec_prncp",
        "total_rec_int", "total_rec_late_fee", "recoveries", "collection_recovery_fee",
        "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
        "last_fico_range_high", "last_fico_range_low",
    ],
    "贷款发放后产生的还款/回收/贷后征信字段，直接或间接口反映还款结果，禁止入模",
)
_mark(
    ["int_rate", "installment"],
    "平台已有定价结果（利率/月供），入模会使自主定价间接学习自身应计算的目标，最终模型排除",
)
_mark(["grade", "sub_grade"], "平台已有信用评级，仅用于 E4 扩展对照实验，不进入自主定价基础模型")
_mark(["funded_amnt", "funded_amnt_inv"], "审批后的实际放款金额（含投资撮合结果），并非申请时信息，排除")
_mark(["id", "member_id", "url"], "标识符/链接，无金融信息，禁止入模")
_mark(["desc", "title", "emp_title", "zip_code"], "自由文本或高基数地理编码，缺少可靠结构化处理，排除")
_mark(["issue_d", "loan_status"], "放款日期仅用于时间划分，贷款状态用于构造标签，不作为特征")
_mark(
    ["pymnt_plan", "policy_code", "initial_list_status", "disbursement_method"],
    "平台内部流程/常量字段，金融信息有限且与平台机制相关，排除",
)
_mark(
    [
        "annual_inc_joint", "dti_joint", "verification_status_joint", "revol_bal_joint",
        "sec_app_fico_range_low", "sec_app_fico_range_high", "sec_app_earliest_cr_line",
        "sec_app_inq_last_6mths", "sec_app_mort_acc", "sec_app_open_acc", "sec_app_revol_util",
        "sec_app_open_act_il", "sec_app_num_rev_accts", "sec_app_chargeoff_within_12_mths",
        "sec_app_collections_12_mths_ex_med", "sec_app_mths_since_last_major_derog",
    ],
    "共同申请人字段，约95%缺失，仅少数联合贷款可得，排除以避免样本选择偏差",
)
_mark(
    [
        "hardship_flag", "hardship_type", "hardship_reason", "hardship_status", "deferral_term",
        "hardship_amount", "hardship_start_date", "hardship_end_date", "payment_plan_start_date",
        "hardship_length", "hardship_dpd", "hardship_loan_status",
        "orig_projected_additional_accrued_interest", "hardship_payoff_balance_amount",
        "hardship_last_payment_amount", "debt_settlement_flag", "debt_settlement_flag_date",
        "settlement_status", "settlement_date", "settlement_amount", "settlement_percentage",
        "settlement_term",
    ],
    "贷后困境/债务重组记录，只有违约或还款困难贷款才有取值，属结果性信息，排除",
)
_mark(
    [
        "open_acc_6m", "open_act_il", "open_il_12m", "open_il_24m", "mths_since_rcnt_il",
        "total_bal_il", "il_util", "open_rv_12m", "open_rv_24m", "max_bal_bc", "all_util",
        "inq_fi", "total_cu_tl", "inq_last_12m",
    ],
    "仅在2012年后的征信快照中可得（约86万条缺失），缺失结构与放款时间高度相关，排除以避免时间性伪特征",
)
_mark(
    [
        "mort_acc", "bc_util", "bc_open_to_buy", "pct_tl_nvr_dlq", "num_tl_90g_dpd_24m",
        "mo_sin_old_rev_tl_op", "acc_open_past_24mths", "avg_cur_bal", "tot_cur_bal",
        "tot_coll_amt", "total_rev_hi_lim", "num_actv_rev_tl", "num_rev_accts",
    ],
    "2012年前数据100%缺失、之后基本完整；若入模会使“缺失指示”成为放款年份代理并造成训练/验证分布漂移，排除",
)
_mark(
    ["collections_12_mths_ex_med", "mths_since_last_major_derog", "num_tl_120dpd_2m", "num_tl_30dpd"],
    "缺失率极高或几乎为常量，信息量有限，排除",
)

DERIVED_SOURCES = {
    "annual_inc_log": "annual_inc",
    "loan_to_income": "loan_amnt / annual_inc",
    "disposable_income_log": "annual_inc × (1 − dti/100)",
    "credit_history_years": "issue_d − earliest_cr_line",
    "fico_mid": "(fico_range_low + fico_range_high) / 2",
}


def field_disposition(raw_fields: list[str]) -> pd.DataFrame:
    """Keep/exclude decision, financial feature group and reason for every raw field."""
    group_of: dict[str, str] = {}
    for group, feats in FEATURE_GROUPS.items():
        for feature in feats:
            group_of[feature] = group
    derived_sources: dict[str, str] = {
        "fico_range_low": "derived → fico_mid",
        "fico_range_high": "derived → fico_mid",
    }
    rows = []
    for field in raw_fields:
        if field in group_of:
            group = group_of[field]
            rows.append(
                {
                    "field": field,
                    "decision": "keep" if group != "E" else "extension_only",
                    "feature_group": f"{group}-{GROUP_LABELS[group]}",
                    "reason": "申请/审批时可得，纳入基础自主定价特征"
                    if group != "E"
                    else "平台评级，仅用于扩展对照实验",
                }
            )
        elif field in LEAKAGE_REASONS:
            rows.append({"field": field, "decision": "exclude", "feature_group": "", "reason": LEAKAGE_REASONS[field]})
        elif field in derived_sources:
            rows.append(
                {"field": field, "decision": "derived", "feature_group": "C-历史信用信息", "reason": derived_sources[field]}
            )
        elif field == "earliest_cr_line":
            rows.append(
                {"field": field, "decision": "derived", "feature_group": "C-历史信用信息", "reason": "derived → credit_history_years"}
            )
        else:
            rows.append(
                {
                    "field": field,
                    "decision": "exclude",
                    "feature_group": "",
                    "reason": "未纳入特征清单（与已有特征高度重复或金融信息有限）",
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cleaning / engineering
# ---------------------------------------------------------------------------
def clean_emp_length(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.lower()
    text = text.str.replace(" years", "", regex=False).str.replace(" year", "", regex=False)
    text = text.str.replace("+", "", regex=False).str.replace("< 1", "0", regex=False)
    values = pd.to_numeric(text, errors="coerce")
    return values.astype("float64").clip(0, 10)


def parse_month(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format="%b-%Y", errors="coerce")


def clean_loan_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply economically motivated cleaning rules (never uses target information)."""
    out = frame.copy()
    out["issue_date"] = parse_month(out["issue_d"]) + pd.offsets.MonthEnd(0)
    out["term"] = out["term"].astype("string").str.strip()
    out["term_months"] = pd.to_numeric(out["term"].str.extract(r"(\d+)")[0], errors="coerce")
    out["emp_length"] = clean_emp_length(out["emp_length"])
    for column in ["annual_inc", "dti", "revol_util", "bc_util", "loan_amnt", "funded_amnt", "int_rate"]:
        if column in out:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    out.loc[out["annual_inc"] < 1000, "annual_inc"] = np.nan
    out.loc[(out["dti"] > 100) | (out["dti"] < 0), "dti"] = np.nan
    out.loc[out["revol_util"] < 0, "revol_util"] = np.nan
    out.loc[out["loan_amnt"] <= 0, "loan_amnt"] = np.nan
    return out


def engineer_features(frame: pd.DataFrame, annual_inc_cap: float | None = None) -> pd.DataFrame:
    """Construct derived financial features.

    ``annual_inc_cap`` must be estimated on the training set only (winsorisation of income).
    """
    out = frame.copy()
    if "issue_date" not in out.columns and "issue_d" in out.columns:
        out["issue_date"] = parse_month(out["issue_d"]) + pd.offsets.MonthEnd(0)
    annual_inc = out["annual_inc"].astype(float)
    if annual_inc_cap is not None:
        annual_inc = annual_inc.clip(upper=annual_inc_cap)
    out["annual_inc"] = annual_inc
    out["annual_inc_log"] = np.log1p(annual_inc)
    out["loan_to_income"] = out["loan_amnt"] / annual_inc.replace(0, np.nan)
    out["fico_mid"] = (out["fico_range_low"].astype(float) + out["fico_range_high"].astype(float)) / 2.0
    earliest = parse_month(out["earliest_cr_line"])
    out["credit_history_years"] = (out["issue_date"] - earliest).dt.days / 365.25
    out.loc[out["credit_history_years"] < 0, "credit_history_years"] = np.nan
    disposable = annual_inc * (1.0 - out["dti"].astype(float) / 100.0)
    out["disposable_income_log"] = np.log1p(disposable.clip(lower=0))
    for column in ["annual_inc_log", "loan_to_income", "credit_history_years", "disposable_income_log"]:
        out[column] = out[column].replace([np.inf, -np.inf], np.nan)
    for column in CATEGORICAL_FEATURES:
        if column in out:
            out[column] = out[column].astype("string").fillna(MISSING_CATEGORY).astype(str)
    return out


def feature_matrix(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Select and type-cast features so training and inference share exactly one schema."""
    matrix = frame[features].copy()
    for column in features:
        if column in CATEGORICAL_FEATURES:
            matrix[column] = matrix[column].astype("string").fillna(MISSING_CATEGORY).astype(str)
        else:
            matrix[column] = pd.to_numeric(matrix[column], errors="coerce").astype(float)
    return matrix


