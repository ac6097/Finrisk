"""Create leakage-controlled, mature-cohort features and chronological 70/20/10 split."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT/'data/raw/accepted_2007_to_2018Q4.csv'
OUT = ROOT/'data/processed'
OUT.mkdir(parents=True, exist_ok=True)
CHUNK = 50000
KEEP = ['loan_amnt','term','grade','sub_grade','emp_length','home_ownership','annual_inc','verification_status',
        'issue_d','loan_status','purpose','dti','delinq_2yrs','earliest_cr_line','fico_range_low','fico_range_high',
        'inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc','mort_acc','pub_rec_bankruptcies',
        'acc_now_delinq','tot_coll_amt','tot_cur_bal','total_rev_hi_lim','bc_util','bc_open_to_buy','application_type']
POS = {'Charged Off','Default','Does not meet the credit policy. Status:Charged Off'}
NEG = {'Fully Paid','Does not meet the credit policy. Status:Fully Paid'}
# Dataset snapshot is 2018Q4; require enough elapsed time for a 60-month term.
CUTOFF = pd.Timestamp('2013-12-31')
parts=[]
for c in pd.read_csv(SRC, usecols=KEEP, chunksize=CHUNK, low_memory=False):
    c['issue_date'] = pd.to_datetime(c.issue_d, format='%b-%Y', errors='coerce') + pd.offsets.MonthEnd(0)
    c = c[c.issue_date.le(CUTOFF) & c.loan_status.isin(POS|NEG)].copy()
    if c.empty: continue
    c['default'] = c.loan_status.isin(POS).astype('int8')
    c['fico_mid']=(pd.to_numeric(c.fico_range_low,errors='coerce')+pd.to_numeric(c.fico_range_high,errors='coerce'))/2
    c['loan_to_income']=pd.to_numeric(c.loan_amnt,errors='coerce')/pd.to_numeric(c.annual_inc,errors='coerce').replace(0,np.nan)
    c['credit_history_years']=(c.issue_date-pd.to_datetime(c.earliest_cr_line,format='%b-%Y',errors='coerce')).dt.days/365.25
    c['term']=c.term.astype('string').str.strip()
    c['emp_length']=c.emp_length.astype('string').str.replace(' years','',regex=False).str.replace(' year','',regex=False).str.replace('+','',regex=False).str.replace('< 1','0',regex=False)
    parts.append(c.drop(columns=['issue_d','earliest_cr_line']))
    print('eligible rows:',sum(len(x) for x in parts),flush=True)
df=pd.concat(parts,ignore_index=True)
df=df.sort_values('issue_date',kind='stable').reset_index(drop=True)
df.to_parquet(OUT/'mature_labeled.parquet',index=False)
n=len(df); a=int(n*.7); b=int(n*.9)
df['split']=np.where(np.arange(n)<a,'train',np.where(np.arange(n)<b,'validation','test'))
df.to_parquet(OUT/'modeling.parquet',index=False)
split=df.groupby('split').agg(n=('default','size'),default_rate=('default','mean'),start=('issue_date','min'),end=('issue_date','max')).reset_index()
split.to_csv(OUT/'split_summary.csv',index=False)
info={'total':n,'positive':int(df.default.sum()),'default_rate':float(df.default.mean()),'maturity_cutoff':'2013-12-31','snapshot_assumption':'2018-12-31; excludes later-originated loans to allow 60-month outcome observation','split':split.astype(str).to_dict(orient='records'),'seed':42}
(OUT/'split_info.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(info,ensure_ascii=False,indent=2))
