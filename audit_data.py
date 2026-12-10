from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'data/raw/accepted_2007_to_2018Q4.csv'
OUT = ROOT / 'results/audit'
OUT.mkdir(parents=True, exist_ok=True)
CHUNK = 50000

counts = {'rows': 0, 'statuses': {}, 'terms': {}, 'issues': {}}
missing = None
sample = None
ids = set()
duplicate_ids = 0
for chunk in pd.read_csv(SRC, chunksize=CHUNK, low_memory=False):
    if missing is None:
        missing = pd.Series(0, index=chunk.columns, dtype='int64')
        sample = chunk.head(1000).copy()
    counts['rows'] += len(chunk)
    missing += chunk.isna().sum()
    for col, key in [('loan_status', 'statuses'), ('term', 'terms'), ('issue_d', 'issues')]:
        v = chunk[col].fillna('<MISSING>').astype(str).value_counts()
        for k, n in v.items(): counts[key][k] = counts[key].get(k, 0) + int(n)
    if 'id' in chunk:
        for value in chunk['id'].dropna().astype(str):
            if value in ids: duplicate_ids += 1
            else: ids.add(value)
    print(f"scanned {counts['rows']:,}", flush=True)

schema = []
for col in sample.columns:
    schema.append({'field': col, 'inferred_dtype': str(sample[col].dtype), 'financial_meaning': col.replace('_', ' ')})
pd.DataFrame(schema).to_csv(OUT/'field_inventory.csv', index=False, encoding='utf-8-sig')
miss = pd.DataFrame({'field': missing.index, 'missing_count': missing.values, 'missing_rate': missing.values/counts['rows']})
miss.to_csv(OUT/'missingness.csv', index=False, encoding='utf-8-sig')
counts.update({'file': SRC.name, 'bytes': SRC.stat().st_size, 'field_count': len(sample.columns),
               'fields': list(sample.columns), 'duplicate_id_count': duplicate_ids,
               'missing': dict(zip(missing.index, map(int, missing.values)))})
counts['issue_month_min'] = min(counts['issues'], key=lambda x: pd.to_datetime(x, format='%b-%Y', errors='coerce') or pd.Timestamp.max)
counts['issue_month_max'] = max(counts['issues'], key=lambda x: pd.to_datetime(x, format='%b-%Y', errors='coerce') or pd.Timestamp.min)
(OUT/'audit_summary.json').write_text(json.dumps(counts, indent=2, ensure_ascii=False), encoding='utf-8')
(OUT/'audit_report.md').write_text('# LendingClub 原始数据审计\n\n'+
 f"- 文件：`{SRC.name}`（{SRC.stat().st_size:,} bytes）\n- 样本：{counts['rows']:,}\n- 字段：{len(sample.columns)}\n- 重复 ID：{duplicate_ids:,}\n- 放款月份：{counts['issue_month_min']} 至 {counts['issue_month_max']}\n\n## loan_status\n\n"+
 '\n'.join(f'- {k}: {v:,}' for k,v in sorted(counts['statuses'].items()))+'\n\n## term\n\n'+
 '\n'.join(f'- {k}: {v:,}' for k,v in sorted(counts['terms'].items()))+'\n\n完整字段缺失率见 `missingness.csv`，字段清单见 `field_inventory.csv`。\n', encoding='utf-8')
print('AUDIT COMPLETE', counts['rows'], len(sample.columns), 'duplicate IDs', duplicate_ids)
