"""Build the participant table (id_map.csv) and overdependence levels (overdependence_levels.csv).

Usage (run inside the processed-data folder): python participants.py
Inputs: survey_raw.csv (SAS and SRHI items), careless.csv, presurvey.csv, logs/*.csv
"""
import glob
import os

import numpy as np
import pandas as pd

MIN_VALID_DAYS = 2  # participants with fewer valid days (>= 90% of hours logged) are excluded
# Flagged on manual review in addition to the rule below (mode share .71 with a near-maximum SAS score).
CARELESS_MANUAL = ['p110']
ANSWER = {'전혀 그렇지 않다.': 1, '그렇지 않다.': 2, '약간 그렇지 않다.': 3, '약간 그렇다.': 4, '그렇다.': 5, '매우 그렇다.': 6}

raw = pd.read_csv('survey_raw.csv', encoding='utf-8-sig', dtype=str)
items = lambda a, b: raw.iloc[:, a:b].apply(lambda col: col.str.strip().map(ANSWER))
s = pd.DataFrame({'id': raw.iloc[:, 0], 'SAS33': items(10, 43).sum(axis=1), 'SRHI12': items(43, 55).sum(axis=1)})
c = pd.read_csv('careless.csv')
q = pd.read_csv('presurvey.csv', encoding='utf-8-sig', dtype=str)
q.columns = ['id', 'sex', 'age', 'job', 'consent', 'q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'q7', 'q8', 'q9', 'src']
logs = pd.DataFrame({'log_file': [os.path.basename(f) for f in sorted(glob.glob('logs/*.csv'))]})
logs['id'] = logs.log_file.str.split('_').str[0]
logs['device_id'] = logs.log_file.str.replace('.csv', '', regex=False).str.split('_').str[1]
valid = {}
for f in sorted(glob.glob('logs/*.csv')):
    t = pd.read_csv(f, usecols=['timestamp_ms'], dtype=str).timestamp_ms
    t = pd.to_datetime(pd.to_numeric(t), unit='ms', utc=True).dt.tz_convert('Asia/Seoul').dt.tz_localize(None)
    h = pd.Series(t.dt.floor('h').unique())
    valid[os.path.basename(f).split('_')[0]] = int((h.dt.normalize().value_counts() >= 0.9 * 24).sum())
days = pd.Series(valid)

ids = sorted(set(q.id) | set(s.id) | set(logs.id))
M = pd.DataFrame({'id': ids})
M = M.merge(logs[['id', 'device_id', 'log_file']], on='id', how='left')
M = M.merge(q[['id', 'sex', 'age', 'job']], on='id', how='left')
M = M.merge(s[['id', 'SAS33', 'SRHI12']].rename(columns={'SAS33': 'sas_total', 'SRHI12': 'srhi_total'}), on='id', how='left')
M['sas_item_mean'] = (M.sas_total / 33).round(3)
# Levels: midpoints between the anchors of the 6-point scale (item mean 3.5 and 4.5).
M['level'] = np.select([M.sas_item_mean < 3.5, M.sas_item_mean < 4.5, M.sas_item_mean >= 4.5], [1, 2, 3], np.nan)
M.loc[M.sas_total.isna(), 'level'] = np.nan
M['level_label'] = M.level.map({1: 'low', 2: 'middle', 3: 'high'})
M['careless_flag'] = (M.id.map(c.set_index('id')['flags']) >= 2).astype(float)
M.loc[M.id.isin(CARELESS_MANUAL), 'careless_flag'] = 1.0
M.loc[M.sas_total.isna(), 'careless_flag'] = np.nan
M['has_log'] = M.log_file.notna().astype(float)
M['in_analysis'] = ((M.has_log == 1) & M.sas_total.notna() & (M.id.map(days).fillna(0) >= MIN_VALID_DAYS)).astype(float)
has = M.sas_total.notna()
e1, e2 = np.percentile(M.loc[has, 'sas_total'], [100 / 3, 200 / 3], method='inverted_cdf')  # sample tertiles
M.loc[has, 'level_tertile'] = np.select([M.sas_total <= e1, M.sas_total <= e2], [1, 2], 3)[has.values].astype(float)
cols = ['id', 'device_id', 'log_file', 'sex', 'age', 'job', 'sas_total', 'sas_item_mean', 'level', 'level_label',
        'srhi_total', 'careless_flag', 'has_log', 'in_analysis', 'level_tertile']
M[cols].to_csv('id_map.csv', index=False, encoding='utf-8-sig')
M[['id', 'sas_total', 'sas_item_mean', 'level', 'level_label', 'srhi_total', 'careless_flag', 'has_log', 'in_analysis',
   'level_tertile']].to_csv('overdependence_levels.csv', index=False, encoding='utf-8-sig')
print(f'{len(M)} participants, {int(M.in_analysis.sum())} in analysis')
