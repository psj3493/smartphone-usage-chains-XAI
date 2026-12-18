"""Use time, event count and user count per raw app name, sorted by use time (input of appmap.py).

Usage (run inside the processed-data folder): python app_stats.py
"""
import pandas as pd

E = pd.read_parquet('events.parquet').sort_values(['id', 'ts'], kind='stable')
E['end'] = E.groupby('id').ts.shift(-1)
E['hours'] = (E.end - E.ts).dt.total_seconds().clip(upper=1800).fillna(0) / 3600  # same 30-min cap as sessions.py
A = E[~E.ev.str.startswith('__')]
s = A.groupby('ev').agg(events=('ev', 'size'), users=('id', 'nunique'), hours=('hours', 'sum'))
s = s.sort_values('hours', ascending=False)
s['cum'] = s.hours.cumsum() / s.hours.sum()
s.reset_index().to_csv('app_stats.csv', index=False, encoding='utf-8-sig')
print(len(s), 'app names')
