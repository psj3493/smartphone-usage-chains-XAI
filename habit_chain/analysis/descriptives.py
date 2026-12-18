"""Means, SDs and Spearman correlations of the study variables (Table 3) and the overdependence-by-category
correlations (Appendix D.4), over preintervention valid days.

Usage (run inside the run directory): python descriptives.py
Outputs: table3_descriptives.csv, od_by_category.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

GR = ['MSG', 'SNS', 'CONTENT', 'GAME', 'INFO', 'LIFE']
H = pd.read_csv('inputs/hourly_features.csv', encoding='utf-8-sig')
H = H[(H.in_analysis == 1) & (H.valid_day == 1) & (H.day < 0)]
L = pd.read_csv('inputs/overdependence_levels.csv', encoding='utf-8-sig').set_index('id')

day = H.groupby(['id', 'day'])[[f'use_{g}' for g in GR] + ['use_total', 'screen_sessions']].sum()
P = day.groupby('id').mean() / pd.Series({**{f'use_{g}': 60 for g in GR}, 'use_total': 60, 'screen_sessions': 1})
X = pd.DataFrame({
    'Overdependence': L.sas_total,
    'Habit (SRHI)': L.srhi_total,
    'Daily app use (h)': P.use_total,
    'Functional use (h/day)': P[['use_MSG', 'use_INFO', 'use_LIFE']].sum(axis=1),
    'Immersive use (h/day)': P[['use_SNS', 'use_CONTENT', 'use_GAME']].sum(axis=1),
    'Screen-on (count/day)': P.screen_sessions,
}).loc[P.index]

rows = []
for i, a in enumerate(X.columns):
    r = {'variable': a, 'M': X[a].mean(), 'SD': X[a].std()}
    for j, b in enumerate(X.columns[:i]):
        rho, p = spearmanr(X[a], X[b], nan_policy='omit')
        r[f'rho_{j + 1}'], r[f'p_{j + 1}'] = rho, p
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv('table3_descriptives.csv', index=False)
print(T.round(3).to_string(index=False))

# Overdependence and use by app category, with and without controlling for total use (partial rank correlation).
rank = lambda s: s.rank()
od = []
for g in GR:
    u = P[f'use_{g}']
    rho, p = spearmanr(X.Overdependence, u, nan_policy='omit')
    R = pd.DataFrame({'y': rank(X.Overdependence), 'x': rank(u), 'z': rank(P.use_total)}).dropna()
    res = lambda v: v - np.polyval(np.polyfit(R.z, v, 1), R.z)
    prho, pp = pearsonr(res(R.y), res(R.x))  # partial rank correlation
    od.append((g, rho, p, prho, pp))
O = pd.DataFrame(od, columns=['category', 'rho', 'p', 'partial_rho_total_use', 'p_partial'])
O.to_csv('od_by_category.csv', index=False)
print(O.round(3).to_string(index=False))
