"""Cliff's delta for the between-type comparisons reported with effect sizes (Section 3.8.3).

Preintervention game-chain contribution, week 3 change in the last-4-h immersive contribution and week 3 change
in immersive carry-over (difference in the probability of >= 5 min of immersive use in the hour with and
without >= 5 min in the preceding 4 hours; valid days). The summed immersive-chain contribution is in
immersive_sum.py.

Usage (inside a run directory, after analyze.py): python effect_sizes.py
Output: effect_sizes.csv
"""
import numpy as np
import pandas as pd


def cliffs_delta(a, b):
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(((a > b).sum() - (a < b).sum()) / (a.size * b.size))


typ = pd.read_csv('inputs/response_types.csv', encoding='utf-8-sig', index_col=0).type
P = pd.read_csv('person_period_group_phi.csv')
# carry-over, preceding 4 h, 5-min criterion
h = pd.read_csv('inputs/hourly_features.csv', encoding='utf-8-sig', usecols=['id', 'hour', 'day', 'valid_day', 'use_SNS', 'use_CONTENT', 'use_GAME'])
h = h[h.id.isin(typ.index)].sort_values(['id', 'hour']).copy()
h['imm'] = h.use_SNS + h.use_CONTENT + h.use_GAME
g = h.groupby('id')
h['prior'] = sum(g.imm.shift(k) for k in range(1, 5))
h['prior_valid'] = sum(g.valid_day.shift(k).fillna(0) for k in range(1, 5)) == 4
h = h[(h.valid_day == 1) & h.prior_valid]
h['period'] = np.where(h.day < 0, 'base', np.where((h.day >= 14) & (h.day <= 20), 'wk3', 'other'))
h = h[h.period != 'other']
h['X'] = h.prior >= 5; h['Y'] = h.imm >= 5
carry = h.groupby(['id', 'period']).apply(
    lambda s: s[s.X].Y.mean() - s[~s.X].Y.mean() if s.X.any() and (~s.X).any() else np.nan).unstack()
carry['chg'] = carry.wk3 - carry.base; carry['type'] = carry.index.map(typ)

out = []
b = P[(P.group == 'game') & (P.period == 'base')]
out.append(('preintervention game-chain contribution', 'sustained - fading',
            cliffs_delta(b[b.type == 'sustained'].phi, b[b.type == 'fading'].phi)))
r = P[P.group.isin(['sns', 'content', 'game'])].groupby(['id', 'period', 'type']).phi_recent.sum().unstack('period').reset_index()
r['chg'] = r.wk3 - r.base
for name, d in [('last-4-h immersive contribution, week 3 change', r), ('immersive carry-over (4 h), week 3 change', carry)]:
    d = d.dropna(subset=['chg'])
    for o in ['fading', 'nonresponder']:
        out.append((name, f'sustained - {o}', cliffs_delta(d[d.type == 'sustained'].chg, d[d.type == o].chg)))
O = pd.DataFrame(out, columns=['measure', 'contrast', 'cliffs_delta'])
O.to_csv('effect_sizes.csv', index=False)
print(O.round(2).to_string(index=False))
