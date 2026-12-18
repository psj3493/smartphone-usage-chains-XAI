"""Early reductions compared with natural week-to-week variation (Section 3.6.1, Appendix A.3).

1. McNemar test: participants whose average daily use fell by >= 10% from preintervention week 1 (study days
   1-7) to week 2 (days 8-14), compared within participants with a >= 10% reduction in intervention week 1
   relative to the preintervention mean (exact test on the discordant pairs).
2. Natural-variation distribution: for each participant, each set of 7 consecutive preintervention days
   (circular arrangement, 14 sets) is compared with the remaining 7 days; the actual week 1 reduction is checked
   against the top 5% of this distribution (share of the 14 natural reductions at least as large < .05).
Valid days only.

Usage (inside a run directory): python natural_variation.py
Output: natural_variation.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

h = pd.read_csv('inputs/hourly_features.csv', encoding='utf-8-sig', usecols=['id', 'day', 'valid_day', 'use_total'])
typ = pd.read_csv('inputs/response_types.csv', encoding='utf-8-sig').set_index('id').type
h = h[h.id.isin(typ.index)]
d = h.groupby(['id', 'day']).agg(u=('use_total', 'sum'), v=('valid_day', 'first')).reset_index()
rows = []
for i, g in d.groupby('id'):
    g = g.sort_values('day'); val = g[g.v == 1]
    pre = val[val.day < 0].u.mean(); w1 = val[(val.day >= 0) & (val.day <= 6)].u.mean()
    pw1 = val[val.day < -7].u.mean(); pw2 = val[(val.day >= -7) & (val.day < 0)].u.mean()
    E = (pre - w1) / pre
    p = g[g.day < 0]; u = p.u.values; ok = p.v.values == 1
    mean = lambda ix: u[[k for k in ix if ok[k]]].mean()
    nat = []
    for s in range(14):
        blk = [(s + k) % 14 for k in range(7)]; rest = [k for k in range(14) if k not in blk]
        b = mean(rest); nat.append((b - mean(blk)) / b)
    nat = np.array(nat)
    rows.append(dict(id=i, type=typ[i], pre_week_drop=(pw1 - pw2) / pw1 >= .10, wk1_drop=E >= .10, wk1_reduction=E,
                     p_nat=(nat >= E).mean(), exceeds_nat95=(nat >= E).mean() < .05))
R = pd.DataFrame(rows)
b = int((R.wk1_drop & ~R.pre_week_drop).sum()); c = int((~R.wk1_drop & R.pre_week_drop).sum())
print(f'>= 10% drop before intervention: {R.pre_week_drop.sum()}/{len(R)}; in intervention week 1: {R.wk1_drop.sum()}/{len(R)}')
print(f'discordant: week 1 only {b}, preintervention only {c}; exact McNemar p = {binomtest(b, b + c, .5).pvalue:.3f}')
for t in ['sustained', 'fading']:
    s = R[R.type == t]
    print(f'{t}: week 1 reduction above the top 5% of natural variation {s.exceeds_nat95.sum()}/{len(s)}; median week 1 reduction {100 * s.wk1_reduction.median():.1f}%')
R.to_csv('natural_variation.csv', index=False)
