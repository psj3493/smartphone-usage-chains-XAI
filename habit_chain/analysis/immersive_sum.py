"""Summed immersive-chain contribution (SNS + content + game) by response type and week (Section 4.5.1).

Sums the GS-SHAP values of the three immersive chains in each explained window, averages them by participant
and period, and compares changes from the preintervention period between response types with permutation
tests (10,000 permutations of type labels), leave-one-out checks, HC3 regressions with the preintervention
contribution as a covariate, and Cliff's delta.

Usage (inside a run directory): python immersive_sum.py
Outputs: immersive_sum_person.csv, immersive_sum_tests.csv
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon

IMM = ['sns', 'content', 'game']
PAIRS = [('sustained', 'fading'), ('sustained', 'nonresponder'), ('fading', 'nonresponder')]
rng = np.random.default_rng(0)


def cliffs_delta(a, b):
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(((a > b).sum() - (a < b).sum()) / (a.size * b.size))


def perm_p(x, lab, a, b, n=10000):
    obs = x[lab == a].mean() - x[lab == b].mean()
    m = (lab == a) | (lab == b); xs, ls = x[m], lab[m]
    cnt = 0
    for _ in range(n):
        p = rng.permutation(ls)
        cnt += abs(xs[p == a].mean() - xs[p == b].mean()) >= abs(obs) - 1e-12
    return obs, (cnt + 1) / (n + 1)


typ = pd.read_csv('inputs/response_types.csv', encoding='utf-8-sig', index_col=0).type
G = pd.concat([pd.read_csv('gs_tr_a.csv'), pd.read_csv('gs_tr_b.csv')])
G = G[G.group.isin(IMM)]
win = G.groupby(['id', 'period', 'win']).phi.sum().reset_index()
P = win.groupby(['id', 'period']).phi.mean().unstack()
P['type'] = P.index.map(typ)
for w in ['wk1', 'wk2', 'wk3']:
    P['chg_' + w] = P[w] - P['base']
P.to_csv('immersive_sum_person.csv')

print('Mean summed immersive contribution (min per window) by type and period')
print(P.groupby('type')[['base', 'wk1', 'wk2', 'wk3']].mean().round(2))
for t in ['sustained', 'fading', 'nonresponder']:
    s = P[P.type == t]
    print(t, 'base->wk3 decreases %d/%d, Wilcoxon p=%.3f' % ((s.wk3 < s.base).sum(), len(s), wilcoxon(s.base, s.wk3).pvalue))
s = P[P.type == 'fading']
print('fading wk1->wk3 increases %d/%d, Wilcoxon p=%.3f' % ((s.wk3 > s.wk1).sum(), len(s), wilcoxon(s.wk1, s.wk3).pvalue))

rows = []
lab = P.type.values
for w in ['wk1', 'wk3']:
    x = P['chg_' + w].values
    for a, b in PAIRS:
        d, p = perm_p(x, lab, a, b)
        rows.append(dict(week=w, contrast=f'{a} - {b}', diff=d, p_perm=p,
                         cliffs_delta=cliffs_delta(x[lab == a], x[lab == b])))
R = pd.DataFrame(rows)
# leave one sustained responder out (week 3)
sus = P.index[P.type == 'sustained']
for b in ['fading', 'nonresponder']:
    loo = [P.drop(i).query("type=='sustained'").chg_wk3.mean() - P.query('type==@b').chg_wk3.mean() for i in sus]
    R.loc[(R.week == 'wk3') & (R.contrast == f'sustained - {b}'), 'loo_min'] = min(loo)
    R.loc[(R.week == 'wk3') & (R.contrast == f'sustained - {b}'), 'loo_max'] = max(loo)
# HC3 regression with the preintervention contribution as a covariate
X = P.reset_index().rename(columns={'base': 'pre'})
for ref in ['fading', 'nonresponder']:
    X['T'] = pd.Categorical(X.type, [ref] + [t for t in ['sustained', 'fading', 'nonresponder'] if t != ref])
    m = smf.ols('chg_wk3 ~ C(T) + pre', X).fit(cov_type='HC3')
    k = 'C(T)[T.sustained]'
    R.loc[(R.week == 'wk3') & (R.contrast == f'sustained - {ref}'), 'adj_diff'] = m.params[k]
    R.loc[(R.week == 'wk3') & (R.contrast == f'sustained - {ref}'), 'adj_p_hc3'] = m.pvalues[k]
R.to_csv('immersive_sum_tests.csv', index=False)
print(R.round(4).to_string(index=False))
