"""Omnibus tests of changes in SHAP contributions by response type (Appendix D.5, Table D.3).

1. Type x time interaction for each behavioral factor: participant means (20 windows each) at the four time
   points (preintervention, weeks 1-3), participant fixed effects, F test of the interaction (6 and 225 df),
   and a permutation p value that reassigns type labels across participants 10,000 times.
2. Curve test for Figure 8: the SNS, content and game contributions allocated to each of the 24 lags
   (each segment's SHAP value divided equally over its hours) are summed; the week 3 minus preintervention
   change vector of each participant is compared between types with a pseudo-F based on squared Euclidean
   distances (2 and 75 df) and 10,000 label permutations. The test is repeated after removing each
   participant's mean across lags.
Benjamini-Hochberg correction covers the five interaction tests and the curve test.

Usage (inside a run directory): python omnibus_tests.py
Output: omnibus_tests.csv
"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import f as fdist

warnings.filterwarnings('ignore')

GN = ['functional', 'sns', 'content', 'game', 'screen']
NPERM = 10000
rng = np.random.default_rng(0)
typ = pd.read_csv('inputs/response_types.csv', encoding='utf-8-sig', index_col=0).type
G = pd.concat([pd.read_csv('gs_tr_a.csv'), pd.read_csv('gs_tr_b.csv')])

# 1. interaction F tests
P = G.groupby(['id', 'period', 'win', 'group']).phi.sum().groupby(['id', 'period', 'group']).mean().reset_index()
P['type'] = P.id.map(typ)


def inter_F(d):
    full = smf.ols('phi ~ C(id) + C(period) + C(period):C(type)', d).fit()
    red = smf.ols('phi ~ C(id) + C(period)', d).fit()
    df1 = red.df_resid - full.df_resid
    F = ((red.ssr - full.ssr) / df1) / (full.ssr / full.df_resid)
    return F, df1, full.df_resid


def inter_F_fast(Y, lab):
    """Same F from a participant x time matrix Y (rows demeaned), for permutations."""
    Yd = Y - Y.mean(1, keepdims=True)
    Yt = Yd - Yd.mean(0, keepdims=True)
    ss_int = sum((lab == t).sum() * (Yt[lab == t].mean(0) ** 2).sum() for t in np.unique(lab))
    ss_res = sum(((Yd[lab == t] - Yd[lab == t].mean(0)) ** 2).sum() for t in np.unique(lab))
    k, n, T = len(np.unique(lab)), len(lab), Y.shape[1]
    df1, df2 = (k - 1) * (T - 1), (n - k) * (T - 1)
    return (ss_int / df1) / (ss_res / df2)


rows = []
for g in GN:
    d = P[P.group == g]
    F, df1, df2 = inter_F(d)
    Y = d.pivot(index='id', columns='period', values='phi')[['base', 'wk1', 'wk2', 'wk3']]
    lab = Y.index.map(typ).values
    Y = Y.values
    assert abs(inter_F_fast(Y, lab) - F) < 1e-6
    perm = np.array([inter_F_fast(Y, rng.permutation(lab)) for _ in range(NPERM)])
    rows.append(dict(outcome=g, statistic='interaction', F=F, df1=df1, df2=df2, p=fdist.sf(F, df1, df2),
                     p_perm=((perm >= F).sum() + 1) / (NPERM + 1)))

# 2. lag curve test
G = G[G.group.isin(['sns', 'content', 'game'])].copy()
G['len'] = G.t1 - G.t0
L = []
for lag in range(24):  # hour index 0..23 within the window; 23 = the hour just before the prediction
    inside = (G.t0 <= lag) & (G.t1 > lag)
    L.append(G[inside].assign(lag=lag, a=lambda x: x.phi / x.len)[['id', 'period', 'win', 'lag', 'a']])
L = pd.concat(L).groupby(['id', 'period', 'win', 'lag']).a.sum().groupby(['id', 'period', 'lag']).mean().unstack('lag').fillna(0)
D = (L.xs('wk3', level='period') - L.xs('base', level='period')).dropna()
lab = D.index.map(typ).values


def pseudo_F(X, lab):
    k, n = len(np.unique(lab)), len(lab)
    ssw = sum(((X[lab == t] - X[lab == t].mean(0)) ** 2).sum() for t in np.unique(lab))
    ssb = ((X - X.mean(0)) ** 2).sum() - ssw
    return (ssb / (k - 1)) / (ssw / (n - k))


for name, X in [('immersive, 24 lags', D.values), ('immersive, 24 lags (participant mean removed)', D.values - D.values.mean(1, keepdims=True))]:
    F = pseudo_F(X, lab)
    perm = np.array([pseudo_F(X, rng.permutation(lab)) for _ in range(NPERM)])
    p = ((perm >= F).sum() + 1) / (NPERM + 1)
    rows.append(dict(outcome=name, statistic='pseudo-F', F=F, df1=2, df2=len(lab) - 3, p=p, p_perm=p))
R = pd.DataFrame(rows)
main = R.index[:6]
R.loc[main, 'q_bh'] = multipletests(R.loc[main, 'p'], method='fdr_bh')[1]
R.to_csv('omnibus_tests.csv', index=False)
print(R.round(4).to_string(index=False))
