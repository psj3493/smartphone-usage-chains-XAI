"""Tests of route-level SHAP importance by response type (Appendix D.6, Table D.5).

Reads route_shap.csv (route_shap.py). For each participant and period, route importance is the mean absolute
SHAP value of each of the 36 transition routes over the 20 windows, and direction is the signed mean. The
between-group sums of squares of the changes from the preintervention period in weeks 1-3 are added and tested
with 49,999 permutations of type labels (Benjamini-Hochberg across 36 routes; jointly across the 72 tests of
both measures; and with ranks). Pairwise differences in the week 3 change are tested with the same
permutations and corrected across 108 comparisons (36 routes x 3 pairs).

Usage (inside a run directory): python route_shap_tests.py [--perms 49999]
Outputs: route_shap_means.csv, route_shap_tests.csv, route_shap_pairs.csv
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

p = argparse.ArgumentParser(); p.add_argument('--perms', type=int, default=49999); a = p.parse_args()
TYPES = ['sustained', 'fading', 'nonresponder']
PER = ['base', 'wk1', 'wk2', 'wk3']
typ = pd.read_csv('inputs/response_types.csv', encoding='utf-8-sig', index_col=0).type
S = pd.read_csv('route_shap.csv')
R = [c for c in S.columns if c.startswith('tr_') and c != 'tr_total']
MEAS = {'importance': S.assign(**{r: S[r].abs() for r in R}).groupby(['id', 'period'])[R].mean(),
        'signed': S.groupby(['id', 'period'])[R].mean()}
ids = MEAS['importance'].index.get_level_values(0).unique()
lab = typ.reindex(ids).values
rng = np.random.default_rng(0)
PERMS = np.array([rng.permutation(len(ids)) for _ in range(a.perms)])


def ssb(M, l):
    O = np.stack([(l == t).astype(float) for t in TYPES]); n = O.sum(1, keepdims=True)
    return ((O @ M) ** 2 / n).sum(0) - M.sum(0) ** 2 / len(M)


means, tests, pairs = [], [], []
for name, X in MEAS.items():
    X = X.reindex(pd.MultiIndex.from_product([ids, PER]))
    g = X.groupby([X.index.get_level_values(1), typ.reindex(X.index.get_level_values(0)).values]).mean()
    g.index.names = ['period', 'type']; g.columns.name = 'route'; means.append(g.stack().rename('mean').reset_index().assign(measure=name))
    C = {w: (X.xs(w, level=1) - X.xs('base', level=1)).values for w in ['wk1', 'wk2', 'wk3']}
    for rank in [False, True]:
        CC = {w: np.apply_along_axis(rankdata, 0, c) if rank else c for w, c in C.items()}
        obs = sum(ssb(c, lab) for c in CC.values())
        cnt = np.zeros(len(R))
        for pi in PERMS:
            cnt += sum(ssb(c, lab[pi]) for c in CC.values()) >= obs - 1e-12
        pv = (cnt + 1) / (a.perms + 1)
        tests.append(pd.DataFrame({'measure': name, 'ranks': rank, 'route': R, 'p': pv, 'q_36': multipletests(pv, method='fdr_bh')[1]}))
    c3 = C['wk3']
    for t1, t2 in [('sustained', 'fading'), ('sustained', 'nonresponder'), ('fading', 'nonresponder')]:
        mask = np.isin(lab, [t1, t2]); cc, ll = c3[mask], lab[mask]
        d = cc[ll == t1].mean(0) - cc[ll == t2].mean(0)
        cnt = np.zeros(len(R))
        for _ in range(a.perms):
            lp = rng.permutation(ll)
            cnt += np.abs(cc[lp == t1].mean(0) - cc[lp == t2].mean(0)) >= np.abs(d) - 1e-12
        pairs.append(pd.DataFrame({'measure': name, 'contrast': f'{t1} - {t2}', 'route': R, 'diff_wk3': d, 'p': (cnt + 1) / (a.perms + 1)}))
T = pd.concat(tests); main = ~T.ranks
T.loc[main, 'q_72'] = multipletests(T.loc[main, 'p'], method='fdr_bh')[1]
Pp = pd.concat(pairs)
Pp['q_108'] = Pp.groupby('measure').p.transform(lambda s: multipletests(s, method='fdr_bh')[1])
M = pd.concat(means)
pc = M[M.measure == 'importance'].pivot_table(index=['route', 'type'], columns='period', values='mean')
pc['pct_wk3'] = 100 * (pc.wk3 - pc.base) / pc.base
M.to_csv('route_shap_means.csv', index=False); T.to_csv('route_shap_tests.csv', index=False); Pp.to_csv('route_shap_pairs.csv', index=False)
sig = T[main & (T.measure == 'importance') & (T.q_36 < .05)].route
print(T[main & (T.q_36 < .05)].round(4).to_string(index=False))
print(pc.loc[list(sig)].pct_wk3.unstack().round(1))
print(Pp[(Pp.measure == 'importance') & (Pp.contrast == 'sustained - fading') & Pp.route.isin(sig)].round(4).to_string(index=False))
