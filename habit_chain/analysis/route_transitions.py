"""Category-to-category transition routes by response type (Appendix D.6, Table D.4).

For each participant and period (preintervention, weeks 1-3) the transition counts of the 36 directional routes
on valid days are summed and expressed (a) per hour of app use, (b) per valid day and (c) as a share of all
transitions. For each route and indicator, the between-group sums of squares of the changes from the
preintervention period in weeks 1, 2 and 3 are added to form the test statistic; type labels are reassigned
49,999 times with each participant's three weeks kept together. P values are corrected (Benjamini-Hochberg)
across the 36 routes per indicator, jointly across the 108 tests, and the analysis is repeated with ranks.
Pairwise comparisons of the week 3 change use the difference in group means with the same permutations,
corrected across 108 comparisons (36 routes x 3 pairs) per indicator.

Usage (inside a run directory): python route_transitions.py [--perms 49999]
Outputs: route_means.csv, route_tests.csv, route_pairs.csv
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

p = argparse.ArgumentParser(); p.add_argument('--perms', type=int, default=49999); a = p.parse_args()
CAT = ['MSG', 'SNS', 'CONTENT', 'GAME', 'INFO', 'LIFE']
R = [f'tr_{o}_{d}' for o in CAT for d in CAT]
PER = ['pre', 'wk1', 'wk2', 'wk3']
TYPES = ['sustained', 'fading', 'nonresponder']
typ = pd.read_csv('inputs/response_types.csv', encoding='utf-8-sig', index_col=0).type
H = pd.read_csv('inputs/hourly_features.csv', encoding='utf-8-sig', usecols=['id', 'day', 'valid_day', 'use_total', 'tr_total'] + R)
H = H[H.id.isin(typ.index) & (H.valid_day == 1)].copy()
H['period'] = pd.cut(H.day, [-99, -1, 6, 13, 20], labels=PER)
S = H.groupby(['id', 'period'], observed=True)[R + ['use_total', 'tr_total']].sum()
S['days'] = H.groupby(['id', 'period'], observed=True).day.nunique()
IND = {'hour': S[R].div(S.use_total / 60, axis=0),
       'day': S[R].div(S.days, axis=0),
       'share': S[R].div(S.tr_total, axis=0)}
ids = S.index.get_level_values(0).unique()
lab = typ.reindex(ids).values
rng = np.random.default_rng(0)
PERMS = np.array([rng.permutation(len(ids)) for _ in range(a.perms)])


def onehot(l):
    return np.stack([(l == t).astype(float) for t in TYPES])


def ssb(M, l):
    """Between-group SS per column of M (participants x columns)."""
    O = onehot(l); n = O.sum(1, keepdims=True)
    return ((O @ M) ** 2 / n).sum(0) - M.sum(0) ** 2 / len(M)


means, tests, pairs = [], [], []
for name, X in IND.items():
    X = X.reindex(pd.MultiIndex.from_product([ids, PER]))
    m = X.groupby(level=1).apply(lambda d: d.groupby(lab).mean()).stack().rename('mean').reset_index()
    m.columns = ['period', 'type', 'route', 'mean']; m['indicator'] = name; means.append(m)
    C = {w: (X.xs(w, level=1) - X.xs('pre', level=1)).fillna(0).values for w in ['wk1', 'wk2', 'wk3']}
    for rank in [False, True]:
        CC = {w: np.apply_along_axis(rankdata, 0, c) if rank else c for w, c in C.items()}
        obs = sum(ssb(c, lab) for c in CC.values())
        cnt = np.zeros(len(R))
        for pi in PERMS:
            cnt += sum(ssb(c, lab[pi]) for c in CC.values()) >= obs - 1e-12
        pv = (cnt + 1) / (a.perms + 1)
        tests.append(pd.DataFrame({'indicator': name, 'ranks': rank, 'route': R, 'stat': obs, 'p': pv,
                                   'q_36': multipletests(pv, method='fdr_bh')[1]}))
    c3 = C['wk3']
    for t1, t2 in [('sustained', 'fading'), ('sustained', 'nonresponder'), ('fading', 'nonresponder')]:
        mask = np.isin(lab, [t1, t2]); cc, ll = c3[mask], lab[mask]
        d = cc[ll == t1].mean(0) - cc[ll == t2].mean(0)
        cnt = np.zeros(len(R))
        for _ in range(a.perms):
            lp = rng.permutation(ll)
            cnt += np.abs(cc[lp == t1].mean(0) - cc[lp == t2].mean(0)) >= np.abs(d) - 1e-12
        pairs.append(pd.DataFrame({'indicator': name, 'contrast': f'{t1} - {t2}', 'route': R, 'diff_wk3': d,
                                   'p': (cnt + 1) / (a.perms + 1)}))
T = pd.concat(tests)
main = ~T.ranks
T.loc[main, 'q_108'] = multipletests(T.loc[main, 'p'], method='fdr_bh')[1]
Pp = pd.concat(pairs)
Pp['q_108'] = Pp.groupby('indicator').p.transform(lambda s: multipletests(s, method='fdr_bh')[1])
pd.concat(means).to_csv('route_means.csv', index=False)
T.to_csv('route_tests.csv', index=False)
Pp.to_csv('route_pairs.csv', index=False)
print(T[main & (T.q_36 < .05)].round(4).to_string(index=False))
print(Pp[Pp.q_108 < .05].round(4).to_string(index=False))
