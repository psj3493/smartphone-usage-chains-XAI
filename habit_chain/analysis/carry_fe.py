"""Hourly fixed-effects model of immersive carry-over (Section 3.7.2, Section 4.5.3, Appendix C.3).

Linear probability model on valid hourly records: immersive use (SNS + content + games) in the hour (>= 5 min)
on immersive use in the preceding 4 hours (>= 5 min), its interaction with period (preintervention, week 3) and
response type. Participant x clock hour x period fixed effects are removed by demeaning; standard errors are
clustered by participant. Also reported: permutation p values for the between-type differences (type labels
reassigned across participants 5,000 times), leave-one-out over sustained responders, and the preceding 1-hour
and 1-min criteria.

Usage (inside a run directory): python carry_fe.py [--perms 5000]
Output: carry_fe.csv
"""
import argparse
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

p = argparse.ArgumentParser(); p.add_argument('--perms', type=int, default=5000); a = p.parse_args()
typ = pd.read_csv('inputs/response_types.csv', encoding='utf-8-sig').set_index('id').type
H = pd.read_csv('inputs/hourly_features.csv', encoding='utf-8-sig',
                usecols=['id', 'hour', 'day', 'hour_of_day', 'valid_day', 'use_SNS', 'use_CONTENT', 'use_GAME'])
H = H[H.id.isin(typ.index)].sort_values(['id', 'hour']).copy()
H['imm'] = H.use_SNS + H.use_CONTENT + H.use_GAME
TERMS = ['X', 'XW', 'Xs', 'XWs', 'Xf', 'XWf']   # X: prior use; W: week 3; s: sustained; f: transient (fading)


def records(L=4, thr=5, drop=None):
    h = H.copy(); g = h.groupby('id')
    h['prior'] = sum(g.imm.shift(k) for k in range(1, L + 1))
    h['prior_valid'] = sum(g.valid_day.shift(k).fillna(0) for k in range(1, L + 1)) == L
    h = h[(h.valid_day == 1) & h.prior_valid]
    h['period'] = np.where(h.day < 0, 'pre', np.where((h.day >= 14) & (h.day <= 20), 'w3', 'other'))
    h = h[h.period != 'other']
    if drop is not None: h = h[h.id != drop]
    h['X'] = (h.prior >= thr) * 1.; h['Y'] = (h.imm >= thr) * 1.; h['W'] = (h.period == 'w3') * 1.
    h['fe'] = h.id + '_' + h.hour_of_day.astype(str) + '_' + h.period
    return h


def design(h, T):
    s = (T == 'sustained') * 1.; f = (T == 'fading') * 1.
    return pd.DataFrame({'X': h.X, 'XW': h.X * h.W, 'Xs': h.X * s, 'XWs': h.X * h.W * s, 'Xf': h.X * f, 'XWf': h.X * h.W * f})


def fit(h):
    X = design(h, h.id.map(typ))
    dm = lambda c: c - c.groupby(h.fe).transform('mean')
    m = sm.OLS(dm(h.Y), X.apply(dm)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(h.id)[0]})
    b, V = m.params, m.cov_params()

    def lin(w):
        w = pd.Series(w).reindex(b.index).fillna(0); e = w @ b; se = np.sqrt(w @ V @ w)
        return e, se, 2 * norm.sf(abs(e / se))
    return {'pre, non-responder': lin({'X': 1}), 'pre, transient': lin({'X': 1, 'Xf': 1}), 'pre, sustained': lin({'X': 1, 'Xs': 1}),
            'change, non-responder': lin({'XW': 1}), 'change, transient': lin({'XW': 1, 'XWf': 1}),
            'change, sustained': lin({'XW': 1, 'XWs': 1}), 'sustained - non-responder': lin({'XWs': 1}),
            'sustained - transient': lin({'XWs': 1, 'XWf': -1})}, len(h)


rows = []
h = records()
est, n = fit(h)
print('valid hourly records:', n)
# permutation of type labels across participants (fast demeaned least squares)
fe = pd.factorize(h.fe)[0]; cnt = np.bincount(fe)
dm = lambda v: v - (np.bincount(fe, weights=v) / cnt)[fe]
Yd = dm(h.Y.values); Xv, Wv = h.X.values, h.W.values
uid = np.array(sorted(h.id.unique())); idx = pd.Series(range(len(uid)), index=uid)[h.id].values
lab = typ.reindex(uid).values


def coefs(l):
    T = l[idx]; s = (T == 'sustained') * 1.; f = (T == 'fading') * 1.
    M = np.column_stack([dm(Xv), dm(Xv * Wv), dm(Xv * s), dm(Xv * Wv * s), dm(Xv * f), dm(Xv * Wv * f)])
    b = np.linalg.lstsq(M, Yd, rcond=None)[0]
    return b[3], b[3] - b[5]


obs = coefs(lab); rng = np.random.default_rng(7)
P = np.array([coefs(rng.permutation(lab)) for _ in range(a.perms)])
perm_p = {'sustained - non-responder': (np.abs(P[:, 0]) >= abs(obs[0])).mean(),
          'sustained - transient': (np.abs(P[:, 1]) >= abs(obs[1])).mean()}
for k, (e, se, pv) in est.items():
    rows.append(dict(analysis='main (4 h, 5 min)', term=k, estimate=e, se=se, p=pv, p_perm=perm_p.get(k, np.nan)))
for name, kw in [('preceding 1 h', dict(L=1)), ('1-min criterion', dict(thr=1))]:
    e2, _ = fit(records(**kw))
    for k in ['change, sustained', 'sustained - non-responder', 'sustained - transient']:
        rows.append(dict(analysis=name, term=k, estimate=e2[k][0], se=e2[k][1], p=e2[k][2]))
for i in typ[typ == 'sustained'].index:
    e2, _ = fit(records(drop=i))
    for k in ['change, sustained', 'sustained - non-responder']:
        rows.append(dict(analysis=f'leave out {i}', term=k, estimate=e2[k][0], se=e2[k][1], p=e2[k][2]))
R = pd.DataFrame(rows); R.to_csv('carry_fe.csv', index=False)
print(R[~R.analysis.str.startswith('leave')].round(4).to_string(index=False))
L = R[R.analysis.str.startswith('leave')]
for k in ['change, sustained', 'sustained - non-responder']:
    s = L[L.term == k]
    print(f'leave-one-out {k}: {s.estimate.min():.3f} to {s.estimate.max():.3f}, p {s.p.min():.3f} to {s.p.max():.3f}')
