"""Indicator-level SHAP values for route-level importance (Appendix D.6, Table D.5).

Uses the same Transformer fold models and the same 6,240 prediction windows as explain.py; each window is
explained by the model from which its participant was held out. Each of the 45 behavioral indicators
(36 directional transition counts, 6 category usage times and 3 session/screen indicators) is one player
over the full 24-hour input. Starting from the training mean (0 after standardization) with the context
channels (hour, weekend, intervention) kept at their actual values, the indicators are restored one at a time
in 256 random orderings and their reverses (512 orderings); the prediction differences at each step are
averaged to estimate SHAP values in minutes of next-hour use.

Usage (inside a run directory): python route_shap.py [--orders 256] [--ids p001,p002] [--out route_shap.csv]
Output: one row per window with the 45 SHAP values (columns named after the input channels).
"""
import argparse
import time
import numpy as np
import pandas as pd
import torch
import sys
sys.path.insert(0, 'gsshap_repo')
from gsshap.models import build_sequence_model

torch.set_num_threads(2)
p = argparse.ArgumentParser()
p.add_argument('--orders', type=int, default=256); p.add_argument('--per', type=int, default=20)
p.add_argument('--ids', default='all'); p.add_argument('--limit', type=int, default=0)
p.add_argument('--out', default='route_shap.csv'); a = p.parse_args()
Z = np.load('windows_T24.npz', allow_pickle=True)
X, ids, days, hours = Z['X'], Z['id'], Z['day'], Z['hour']
cols = list(Z['feats']) if 'feats' in Z.files else [f'c{k}' for k in range(X.shape[2])]
NB, CTX = 45, list(range(45, 49))
period = np.select([days < 0, days <= 6, days <= 13], ['base', 'wk1', 'wk2'], 'wk3')
rng = np.random.default_rng(0); pick = []          # same window selection as explain.py
for pid in np.unique(ids):
    for per in ['base', 'wk1', 'wk2', 'wk3']:
        cand = np.where((ids == pid) & (period == per))[0]
        if len(cand): pick += list(rng.choice(cand, min(a.per, len(cand)), replace=False))
pick = np.array(sorted(pick))
if a.ids != 'all': pick = pick[np.isin(ids[pick], a.ids.split(','))]
if a.limit: pick = pick[:a.limit]
models = {}
for fi in range(5):
    c = torch.load(f'model_transformer_f{fi}.pt', weights_only=False)
    m = build_sequence_model('transformer', input_dim=c['D'], hidden_dim=c['hidden'], num_layers=1, output_dim=1, dropout=0.2, task='reg')
    m.load_state_dict(c['state']); m.eval(); models[fi] = (m, c['mu'], c['sd'], set(c['te'].tolist()))
fold_of = {i: fi for fi, (m, mu, sd, te) in models.items() for i in te}
ro = np.random.default_rng(1)
rows, t0 = [], time.time()
for n, i in enumerate(pick):
    m, mu, sd, _ = models[fold_of[i]]
    x = X[i].copy(); x[:, :NB] = np.nan_to_num((x[:, :NB] - mu) / sd, nan=0.0); x = x.astype(np.float32)
    orders = [ro.permutation(NB) for _ in range(a.orders)]; orders += [o[::-1] for o in orders]
    # coalition masks: for each ordering, steps 0..45 restore the first k indicators
    M = np.zeros((len(orders), NB + 1, NB), bool)
    for r, o in enumerate(orders):
        for k in range(1, NB + 1): M[r, k, o[:k]] = True
    Mf = M.reshape(-1, NB)
    xb = np.zeros((len(Mf),) + x.shape, np.float32); xb[:, :, CTX] = x[None, :, CTX]
    xb[:, :, :NB] = np.where(Mf[:, None, :], x[None, :, :NB], 0.0)
    with torch.no_grad():
        f = np.concatenate([(m(torch.from_numpy(xb[s:s + 4096])) * 60).numpy().ravel() for s in range(0, len(xb), 4096)])
    f = f.reshape(len(orders), NB + 1)
    phi = np.zeros(NB)
    for r, o in enumerate(orders): phi[o] += np.diff(f[r])
    phi /= len(orders)
    rows.append([ids[i], hours[i], int(days[i]), period[i], int(i)] + phi.tolist())
    if (n + 1) % 100 == 0: print(f'{n + 1}/{len(pick)} {time.time() - t0:.0f}s', flush=True)
pd.DataFrame(rows, columns=['id', 'hour', 'day', 'period', 'win'] + cols[:NB]).to_csv(a.out, index=False)
print('done', len(pick), f'{time.time() - t0:.0f}s ->', a.out)
