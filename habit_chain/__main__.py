"""Run preprocessing, model training, GS-SHAP explanations, analyses, figures, and tables from the command line.

python -m habit_chain preprocess --logs data/raw_logs.zip --survey data/survey_raw.csv \
    --presurvey data/presurvey.csv --out data/processed
python -m habit_chain reproduce --data data/processed --gsshap ../groupsegment-shap --out runs/full
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
CONFIG_DIR = ROOT / 'config'
CONFIG = json.loads((CONFIG_DIR / 'experiments.json').read_text())


def script(*parts):
    return str(PKG.joinpath(*parts))


def run(cmd, cwd, log=None):
    """Run one script in `cwd`; raise if it fails. Output goes to `log` (or the console)."""
    env = {**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'MPLBACKEND': 'Agg'}
    cmd = [sys.executable] + [str(c) for c in cmd]
    if log is None:
        subprocess.run(cmd, check=True, cwd=cwd, env=env)
        return
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'w') as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env)
    if r.returncode != 0:
        raise RuntimeError(f'failed ({r.returncode}): {" ".join(cmd)}  -> see {log}')


def step(name, cmd, cwd, logs, done):
    """Run a step once; a marker in `done` lets an interrupted run resume."""
    mark = Path(done) / name
    if mark.exists():
        print(f'  skip {name} (finished before)', flush=True)
        return
    t0 = time.time()
    run(cmd, cwd, Path(logs) / f'{name}.log')
    mark.touch()
    print(f'  done {name} ({time.time() - t0:.0f}s)', flush=True)


def link(target, name):
    """Point `name` at `target` (a symlink, or a copy where symlinks are not allowed)."""
    name, target = Path(name), Path(target).resolve()
    if name.is_symlink() or name.exists():
        if name.is_symlink() or name.is_file():
            name.unlink()
        else:
            shutil.rmtree(name)
    try:
        name.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        (shutil.copytree if target.is_dir() else shutil.copy)(target, name)


# Commands.
def cmd_preprocess(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    logs, done = out / '_logs', out / '_done'
    done.mkdir(exist_ok=True)
    if Path(a.logs).is_dir():
        link(a.logs, out / 'logs')
    elif not (out / 'logs').exists():
        with zipfile.ZipFile(a.logs) as z:
            z.extractall(out / 'logs_tmp')
        csvs = sorted((out / 'logs_tmp').rglob('*.csv'))
        (out / 'logs').mkdir()
        for f in csvs:
            shutil.move(str(f), out / 'logs' / f.name)
        shutil.rmtree(out / 'logs_tmp')
    link(a.survey, out / 'survey_raw.csv')
    link(a.presurvey, out / 'presurvey.csv')
    pre = lambda name: script('preprocessing', name)
    step('events', [pre('events.py')], out, logs, done)
    step('app_stats', [pre('app_stats.py')], out, logs, done)
    step('appmap', [pre('appmap.py')], out, logs, done)
    step('sessions', [pre('sessions.py')], out, logs, done)
    step('presurvey', [pre('presurvey.py'), 'presurvey.csv'], out, logs, done)
    step('score', [pre('score.py')], out, logs, done)
    step('careless', [pre('careless.py')], out, logs, done)
    step('participants', [pre('participants.py')], out, logs, done)
    step('hourly', [pre('hourly.py')], out, logs, done)
    print(f'processed data in {out}')


def setup_run(a):
    out = Path(a.out).resolve()
    (out / 'fig').mkdir(parents=True, exist_ok=True)
    (out / '_done').mkdir(exist_ok=True)
    link(a.data, out / 'inputs')
    link(a.gsshap, out / 'gsshap_repo')
    for f in CONFIG['config_files']:
        shutil.copy(CONFIG_DIR / f, out / f)
    return out


def stages_of(a):
    order = ['types', 'windows', 'train', 'tune', 'explain', 'validation', 'analysis', 'figures']
    if a.stages == 'all':
        return [s for s in order if s not in a.skip.split(',')]
    return [s for s in a.stages.split(',') if s]


def cmd_reproduce(a):
    out = setup_run(a)
    logs, done, C = out / 'logs', out / '_done', CONFIG
    st = stages_of(a)
    S = lambda *p: script(*p)
    if 'types' in st:
        print('[types] response types from daily use')
        step('resp_types', [S('analysis', 'resp_types.py')], out, logs, done)
    if 'windows' in st:
        print('[windows] 24-hour input windows')
        step('windows', [S('core', 'ds.py')], out, logs, done)
        if C['recompute_hsic_groups']:
            step('hsic_groups', [S('core', 'hsic_groups.py')], out, logs, done)
    if 'train' in st:
        print('[train] person-level 5-fold models')
        jobs = [(f'train_{b}', [S('training', 'train.py'), '--backbone', b, '--epochs', C['epochs'], '--hidden', C['hidden']])
                for b in C['backbones']]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for f in [ex.submit(step, n, c, out, logs, done) for n, c in jobs]:
                f.result()
    if 'tune' in st:
        print('[tune] nested cross-validation of hyperparameters (Appendix B.1)')
        step('tune_transformer', [S('training', 'tune.py'), '--backbone', 'transformer'], out, logs, done)
    if 'explain' in st:
        print('[explain] out-of-sample GS-SHAP (6,240 windows; long)')
        ids = sorted(np.unique(np.load(out / 'windows_T24.npz', allow_pickle=True)['id']))
        half = len(ids) // 2
        base = [S('explain', 'explain.py'), '--per', C['windows_per_period'], '--perms', C['permutations']]
        jobs = [('explain_tr_a', base + ['--backbone', 'transformer', '--ids', ','.join(ids[:half]), '--out', 'gs_tr_a.csv']),
                ('explain_tr_b', base + ['--backbone', 'transformer', '--ids', ','.join(ids[half:]), '--out', 'gs_tr_b.csv']),
                ('explain_bilstm', base + ['--backbone', 'bilstm', '--out', 'gs_bilstm.csv'])]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for f in [ex.submit(step, n, c, out, logs, done) for n, c in jobs]:
                f.result()
    if 'validation' in st:
        print('[validation] faithfulness and segmentation sensitivity (Appendix B.2, C.1)')
        step('faith', [S('explain', 'faith.py')], out, logs, done)
        base = [S('explain', 'explain_s.py'), '--wins', 'sens_wins.npy', '--perms', C['permutations']]
        jobs = [(f'sens_{k}', base + v + ['--out', f'sens_{k}.csv']) for k, v in C['sensitivity'].items()]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for f in [ex.submit(step, n, c, out, logs, done) for n, c in jobs]:
                f.result()
    if 'analysis' in st:
        print('[analysis] tests and tables')
        for folder, name, args in C['analysis']:
            step('_'.join([name] + args), [S(folder, f'{name}.py')] + args, out, logs, done)
    if 'figures' in st:
        print('[figures]')
        for name, args in C['figures']:
            step(f'fig_{name}' + ('_' + '_'.join(args) if args else ''), [S('figures', f'{name}.py')] + args, out, logs, done)
    check(out)
    print(f'outputs in {out}')


def check(out):
    """Compare a few key numbers with the values reported in the manuscript."""
    ref = json.loads((CONFIG_DIR / 'reference_results.json').read_text())
    res = {}
    f = out / 'inputs' / 'response_types.csv'
    if f.exists():
        got = pd.read_csv(f, encoding='utf-8-sig', index_col=0)['type'].value_counts().to_dict()
        res['response_type_counts'] = {'expected': ref['response_type_counts'], 'got': got,
                                       'match': got == ref['response_type_counts']}
    f = out / 'type_tests_tr.csv'
    if f.exists():
        t = pd.read_csv(f)
        row = t[(t.scope == 'all hours') & (t.test == 'baseline') & (t.group == 'game') & (t.contrast == 'sustained - fading')]
        if len(row):
            got = round(float(row.diff_min.iloc[0]), 2)
            exp = ref['game_chain_sustained_minus_transient_pre']
            res['game_chain_sustained_minus_transient_pre'] = {'expected': exp, 'got': got, 'match': abs(got - exp) < 0.05}
    (out / 'reproduction_check.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for k, v in res.items():
        print(f'  check {k}: {"OK" if v["match"] else "DIFFERENT"} (expected {v["expected"]}, got {v["got"]})')


def main():
    p = argparse.ArgumentParser(prog='python -m habit_chain', description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('preprocess', help='raw logs and surveys -> hourly features')
    q.add_argument('--logs', required=True, help='ZIP file (or folder) with one CSV per participant')
    q.add_argument('--survey', required=True, help='pre-survey export with SAS and SRHI items')
    q.add_argument('--presurvey', required=True, help='pre-survey demographics (id, sex, age, job, consent, q1-q9, src)')
    q.add_argument('--out', default='data/processed')
    q.set_defaults(f=cmd_preprocess)
    r = sub.add_parser('reproduce', help='train, explain, analyse, and draw figures')
    r.add_argument('--data', default='data/processed', help='output folder of `preprocess`')
    r.add_argument('--gsshap', required=True, help='clone of https://github.com/jirungx/groupsegment-shap')
    r.add_argument('--out', default='runs/full')
    r.add_argument('--stages', default='all', help='comma list of: types,windows,train,tune,explain,validation,analysis,figures')
    r.add_argument('--skip', default='', help='stages to skip when --stages all')
    r.add_argument('--workers', type=int, default=2)
    r.set_defaults(f=cmd_reproduce)
    a = p.parse_args()
    a.f(a)


if __name__ == '__main__':
    main()
