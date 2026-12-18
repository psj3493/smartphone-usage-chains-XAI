"""Test the response-type rule, the window builder, and the command-line runner on synthetic data."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'habit_chain'
GR = ['MSG', 'SNS', 'CONTENT', 'GAME', 'INFO', 'LIFE']

# Daily-use multipliers (preintervention = 1) that define each synthetic type.
PATTERNS = {'sustained': (0.6, 0.65), 'fading': (0.6, 0.95), 'nonresponder': (0.97, 1.0)}


def synthetic_hourly(path, per_type=3, seed=0):
    """Synthetic participants in the hourly_features.csv format: 14 preintervention and 21 intervention days."""
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for typ, (early, late) in PATTERNS.items():
        for _ in range(per_type):
            k += 1
            pid = f'p{k:03d}'
            start = pd.Timestamp('2026-01-01')
            for h in range(35 * 24):
                ts = start + pd.Timedelta(hours=h)
                day = h // 24 - 14
                f = 1.0 if day < 0 else (early if day <= 6 else (late if day >= 14 else (early + late) / 2))
                use = {g: max(0.0, rng.normal(4, 1)) * f for g in GR}
                r = {'id': pid, 'hour': ts, 'day': day, 'in_analysis': 1, 'valid_day': 1, 'observed': 1,
                     'use_total': sum(use.values()), 'app_sessions': rng.poisson(3), 'screen_sessions': rng.poisson(4),
                     'short_checks': rng.poisson(1), 'hour_sin': np.sin(2 * np.pi * ts.hour / 24),
                     'hour_cos': np.cos(2 * np.pi * ts.hour / 24), 'weekend': int(ts.weekday() >= 5),
                     'intervention': int(day >= 0)}
                r.update({f'use_{g}': v for g, v in use.items()})
                r.update({f'tr_{a}_{b}': rng.poisson(0.3) for a in GR for b in GR})
                rows.append(r)
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')


def run(script, cwd):
    subprocess.run([sys.executable, str(script)], cwd=cwd, check=True, capture_output=True, text=True)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_dir = Path(cls.tmp.name)
        (cls.run_dir / 'inputs').mkdir()
        synthetic_hourly(cls.run_dir / 'inputs' / 'hourly_features.csv')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_1_response_types(self):
        run(PKG / 'analysis' / 'resp_types.py', self.run_dir)
        t = pd.read_csv(self.run_dir / 'inputs' / 'response_types.csv', encoding='utf-8-sig', index_col=0)['type']
        expected = [typ for typ in PATTERNS for _ in range(3)]
        self.assertEqual(list(t.sort_index()), expected)

    def test_2_windows(self):
        run(PKG / 'core' / 'ds.py', self.run_dir)
        z = np.load(self.run_dir / 'windows_T24.npz', allow_pickle=True)
        self.assertEqual(z['X'].shape[1:], (24, 49))
        self.assertEqual(len(z['X']), 9 * (35 * 24 - 24))
        self.assertEqual(len(np.unique(z['id'])), 9)
        self.assertTrue(np.isfinite(z['X']).all())

    def test_3_config(self):
        c = json.loads((ROOT / 'config' / 'experiments.json').read_text())
        for f in c['config_files']:
            self.assertTrue((ROOT / 'config' / f).exists(), f)
        for folder, name, _ in c['analysis']:
            self.assertTrue((PKG / folder / f'{name}.py').exists(), name)
        for name, _ in c['figures']:
            self.assertTrue((PKG / 'figures' / f'{name}.py').exists(), name)

    def test_4_cli_help(self):
        r = subprocess.run([sys.executable, '-m', 'habit_chain', '--help'], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn('reproduce', r.stdout)


if __name__ == '__main__':
    unittest.main()
