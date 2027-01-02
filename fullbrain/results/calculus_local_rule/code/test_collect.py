#!/usr/bin/env python3
"""Synthetic statistical/provenance checks. All fixture writes stay under codex/."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import stats

import collect as c


def write_run(root, name='A_s0', seed=0, splits=None, final=True, tasks=None):
    (root / 'out').mkdir(parents=True, exist_ok=True)
    vals = splits or {s: [.5, .6, .7, .8] for s in c.SPLITS}
    obj = {'name': name, 'args': {'seed': seed, 'final': final},
           'tasks': list(c.HEADS if tasks is None else tasks),
           'final_eval': {s: {'acc': list(v), 'mean': float(np.mean(v))} for s, v in vals.items()}}
    path = root / 'out' / f'{name}.json'
    path.write_text(json.dumps(obj))
    return path


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='test_collect_', dir=c.HERE)
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_sample_sd_and_one_seed(self):
        s = c.sample_summary([.1, .2, .3])
        self.assertEqual(s['n'], 3)
        self.assertAlmostEqual(s['sd'], .1)
        self.assertIsNone(c.sample_summary([.5])['sd'])
        self.assertIsNone(c.sample_summary([])['mean'])

    def test_ood_averaged_within_seed_before_sd(self):
        runs = []
        for seed, values in enumerate([[.2, .8, .5], [.8, .2, .5]]):
            path = write_run(self.root, f'A_s{seed}', seed,
                             {s: [v]*4 for s, v in zip(c.OOD, values)})
            runs.append(c.read_run(path))
        sample = c.metric_sample(runs, 'ood_mean')
        np.testing.assert_allclose(sample, [.5, .5])
        self.assertEqual(c.sample_summary(sample)['sd'], 0)

    def test_ood_requires_all_three_splits(self):
        path = write_run(self.root, splits={'family': [.5]*4, 'parameter': [.7]*4})
        self.assertIsNone(c.metric_value(c.read_run(path), 'ood_mean'))

    def test_welch_matches_scipy_and_independent_ci(self):
        x, y = [.2, .3, .5, .6], [.1, .2, .3]
        result = c.welch(x, y)
        reference = stats.ttest_ind(x, y, equal_var=False)
        self.assertAlmostEqual(result['p'], float(reference.pvalue), places=13)
        self.assertAlmostEqual(result['t'], float(reference.statistic), places=13)
        ci = reference.confidence_interval(confidence_level=.95)
        np.testing.assert_allclose(result['ci95'], [ci.low, ci.high], rtol=1e-12)
        self.assertAlmostEqual(result['difference'], np.mean(x)-np.mean(y))

    def test_welch_insufficient_and_degenerate(self):
        self.assertEqual(c.welch([.5], [.2, .3])['status'], 'insufficient_seeds')
        self.assertIsNone(c.welch([], [.2, .3])['difference'])
        result = c.welch([.5, .5], [.2, .2])
        self.assertEqual(result['status'], 'zero_variance_in_both_arms')
        self.assertIsNone(result['p'])
        self.assertEqual(c.welch([.1]*3, [.2]*5)['status'], 'zero_variance_in_both_arms')
        self.assertEqual(c.sample_summary([.1]*3)['sd'], 0)
        self.assertEqual(c.welch([.5, .5], [.2, .3])['status'], 'ok')

    def test_seed_aliases_and_selection_only(self):
        path = write_run(self.root, 'F1_dcode_s2', 2)
        r = c.read_run(path, 'A_full', 2)
        self.assertEqual((r.arm, r.seed), ('A_full', 2))
        path = write_run(self.root, 'sel_eta4000', 0, {'val': [.5]*4}, False)
        r = c.read_run(path)
        self.assertFalse(r.final)
        self.assertEqual(r.arm, 'sel_eta4000')
        self.assertIsNone(c.metric_value(r, 'iid'))

    def test_reject_ambiguous_seed_task_mean_and_nonfinite(self):
        p = write_run(self.root, 'A_s0', 1)
        with self.assertRaisesRegex(ValueError, 'seed disagrees'):
            c.read_run(p)
        p = write_run(self.root, tasks=list(reversed(c.HEADS)))
        with self.assertRaisesRegex(ValueError, 'task order'):
            c.read_run(p)
        p = write_run(self.root)
        obj = json.loads(p.read_text())
        obj['final_eval']['val']['mean'] = 0
        p.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError, 'stored mean'):
            c.read_run(p)
        p = write_run(self.root)
        obj = json.loads(p.read_text())
        obj['final_eval']['val']['acc'][0] = float('nan')
        p.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError, 'finite proportions'):
            c.read_run(p)

    def test_duplicate_arm_seed_rejected(self):
        current, extra = self.root / 'current', self.root / 'extra'
        write_run(current, 'A_full_s0', 0)
        for s in range(3):
            write_run(extra, f'F1_dcode_s{s}', s)
        write_run(extra, 'F2_mbonly_dcode_s0', 0)
        with self.assertRaisesRegex(ValueError, 'duplicate arm/seed'):
            c.collect_runs(current, extra)

    def test_malformed_input_reported_not_silently_dropped(self):
        write_run(self.root)
        (self.root/'out/unfinished.json').write_text('{')
        runs, notices, skipped = c.collect_runs(self.root, include_extra=False)
        self.assertEqual(len(runs), 1)
        self.assertEqual(len(skipped), 1)
        self.assertIn('unfinished.json', notices[0])

    def test_head_specific_unlabelled_mask(self):
        y = np.array([[0, -1, 2, 1], [1, 1, -1, 0], [-1, -1, -1, -1]])
        p = np.array([[0, 0, 1, 1], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.int8)
        rows = c.family_scores(p, y, ['a', 'a', 'b'])
        a = {r['head']: r for r in rows if r['family']=='a'}
        self.assertEqual(a[c.HEADS[0]]['accuracy'], .5)
        self.assertEqual(a[c.HEADS[1]]['n_labelled'], 1)
        self.assertEqual(a[c.HEADS[1]]['accuracy'], 1)
        self.assertEqual(a[c.HEADS[2]]['accuracy'], 0)
        self.assertTrue(all(r['accuracy'] is None for r in rows if r['family']=='b'))

    def make_prediction_fixture(self):
        data = self.root / 'dataset'
        data.mkdir()
        y = np.array([[2, 2, 2, 2], [0, 1, 2, 0], [1, -1, 0, 2]], dtype=np.int64)
        p = np.array([[0, 1, 2, 0], [0, 2, 0, 2]], dtype=np.int8)
        np.savez(data/'dataset.npz', targets=y)
        (data/'dataset.json').write_text(json.dumps({'tasks': c.HEADS,
            'ranges': {'family': [1, 3]}, 'metadata': [['wrong_offset'], ['a'], ['b']]}))
        path = write_run(self.root, splits={'family': [.5, 1, 1, 1]})
        (self.root/'ckpt').mkdir()
        np.savez(self.root/'ckpt/A_s0.npz', pred_family=p)
        return c.read_run(path), data

    def test_global_offset_join_and_saved_accuracy_verification(self):
        run, data = self.make_prediction_fixture()
        rows, cov, notices = c.collect_families([run], data)
        self.assertEqual(notices, [])
        self.assertEqual(cov[0]['status'], 'verified')
        self.assertEqual({r['family'] for r in rows}, {'a', 'b'})
        self.assertEqual(len(rows), 8)

    def test_stale_predictions_rejected(self):
        run, data = self.make_prediction_fixture()
        np.savez(run.ckpt, pred_family=np.zeros((2,4), dtype=np.int8))
        rows, cov, notices = c.collect_families([run], data)
        self.assertEqual(rows, [])
        self.assertEqual(cov[0]['status'], 'invalid_predictions')
        self.assertIn('disagree', notices[0])

    def test_missing_and_corrupt_checkpoints_reported(self):
        run, data = self.make_prediction_fixture()
        np.savez(run.ckpt, w=np.zeros(1))
        self.assertEqual(c.collect_families([run], data)[1][0]['status'], 'missing_prediction_array')
        run.ckpt.write_bytes(b'not a zip')
        self.assertEqual(c.collect_families([run], data)[1][0]['status'], 'unreadable_checkpoint')
        run.ckpt.unlink()
        self.assertEqual(c.collect_families([run], data)[1][0]['status'], 'missing_checkpoint')

    def test_output_paths_confined(self):
        self.assertEqual(c.confined_output(self.root/'ok.md'), self.root/'ok.md')
        with self.assertRaises(argparse.ArgumentTypeError):
            c.confined_output(c.WS/'out/forbidden.md')
        link = self.root/'external'
        link.symlink_to(c.WS/'out', target_is_directory=True)
        with self.assertRaises(argparse.ArgumentTypeError):
            c.confined_output(link/'forbidden.md')

    def test_end_to_end_cli_report_and_machine_json(self):
        run, data = self.make_prediction_fixture()
        md, js = self.root/'tables.md', self.root/'summary.json'
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = c.main(['--workspace', str(self.root), '--dataset', str(data), '--no-extra',
                         '--output', str(md), '--json-output', str(js), '--pair', 'A:absent', '--quiet'])
        self.assertEqual(rc, 0)
        obj = json.loads(js.read_text())
        self.assertEqual(obj['arms']['A']['all_heads']['family']['n'], 1)
        self.assertEqual(len(obj['family_runs']), 8)
        self.assertIn('absent arm', '\n'.join(obj['notices']))
        self.assertIn('insufficient_seeds', md.read_text())


if __name__ == '__main__':
    unittest.main(verbosity=2)
