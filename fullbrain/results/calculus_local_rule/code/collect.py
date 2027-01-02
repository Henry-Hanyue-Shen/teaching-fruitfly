#!/usr/bin/env python3
"""Aggregate existing results only. CPU, stdlib + NumPy/SciPy; never runs a model.

Examples:
  python3 workers/codex/collect.py --pair A_full:A_nobrain --pair B_full:B_nobrain
  python3 workers/codex/collect.py --no-family

Sealed predictions are used solely for the explicitly requested retrospective
family report, never to select a run, hyperparameter, checkpoint, or intervention.
All writes, including custom output paths, are confined to this script's directory.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
WS = HERE.parent.parent
EXTRA = Path('/tmp/hshen14_fly_calculus_extra_20270101')
DATA = Path('/tmp/hshen14_fruitfly_fullbrain_20261231/phase2_p1_hl/out/calc_dataset')
HEADS = ('derivative_sign', 'monotonicity', 'extrema_0_1_2plus', 'concavity_sign')
SPLITS = ('val', 'valood', 'iid', 'family', 'parameter', 'composition')
OOD = ('family', 'parameter', 'composition')
METRICS = SPLITS + ('ood_mean',)
SEED_RE = re.compile(r'^(.*)_s(\d+)$')


@dataclass
class Run:
    name: str
    arm: str
    seed: int
    path: Path
    ckpt: Path
    acc: dict
    args: dict
    final: bool
    sha256: str


def sample_summary(values):
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return {'n': 0, 'mean': None, 'sd': None}
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError('summary requires a finite one-dimensional sample')
    constant = bool(np.all(a == a[0]))
    return {'n': len(a), 'mean': float(a[0] if constant else a.mean()),
            'sd': (0.0 if constant else float(a.std(ddof=1))) if len(a) > 1 else None}


def welch(left, right):
    """Unpaired seed-level Welch test, with Welch-Satterthwaite t confidence interval."""
    x, y = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Welch samples must be finite')
    out = {'n_left': len(x), 'n_right': len(y), 'difference': None,
           'ci95': None, 't': None, 'df': None, 'p': None, 'status': 'insufficient_seeds'}
    if len(x) and len(y):
        out['difference'] = float(x.mean() - y.mean())
    if min(len(x), len(y)) < 2:
        return out
    # Repeated non-binary floats can have tiny numerical variance around their
    # rounded mean; a truly constant sample has exactly zero variance.
    vx = 0.0 if np.all(x == x[0]) else x.var(ddof=1) / len(x)
    vy = 0.0 if np.all(y == y[0]) else y.var(ddof=1) / len(y)
    if vx + vy == 0:
        out['status'] = 'zero_variance_in_both_arms'
        return out
    se = float(np.sqrt(vx + vy))
    df = float((vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)))
    delta = out['difference']
    halfwidth = float(stats.t.ppf(0.975, df) * se)
    t_value = float(delta / se)
    p_value = float(2 * stats.t.sf(abs(t_value), df))
    out.update(ci95=[delta - halfwidth, delta + halfwidth], t=t_value,
               df=df, p=p_value, status='ok')
    return out


def read_run(path, arm_override=None, seed_override=None):
    before = path.stat()
    payload = path.read_bytes()
    after = path.stat()
    if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
        raise ValueError('file changed while being read; rerun collector')
    obj = json.loads(payload)
    if not isinstance(obj, dict) or not isinstance(obj.get('final_eval'), dict):
        raise ValueError('unsupported JSON schema: expected final_eval mapping')
    name = obj.get('name', path.stem)
    if not isinstance(name, str) or name != path.stem:
        raise ValueError('result name differs from filename; checkpoint identity is ambiguous')
    args = obj.get('args', {})
    if not isinstance(args, dict):
        raise ValueError('args must be a mapping')
    if tuple(obj.get('tasks', HEADS)) != HEADS:
        raise ValueError('task order is not the canonical four heads')
    match = SEED_RE.fullmatch(name)
    suffix_seed = int(match.group(2)) if match else None
    raw_seed = args.get('seed', suffix_seed)
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
        raise ValueError('missing or invalid nonnegative integer seed')
    if suffix_seed is not None and suffix_seed != raw_seed:
        raise ValueError('filename seed disagrees with args.seed')
    if seed_override is not None and seed_override != raw_seed:
        raise ValueError('reused-final seed disagrees with expected seed')
    arm = arm_override or (match.group(1) if match else name)
    acc = {}
    for split in SPLITS:
        if split not in obj['final_eval']:
            continue
        entry = obj['final_eval'][split]
        if not isinstance(entry, dict):
            raise ValueError(f'{split}: expected acc mapping')
        values = np.asarray(entry.get('acc'), dtype=float)
        if values.shape != (4,) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError(f'{split}: acc must be four finite proportions in [0, 1]')
        if 'mean' in entry and not np.isclose(entry['mean'], values.mean(), atol=1e-7, rtol=0):
            raise ValueError(f'{split}: stored mean disagrees with equal-weight mean of four heads')
        acc[split] = values
    if not acc:
        raise ValueError('no usable final_eval splits')
    has_sealed = any(s in acc for s in ('iid',) + OOD)
    final_flag = args.get('final', has_sealed)
    if not isinstance(final_flag, bool):
        raise ValueError('args.final must be boolean')
    if has_sealed and not final_flag:
        raise ValueError('sealed scores present but args.final is false')
    return Run(name, arm, raw_seed, path, path.parent.parent / 'ckpt' / f'{name}.npz',
               acc, args, final_flag, hashlib.sha256(payload).hexdigest())


def collect_runs(workspace=WS, extra=EXTRA, include_extra=True):
    sources = [(p, None, None) for p in sorted((workspace / 'out').glob('*.json'))]
    if include_extra:
        sources += [(extra / 'out' / f'F1_dcode_s{s}.json', 'A_full', s) for s in range(3)]
        sources += [(extra / 'out' / 'F2_mbonly_dcode_s0.json', 'A_mb', 0)]
    runs, notices, skipped = [], [], []
    seen = {}
    for path, arm, seed in sources:
        try:
            run = read_run(path, arm, seed)
        except (OSError, ValueError, TypeError) as exc:
            msg = f'{path}: {exc}'
            notices.append(msg)
            skipped.append({'path': str(path), 'reason': str(exc)})
            continue
        key = (run.arm, run.seed)
        if key in seen:
            raise ValueError(f'duplicate arm/seed {key}: {seen[key]} and {path}; refusing pseudoreplication')
        seen[key] = path
        runs.append(run)
        missing = [s for s in SPLITS if s not in run.acc]
        if run.final and missing:
            notices.append(f'{run.name}: final run is missing splits {missing}; metric-specific n is reported')
    return runs, notices, skipped


def metric_value(run, metric, head=None):
    names = OOD if metric == 'ood_mean' else (metric,)
    if any(s not in run.acc for s in names):
        return None
    a = np.stack([run.acc[s] for s in names])
    return float(a.mean() if head is None else a[:, head].mean())


def metric_sample(runs, metric, head=None):
    return [v for run in runs if (v := metric_value(run, metric, head)) is not None]


def family_scores(predictions, targets, families):
    """Pure reporting helper: mask -1 separately for every family and every head."""
    pred = np.asarray(predictions)
    y = np.asarray(targets)
    family = np.asarray(families, dtype=str)
    if pred.shape != y.shape or pred.ndim != 2 or pred.shape[1] != 4 or len(family) != len(y):
        raise ValueError('predictions, labels and metadata rows are not aligned')
    if not np.issubdtype(pred.dtype, np.integer) or np.any((pred < 0) | (pred > 2)):
        raise ValueError('predictions must be integer class ids 0..2')
    if not np.issubdtype(y.dtype, np.integer) or np.any((y < -1) | (y > 2)):
        raise ValueError('targets must be integer labels -1..2')
    rows = []
    for fam in sorted(set(family.tolist())):
        for h, head in enumerate(HEADS):
            mask = (family == fam) & (y[:, h] >= 0)
            count = int(mask.sum())
            correct = int(np.count_nonzero(pred[mask, h] == y[mask, h]))
            rows.append({'family': fam, 'head': head, 'n_labelled': count,
                         'correct': correct, 'accuracy': correct / count if count else None})
    return rows


def collect_families(runs, data=DATA):
    info = json.loads((data / 'dataset.json').read_text())
    if tuple(info.get('tasks', HEADS)[:4]) != HEADS:
        raise ValueError('dataset target columns 0..3 are not the expected heads')
    with np.load(data / 'dataset.npz', allow_pickle=False) as z:
        targets = z['targets'][:, :4]
    metadata = info['metadata']
    if len(metadata) != len(targets):
        raise ValueError('dataset metadata/target lengths differ')
    rows, coverage, notices = [], [], []
    for run in runs:
        if not run.final:
            continue
        eligible = [s for s in ('family', 'composition') if s in run.acc]
        if not eligible:
            continue
        if not run.ckpt.exists():
            coverage.extend({'run': run.name, 'arm': run.arm, 'seed': run.seed, 'split': s,
                             'status': 'missing_checkpoint', 'rows': 0} for s in eligible)
            continue
        try:
            with np.load(run.ckpt, allow_pickle=False) as z:
                for split in eligible:
                    cov = {'run': run.name, 'arm': run.arm, 'seed': run.seed, 'split': split, 'rows': 0}
                    coverage.append(cov)
                    key = f'pred_{split}'
                    if key not in z.files:
                        cov['status'] = 'missing_prediction_array'
                        continue
                    try:
                        start, stop = info['ranges'][split]
                        if not (0 <= start < stop <= len(targets)):
                            raise ValueError('invalid dataset split range')
                        pred, y = z[key], targets[start:stop]
                        fam = [m[0] for m in metadata[start:stop]]
                        detail = family_scores(pred, y, fam)
                        recomputed = np.array([np.mean(pred[y[:, h] >= 0, h] == y[y[:, h] >= 0, h]) for h in range(4)])
                        if not np.allclose(recomputed, run.acc[split], atol=1e-6, rtol=0):
                            raise ValueError('saved predictions disagree with final_eval.acc; stale or misaligned checkpoint')
                        rows.extend(dict(run=run.name, arm=run.arm, seed=run.seed, split=split, **r) for r in detail)
                        cov.update(status='verified', rows=len(pred), max_acc_error=float(np.max(np.abs(recomputed - run.acc[split]))))
                    except (ValueError, KeyError, IndexError, TypeError) as exc:
                        cov['status'] = 'invalid_predictions'
                        notices.append(f'{run.name} {split}: {exc}; omitted from family tables')
        except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
            notices.append(f'{run.ckpt}: {exc}; checkpoint unavailable')
            for cov in coverage:
                if cov['run'] == run.name and cov['arm'] == run.arm and 'status' not in cov:
                    cov['status'] = 'unreadable_checkpoint'
            covered = {c['split'] for c in coverage if c['run'] == run.name and c['arm'] == run.arm}
            coverage.extend({'run': run.name, 'arm': run.arm, 'seed': run.seed, 'split': s,
                             'status': 'unreadable_checkpoint', 'rows': 0} for s in eligible if s not in covered)
    return rows, coverage, notices


def markdown_table(headers, rows):
    def clean(x):
        return str(x).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(map(clean, headers)) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |'] +
                     ['| ' + ' | '.join(map(clean, r)) + ' |' for r in rows])


def fmt_summary(s):
    if not s['n']:
        return '— (n=0)'
    sd = f"{100 * s['sd']:.2f}" if s['sd'] is not None else 'NA'
    return f"{100 * s['mean']:.2f} ± {sd} (n={s['n']})"


def display_float(value, scale=1, digits=3):
    return 'NA' if value is None else f'{value * scale:.{digits}f}'


def make_report(runs, pairs, family_rows, coverage, notices, skipped, generated_at, family_enabled=True):
    arms = defaultdict(list)
    for run in runs:
        arms[run.arm].append(run)
    for rs in arms.values():
        rs.sort(key=lambda r: r.seed)
    summaries = {}
    for arm, rs in sorted(arms.items()):
        summaries[arm] = {label: {m: sample_summary(metric_sample(rs, m, h)) for m in METRICS}
                          for label, h in [('all_heads', None)] + list(zip(HEADS, range(4)))}
        for arg in ('prog', 'variant', 'eta', 'epochs', 'expr', 'norm', 'diet', 'p2', 'qprog', 'pool', 'bs', 'S', 'R', 'init'):
            values = {json.dumps(r.args.get(arg, 'base' if arg == 'diet' else None), sort_keys=True) for r in rs}
            if len(values) > 1:
                notices.append(f'{arm}: heterogeneous {arg} across seeds: {sorted(values)}; prefix grouping retained')
        if len({r.final for r in rs}) > 1:
            notices.append(f'{arm}: mixes final and selection-only runs; see metric-specific n')
    lines = ['# Existing-run aggregation', '', f'UTC snapshot: {generated_at}.', '',
             'CPU reporting only; no model, fitting, checkpoint selection or new inference was run. '
             'Sealed outcomes and family breakdowns below are descriptive final-run reporting, not selection data.', '',
             'Accuracy is percent. Each run gives the unweighted mean of the four heads. '
             'OOD is computed within each seed as mean(family, parameter, composition), then summarized across seeds. '
             'SD is the sample SD (ddof=1); n=1 has undefined SD, shown as NA. '
             'Every cell reports its own seed count; missing data are never zero-filled.', '',
             'Extra-sprint F1_dcode_s0–2 are relabelled A_full; F2_mbonly_dcode_s0 is A_mb. '
             'Other arms are the filename prefix after stripping a trailing _s<seed>. '
             'No seed or final run is selected by its accuracy.', '', '## Final-run arms', '']
    final_arms = [a for a, rs in sorted(arms.items()) if any(r.final for r in rs)]
    selection_arms = [a for a, rs in sorted(arms.items()) if not any(r.final for r in rs)]
    def arm_table(names, label='all_heads'):
        return markdown_table(['Arm', 'Seeds'] + list(METRICS),
                              [[a, ','.join(str(r.seed) for r in arms[a])] +
                               [fmt_summary(summaries[a][label][m]) for m in METRICS] for a in names])
    lines += [arm_table(final_arms), '', '## Per-head final-run results', '']
    for head in HEADS:
        lines += [f'### {head}', '', arm_table(final_arms, head), '']
    if selection_arms:
        lines += ['## Selection-only arms (val/valood; no sealed results)', '', arm_table(selection_arms), '']
        for head in HEADS:
            lines += [f'### Selection-only: {head}', '', arm_table(selection_arms, head), '']
    pair_results = []
    lines += ['## Requested Welch comparisons', '',
              'Differences and confidence limits are percentage points, left minus right. '
              'Two-sided Welch tests treat seeds as the sampling units; heads and splits are not replicates. '
              '95% intervals use Welch–Satterthwaite degrees of freedom. '
              'Tests are unpaired as requested, despite shared seed numbers/decoder seeds; p-values are unadjusted. '
              'Fewer than two seeds in either arm, or zero variance in both, makes inference unavailable. '
              'The table alone does not apply the full preregistered decision rule.', '']
    for left, right in pairs:
        if left not in arms or right not in arms:
            notices.append(f'requested pair {left}:{right}: absent arm; available n is reported')
        rs = []
        for label, h in [('all_heads', None)] + list(zip(HEADS, range(4))):
            for metric in METRICS:
                result = welch(metric_sample(arms.get(left, []), metric, h), metric_sample(arms.get(right, []), metric, h))
                pair_results.append(dict(left=left, right=right, head=label, metric=metric, **result))
                ci = result['ci95']
                rs.append([label, metric, f"{result['n_left']}/{result['n_right']}",
                           display_float(result['difference'], 100),
                           f'[{ci[0]*100:.3f}, {ci[1]*100:.3f}]' if ci else 'NA',
                           display_float(result['t']), display_float(result['df']),
                           f"{result['p']:.6g}" if result['p'] is not None else 'NA', result['status']])
        lines += [f'### {left} − {right}', '', markdown_table(
            ['Head', 'Metric', 'n L/R', 'Δ pp', '95% CI pp', 't', 'df', 'p', 'Status'], rs), '']
    if not pairs:
        lines += ['No pairs requested. Use `--pair A_full:A_nobrain` (repeatable).', '']
    family_summary = []
    lines += ['## Retrospective family breakdown from saved final predictions', '',
              'Join: global row = dataset.json ranges[split][0] + prediction row; family = metadata[global row][0]. '
              'Labels are dataset.npz targets[:, 0:4]. Every head separately excludes label -1. '
              'Thus denominator counts can differ by head. Only predictions reproducing the JSON final accuracies are included. '
              'No missing prediction is regenerated.', '']
    if not family_enabled:
        lines += ['Disabled by --no-family; no checkpoint predictions were read.', '']
    elif family_rows:
        groups = defaultdict(list)
        for row in family_rows:
            groups[(row['arm'], row['split'], row['family'], row['head'])].append(row)
        for (arm, split, family, head), rows in sorted(groups.items()):
            summary = sample_summary([r['accuracy'] for r in rows if r['accuracy'] is not None])
            counts = sorted(set(r['n_labelled'] for r in rows))
            family_summary.append(dict(arm=arm, split=split, family=family, head=head,
                                       n_labelled_per_seed=counts, **summary))
        lines += [markdown_table(['Arm', 'Split', 'Family', 'Head', 'Labels/seed', 'Accuracy %'],
                                 [[r['arm'], r['split'], r['family'], r['head'],
                                   ','.join(map(str, r['n_labelled_per_seed'])), fmt_summary(r)] for r in family_summary]), '',
                  '### Per-run family counts', '',
                  markdown_table(['Run', 'Split', 'Family', 'Head', 'Correct / labelled', 'Accuracy %'],
                                 [[r['run'], r['split'], r['family'], r['head'], f"{r['correct']}/{r['n_labelled']}",
                                   display_float(r['accuracy'], 100, 2)] for r in family_rows]), '']
    else:
        lines += ['No verified saved family/composition predictions available in this snapshot.', '']
    lines += ['### Prediction coverage', '', markdown_table(['Run', 'Split', 'Status', 'Rows'],
              [[c['run'], c['split'], c['status'], c['rows']] for c in coverage]), '',
              '## Input provenance', '', markdown_table(['Arm', 'Seed', 'Final', 'Source JSON', 'SHA256'],
              [[r.arm, r.seed, r.final, str(r.path), r.sha256] for r in runs]), '',
              '## Notices and missing/unsupported inputs', '']
    lines += [f'- {n}' for n in notices] if notices else ['None.']
    lines.append('')
    machine = {'generated_at_utc': generated_at, 'scale': 'proportions; markdown uses percent/percentage points',
               'heads': HEADS, 'metrics': METRICS, 'arms': summaries, 'pairs': pair_results,
               'family_summary': family_summary, 'family_runs': family_rows, 'prediction_coverage': coverage,
               'sources': [dict(name=r.name, arm=r.arm, seed=r.seed, final=r.final, path=str(r.path),
                                checkpoint=str(r.ckpt), sha256=r.sha256, args=r.args,
                                final_acc={k: v.tolist() for k, v in r.acc.items()}) for r in runs],
               'skipped_inputs': skipped, 'notices': notices}
    return '\n'.join(lines), machine


def confined_output(value):
    path = Path(value).resolve()
    if path == HERE or HERE not in path.parents:
        raise argparse.ArgumentTypeError(f'output must be inside {HERE}')
    return path


def parse_pair(value):
    parts = value.split(':')
    if len(parts) != 2 or not all(parts) or parts[0] == parts[1]:
        raise argparse.ArgumentTypeError('pair must be two distinct arm names LEFT:RIGHT')
    return tuple(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pair', action='append', type=parse_pair, default=[], help='repeatable LEFT:RIGHT')
    ap.add_argument('--workspace', type=Path, default=WS, help='read-only run workspace')
    ap.add_argument('--extra-workspace', type=Path, default=EXTRA, help='read-only reused finals workspace')
    ap.add_argument('--dataset', type=Path, default=DATA, help='read-only dataset directory')
    ap.add_argument('--no-extra', action='store_true', help='omit the four preregistered reused finals')
    ap.add_argument('--no-family', action='store_true', help='only summarize existing JSON metrics')
    ap.add_argument('--output', type=confined_output, default=HERE / 'TABLES.md')
    ap.add_argument('--json-output', type=confined_output, default=HERE / 'SUMMARY.json')
    ap.add_argument('--quiet', action='store_true', help='write reports without printing all markdown')
    a = ap.parse_args(argv)
    generated_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
    try:
        runs, notices, skipped = collect_runs(a.workspace.resolve(), a.extra_workspace.resolve(), not a.no_extra)
        if not runs:
            raise ValueError('no usable runs found')
        family_rows, coverage = [], []
        if not a.no_family:
            family_rows, coverage, family_notices = collect_families(runs, a.dataset.resolve())
            notices.extend(family_notices)
        markdown, machine = make_report(runs, list(dict.fromkeys(a.pair)), family_rows, coverage,
                                        notices, skipped, generated_at, not a.no_family)
        # Build and validate both outputs before replacing either report.
        payload = json.dumps(machine, indent=2, allow_nan=False) + '\n'
        if a.output.resolve() == a.json_output.resolve():
            raise ValueError('markdown and JSON output paths must differ')
        for path, content in [(a.output, markdown), (a.json_output, payload)]:
            path = confined_output(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + '.tmp')
            if temp.is_symlink():
                raise ValueError(f'refusing symlink temporary output: {temp}')
            temp.write_text(content)
            temp.replace(path)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        ap.exit(2, f'collect.py: {exc}\n')
    if not a.quiet:
        print(markdown, end='')
    print(f'Wrote {a.output} and {a.json_output}; {len(runs)} runs, {len(family_rows)} family/head rows, '
          f'{len(notices)} notices.', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
