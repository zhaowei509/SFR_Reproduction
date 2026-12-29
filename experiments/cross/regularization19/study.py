"""Predeclared lambda sensitivity design and CPU-only audit / tabulation.

After the run: python -IB regularization19/study.py REG_DIR/records.json
Only Python's standard library is required for the compact report.
"""
import csv
import hashlib
import json
import math
import statistics as stats
import sys
from pathlib import Path

SEEDS = [632803, 632813, 632839]
LAMBDAS = [1.e-22, 1.e-20, 1.e-18]
PARENTS = {'burgers': 'main500', 'front': 'grad500'}
PLAN_SHA = {'main500': '312ef6e90525a1069df2e6a070cee25977ab8f2b0b4a184a39ce16360ecf4544',
            'grad500': 'ad8f35afed383e3efe73b84da26bcdce7e44322731bb46cd57d7493bc24b21c6'}
EVENT_KEYS = ['step', 'p', 'mse_pre', 'coef_norm_pre', 'mse_post', 'coef_norm_post',
              'J_projected', 'J_excess']
MEDIANS = ['median_penalty_share', 'median_coef_norm', 'median_penalty_share_post',
           'median_coef_norm_post']
MEASURES = ['mean_retained', *MEDIANS, 'rank_A', 'smin_aug', 'cond_aug']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design(cross):
    """Freeze all SFR parameters except lambda. Rotate order independently per PDE."""
    bases, source = {}, {}
    for eq, parent in PARENTS.items():
        f = cross / (parent + '.json')
        assert sha(f) == PLAN_SHA[parent], 'changed source protocol: ' + parent
        plan = json.loads(f.read_bytes())
        source.update(plan['source'])
        configs = [r['config'] for r in plan['cases']
                   if r['config']['problem'] == eq and r['config']['arm'] == 'omp']
        assert configs and set(SEEDS).isdisjoint(c['seed'] for c in configs)
        cfg = {k: v for k, v in configs[0].items() if k != 'seed'}
        assert all(c == dict(cfg, seed=c['seed']) for c in configs)
        assert (cfg['width'], cfg['backend'], cfg['net']) == (500, 'relative9999', 'tanh')
        bases[eq] = cfg
    for key, digest in source.items():
        assert sha(cross/key) == digest, 'changed module: ' + key
    cases = []
    for i, seed in enumerate(SEEDS):
        for eq in (['burgers', 'front'] if i % 2 == 0 else ['front', 'burgers']):
            for j in range(3):
                lam = LAMBDAS[(i + j + int(eq == 'front')) % 3]
                name = '%s%d_L%d' % (eq[0], seed, -round(math.log10(lam)))
                cases.append(dict(id=name, config=dict(bases[eq], seed=seed), lam=lam))
    assert len({c['id'] for c in cases}) == len(cases) == 18
    return cases, source


def summarize(trace):
    events = [dict(zip(EVENT_KEYS, x)) for x in trace['events']]
    n, m = trace['config']['n'], trace['config']['width']
    lam = trace['lam']
    prev = None
    for a in events:
        assert 1 <= a['p'] <= m and a['mse_pre'] > trace['config']['tau']
        assert prev is None or a['step'] - prev >= trace['config']['gap']
        prev = a['step']
        assert all(math.isfinite(x) and x >= 0 for x in a.values())
        assert a['p'] == m or a['J_excess'] <= 9999 * a['J_projected']
        for suffix in ['_pre', '_post']:
            penalty = lam * a['coef_norm' + suffix] ** 2
            cost = n * a['mse' + suffix] + penalty
            a['share' + suffix] = penalty / cost if cost else 0.
            a['J' + suffix] = cost
    info = trace.get('spectrum', {})
    row = {k: trace[k] for k in ('id', 'problem', 'seed', 'lam', 'mode', 'status',
                                  'step', 'updates', 'est', 'dx_est', 'tail_sqrt')}
    assert row['updates'] == len(events)
    row.update(svd_fallbacks=trace['solver']['svd_fallbacks'],
               rank_A=info.get('rank_A'), smin_aug=info.get('smin_aug'),
               cond_aug=info.get('cond_aug'), spectrum_step=info.get('step'),
               mean_retained=None, mse_increases=None, objective_decreases=None,
               **dict.fromkeys(MEDIANS))
    if events:
        row['mean_retained'] = stats.mean(a['p'] for a in events) / m
        row['mse_increases'] = sum(a['mse_post'] > a['mse_pre'] for a in events)
        row['objective_decreases'] = sum(a['J_post'] < a['J_pre'] for a in events)
        for k, attr in zip(MEDIANS, ('share_pre', 'coef_norm_pre', 'share_post', 'coef_norm_post')):
            row[k] = stats.median(a[attr] for a in events)
    return row


def _write(path, rows):
    if not rows:
        return
    stage = path.with_suffix('.csv.part')
    with stage.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stage.replace(path)


def _audit_metric(trace, prefix):
    err, den = trace[prefix+'err_norm'], trace[prefix+'ref_norm']
    assert len(err) == len(den) == 101
    assert all(math.isfinite(x) and x >= 0 for x in err)
    assert all(math.isfinite(x) and x > 0 for x in den)
    def norm(x):
        return math.fsum(v*v*(.5 if i in (0, 100) else 1.) for i, v in enumerate(x))
    exact = math.sqrt(norm(err) / norm(den))
    assert math.isclose(exact, trace[prefix+'est'], rel_tol=5.e-12, abs_tol=1.e-18)


def report(path, complete=False):
    packet = json.loads(path.read_bytes())
    plan, records = packet['cases'], packet['rows']
    assert packet['event_keys'] == EVENT_KEYS
    assert len(records) <= len(plan)
    if complete:
        assert len(records) == len(plan), 'incomplete study'
    if not packet['smoke']:
        expected = {(eq, s, lam) for eq in PARENTS for s in SEEDS for lam in LAMBDAS}
        assert len(plan) == len(expected)
        assert {(x['config']['problem'], x['config']['seed'], x['lam']) for x in plan} == expected
        cross = Path(__file__).resolve().parents[1]
        if all((cross / (k + '.json')).exists() for k in PARENTS.values()):
            expected_plan, source = design(cross)
            assert plan == expected_plan and source == packet['source']
    rows, initials = [], {}
    for item, t in zip(plan, records):
        assert item['id'] == t['id'] and item['lam'] == t['lam']
        assert all(t['config'][k] == v for k, v in item['config'].items())
        assert t['mode'] == packet['mode']
        key = (t['problem'], t['seed'])
        assert key == (t['config']['problem'], t['config']['seed'])
        if t.get('initial'):
            assert initials.setdefault(key, t['initial']) == t['initial']
        if t['tail_sqrt'] is not None:
            assert math.isclose(t['tail_sqrt'], math.sqrt(t['lam']), rel_tol=2.e-15)
        if t['status'] == 'completed':
            assert t['tail_sqrt'] is not None
            if t['events']:
                assert t['spectrum']['step'] == t['events'][0][0]
            assert t['step'] == (6 if packet['smoke'] else t['config']['steps'])
            assert t['solver']['solves'] == t['step'] + 1 + t['updates']
            assert t['solver']['factorizations'] == t['updates'] + 1
            assert t['solver']['factorizations'] == t['tail_checks']
            if packet['smoke'] and t['lam']==1.e-20:
                assert t['unobserved_match']
            if not packet['smoke']:
                _audit_metric(t, '')
                if t['problem'] == 'front':
                    _audit_metric(t, 'dx_')
        else:
            assert t['status'] in ('unsupported_svd','numerical_failure') and t['error']
            assert t['est'] is None and t['dx_est'] is None
        rows.append(summarize(t))
    groups = []
    for eq in PARENTS:
        for lam in LAMBDAS:
            group = [r for r in rows if r['problem'] == eq and r['lam'] == lam]
            if not group:
                continue
            hits = [r for r in group if r['status'] == 'completed']
            stat = dict(problem=eq, lam=lam, mode=packet['mode'],
                        attempted=len(group), completed=len(hits),
                        unsupported_svd=sum(r['status'] == 'unsupported_svd' for r in group),
                        numerical_failure=sum(r['status'] == 'numerical_failure' for r in group))
            for k in ['est', 'dx_est', 'updates', *MEASURES]:
                vals = [r[k] for r in hits if r[k] is not None]
                fn = stats.geometric_mean if k in ('est', 'dx_est') else stats.median
                col = ('gm_' if k in ('est', 'dx_est') else 'med_') + k.removeprefix('median_')
                stat[col] = fn(vals) if vals else None
            groups.append(stat)
    _write(path.parent/'runs.csv', rows)
    _write(path.parent/'summary.csv', groups)
    return rows


if __name__ == '__main__':
    if sys.argv[1:] == ['--plan']:
        print(json.dumps(design(Path(__file__).resolve().parents[1])[0], indent=1))
    else:
        rows = report(Path(sys.argv[1]), complete=True)
        print('Validated', len(rows), 'records,', sum(r['status']=='completed' for r in rows), 'complete.')
