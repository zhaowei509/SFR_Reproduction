"""Recompute Tables 17 and 20 (Fixed and SFR) and the transport comparisons."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
from statistics import geometric_mean, mean
import sys

for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[var] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from rerun import load_batch

# First independent test seed and count. The corresponding method pairs share seeds.
TEST = dict(confirmdisk=983201, confirmstar=983301, confirm2w=982201, equal3test=998601,
            disk_hold=997401, star_hold=997421, check2wtilt=996201, asp2base=987201,
            asp3hold=987301, v06_cube=946901)
# First pilot seed, number of seeds and number of settings in the reported search.
PILOT = dict(d_stable=(973211, 4, 7), s_stable=(973311, 4, 7), p2w=(972201, 3, 18),
             p3w=(972301, 3, 18), equal3wide=(975371, 3, 6),
             asp2safe=(972201, 2, 10), asp3crange=(972301, 2, 16))


def require(ok, where):
    if not ok:
        raise ValueError(f'Check failed: {where}')


def stamp(data):
    return hashlib.sha256(np.ascontiguousarray(data)).hexdigest()


def save(out, name, cols, rows):
    file = out / (name + '.csv')
    with file.open('w', encoding='utf-8', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(cols.split(','))
        writer.writerows(rows)


def validate(rec, meta):
    t = rec['task']
    key = t['id']
    require(rec['status'] == 'completed' and t['N'] in (300, 500), key)
    require(t['method'] in ('fixed', 'sfr') and not t.get('tilt', False)
            and t.get('moment', 'native') == 'native' and t.get('rule', 'rel') == 'rel'
            and t.get('parent', 'coeff') == 'coeff' and t.get('dilate', 0) == 0, key)
    require(rec['seconds'] > 0 and math.isfinite(rec['seconds']) and rec['gradient'] > 0, key)
    require(max(meta['relative_metric_gaps']) < 1.e-6, (key, 'original reference check'))
    # Recreate every initial feature matrix, including the anisotropic Fixed pilots.
    gen = np.random.default_rng([t['seed'], 0])
    features = 2 * t['dim'] if t['case'] == 'compress' else 2
    weights = gen.uniform(-t['r'], t['r'], size=(t['width'], features))
    weights[:, 2:] *= t.get('transverse', 1.)
    initial = np.column_stack((weights, gen.normal(size=t['width'])))
    require(stamp(initial) == rec['initial_par'], (key, 'initial features'))
    e, d = (np.asarray(rec[field], dtype=float) for field in ('err2', 'den2'))
    require(e.shape == d.shape == (101,) and (e >= 0).all() and (d > 0).all(), key)
    ratio = np.sqrt(e / d)
    est = math.sqrt(math.fsum(e[1:] + e[:-1]) / math.fsum(d[1:] + d[:-1]))
    for field, value in [('initial', ratio[0]), ('est', est), ('final', ratio[-1]), ('peak', ratio.max())]:
        require(math.isclose(value, rec[field], rel_tol=2.e-11), (key, field))
        rec[field] = float(value)
    require(len(rec['events']) == rec['updates'], key)
    last = -t['gap']
    for event in rec['events']:
        step = event['step']
        require(t['method'] == 'sfr' and 0 < step <= t['N'] and step - last >= t['gap'], key)
        require(1 <= event['p'] <= t['width'] and event['pre'] > t['tau']
                and event['ratio'] <= t['kappa'] * (1 + 1.e-8), key)
        last = step


def group_runs(name, full):
    index, recs = load_batch(name)
    first, count, settings = PILOT[name] if name in PILOT else (TEST[name], 10, 2)
    groups = {}
    ref = recs[0]
    require(len(recs) == count * settings, name)
    for rec, meta in zip(recs, index['rows']):
        validate(rec, meta)
        task = rec['task']
        g = groups.setdefault(task['arm'], {})
        require(task['seed'] not in g, (name, 'duplicate', task['id']))
        g[task['seed']] = rec
        require(ref['test_sha'] == rec['test_sha'] and ref['den2'] == rec['den2'], name)
        if name != 'v06_cube':
            require(rec['train_sha'] == ref['train_sha'], name)
    require(len(groups) == settings and set(groups) == set(index['config']['arms']), name)
    for arm, runs in groups.items():
        require(set(runs) == set(range(first, first + count)), (name, arm))
        fixed = {k: v for k, v in runs[first]['task'].items() if k not in ('seed', 'id')}
        require(all(all(rec['task'][k] == v for k, v in fixed.items()) for rec in runs.values()), arm)
    if name in ('confirmdisk', 'confirmstar', 'confirm2w', 'equal3test', 'v06_cube'):
        full.extend(snapshots(name, index, recs))
    return groups


def snapshots(name, index, recs):
    with np.load(ROOT / 'snapshots' / (name + '.npz'), allow_pickle=False) as fields:
        require(all('snapshot' in q for q in index['rows']), name)
        require(len(fields.files) == 1 + 2 * len(recs), name)
        Z = fields['Z']
        require(stamp(Z) == recs[0]['test_sha'], name)
        for r, meta in zip(recs, index['rows']):
            info = meta['snapshot']
            prefix = info['prefix']
            P, c = fields[prefix + '_P'], fields[prefix + '_c']
            require(stamp(P) == info['params'] and stamp(c) == info['coeff'], (name, prefix))
            require(stamp(P[0]) == r['initial_par'] and stamp(c[0]) == r['initial_c'], (name, prefix))
            t = r['task']
            steps = info['steps']
            require(P.shape[:2] == (len(steps), t['width']) and c.shape == (len(steps), t['width'] + 1)
                    and steps[0] == 0 and steps[-1] == t['N'], (name, prefix))
            yield (name, t['id'], prefix, ','.join(map(str, steps)))


def est(runs):
    return geometric_mean(r['est'] for r in runs.values())


def seconds(runs):
    return mean(r['seconds'] for r in runs.values())


def settings(runs):
    return next(iter(runs.values()))['task']


def check_choices(data):
    # Specify how each pilot winner feeds the final plans. The cube runs use a second SFR sweep.
    selections = [
        ('d_stable', 'fixed', 'R0F8', 'confirmdisk', 'Fixed'),
        ('d_stable', 'sfr', 'R0S1', 'confirmdisk', 'SFR'),
        ('s_stable', 'fixed', 'R0F7', 'confirmstar', 'Fixed'),
        ('s_stable', 'sfr', 'R0S0', 'confirmstar', 'SFR'),
        ('p2w', 'fixed', 'F07', 'confirm2w', 'Fixed'),
        ('p2w', 'sfr', 'S02', 'confirm2w', 'SFR'),
        ('p3w', 'fixed', 'F03', 'equal3test', 'Fixed'),
        ('p3w', 'sfr', 'S02', 'equal3wide', 'SFR'),
        ('equal3wide', 'sfr', 'SFR3', 'equal3test', 'SFR'),
        ('asp2safe', 'fixed', 'F05', 'asp2base', 'DirectionalFixed'),
        ('asp3crange', 'fixed', 'F02', 'asp3hold', 'DirectionalFixed'),
    ]
    limits = 1.25 * seconds(data['equal3wide']['SFR'])
    require(all(seconds(rows) <= limits for rows in data['equal3wide'].values()), 'time limit')
    for pilot, method, chosen, test, arm in selections:
        options = {a: runs for a, runs in data[pilot].items() if settings(runs)['method'] == method}
        require(min(options, key=lambda a: est(options[a])) == chosen, (pilot, chosen))
        src, dst = options[chosen], data[test][arm]
        require(not (src.keys() & dst.keys()), (pilot, test))
        for key, value in settings(src).items():
            if key not in ('arm', 'seed', 'id'):
                require(settings(dst).get(key) == value, (pilot, test, key))
    for baseline, repeat in [('confirmdisk', 'disk_hold'), ('confirmstar', 'star_hold'), ('confirm2w', 'check2wtilt')]:
        for arm in ('Fixed', 'SFR'):
            src, dst = data[baseline][arm], data[repeat][arm]
            for key, value in settings(src).items():
                if key not in ('id', 'seed'):
                    require(settings(dst)[key] == value, (baseline, repeat, key))
            require(next(iter(src.values()))['test_sha'] == next(iter(dst.values()))['test_sha'], repeat)
    for name in TEST:
        a, b = data[name].values()
        seeds = set(a)
        require(seeds == set(b), name)
        for other in data:
            if other != name:
                require(not seeds.intersection(next(iter(data[other].values()))), (name, other, 'seed reuse'))
    # The same four evaluation grids and exact references serve every batch.
    reference, training = {}, {}
    for name, groups in data.items():
        for arm, runs in groups.items():
            for r in runs.values():
                task = r['task']
                geometry = (task['case'], task.get('dim', 2))
                grid = (r['test_sha'], r['den2'])
                require(reference.setdefault(geometry, grid) == grid, (name, arm, 'reference grid'))
                n = task.get('train', task.get('n'))
                require(training.setdefault((geometry, n), r['train_sha']) == r['train_sha'],
                        (name, arm, 'fitting grid'))
    require(len(reference) == 4 and len(training) == 5, 'grid coverage')
    return [(key, arm, len(runs), settings(runs)['r'], settings(runs).get('transverse', 1),
             settings(runs)['sigma'], settings(runs)['kappa'], settings(runs)['gap'],
             est(runs), seconds(runs), any(k == key and a == arm for k, _, a, _, _ in selections))
            for key in PILOT for arm, runs in sorted(data[key].items())]


def compare(data):
    cells, other = [], []
    def check(tab, label, field, written, value):
        decimals = len(written.partition('.')[2])
        require(format(value, f'.{decimals}f') == written, (label, field, written, value))
        (cells if tab in ('17', '20') else other).append((tab, label, field, written, value))
    for name, label, expected in [
        ('confirmdisk', 'Disk', ('0.029617','0.001276','23.2','4.44','9.04')),
        ('confirmstar', 'Five-lobed', ('0.057940','0.003499','16.6','4.42','11.83')),
    ]:
        fixed, sfr = data[name]['Fixed'], data[name]['SFR']
        require(all(fixed[s]['est'] > 10 * sfr[s]['est'] for s in fixed), name)
        values = [100 * est(fixed), 100 * est(sfr), est(fixed)/est(sfr), seconds(fixed), seconds(sfr)]
        fields = ['Fixed Est (%)', 'SFR Est (%)', 'Fixed/SFR', 'Fixed (s)', 'SFR (s)']
        for field, written, value in zip(fields, expected, values):
            check('17', label, field, written, value)
    for arm, expected in [('Fixed', ('3.68752','16.6255','62.607','2.14')),
                          ('SFR', ('0.04652','0.4131','5.104','9.12'))]:
        g = data['confirm2w'][arm]
        values = [100 * geometric_mean(r[k] for r in g.values()) for k in ('est','final','gradient')]
        for field, written, value in zip(['Est (%)','E100 (%)','E100 gradient (%)','Time (s)'],
                                          expected, [*values, seconds(g)]):
            check('20', arm, field, written, value)
    for name, f, s, ratio, secs in [
        ('disk_hold', None, None, '28.6', None),
        ('star_hold', None, None, '16.2', None),
        ('confirm2w', None, None, '79.3', None),
        ('check2wtilt', '3.7643', '0.04115', None, None),
        ('equal3test', '10.557', '0.473', '22.3', ('1.66','16.83')),
        ('asp2base', '0.1335','0.03098','4.31', None),
        ('asp3hold', '0.9390','0.5351','1.75', None),
        ('v06_cube', '8.852','1.243','7.1', ('4.03','3.83')),
    ]:
        fixed, sfr = [next(g for g in data[name].values() if settings(g)['method'] == method)
                      for method in ('fixed','sfr')]
        sfr_section = '6.4.2' if name == 'equal3test' else 'E.5'
        if f:
            check('E.5', name, 'Fixed Est (%)', f, 100 * est(fixed))
            check(sfr_section, name, 'SFR Est (%)', s, 100 * est(sfr))
        if secs:
            check('E.5', name, 'Fixed (s)', secs[0], seconds(fixed))
            check(sfr_section, name, 'SFR (s)', secs[1], seconds(sfr))
        if ratio:
            section = '6.2.2' if name.endswith('hold') and not name.startswith('asp') else '6.4.2'
            check('E.5' if name.startswith('asp') else section, name, 'Fixed/SFR', ratio, est(fixed)/est(sfr))
    square = [100*r['est'] for r in data['confirm2w']['SFR'].values()]
    check('E.5', 'confirm2w', 'minimum SFR Est (%)', '0.0203', min(square))
    check('E.5', 'confirm2w', 'maximum SFR Est (%)', '0.6052', max(square))
    return cells, other


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        parser.error('Choose a report directory outside the study.')
    snapshots_checked = []
    data = {key: group_runs(key, snapshots_checked) for key in (*TEST, *PILOT)}
    require(len(snapshots_checked) == 100, 'Expected five transport batches of 20 networks.')
    pilots = check_choices(data)
    cells, comparisons = compare(data)
    out.mkdir(exist_ok=True, parents=True)
    columns = 'table,group,metric_or_column,reported,recomputed'
    save(out, 'table_cells', columns, cells)
    save(out, 'additional', columns, comparisons)
    save(out, 'selection', 'batch,arm,seeds,r,transverse,sigma,kappa,gap,est,seconds,selected', pilots)
    save(out, 'snapshots', 'batch,id,prefix,steps', snapshots_checked)
    save(out, 'periodic', 'dim,method,seed,test_sha,est,seconds',
         [(dim, arm, seed, r['test_sha'], r['est'], r['seconds'])
          for dim, batch in ((2,'confirm2w'), (3,'equal3test')) for arm in ('Fixed','SFR')
          for seed, r in sorted(data[batch][arm].items())])
    rows = [(name, arm, seed, r['task']['id'], r['est'], r['final'], r['gradient'], r['seconds'], r['updates'])
            for name in data for arm, runs in data[name].items() for seed, r in sorted(runs.items())]
    save(out, 'by_seed', 'batch,arm,seed,id,est,final,gradient,seconds,updates', rows)
    print(f'Transport: {len(rows)} runs, {len(cells)} table entries, {len(comparisons)} text checks, '
          f'{len(snapshots_checked)} snapshot sets.')


if __name__ == '__main__':
    main()
