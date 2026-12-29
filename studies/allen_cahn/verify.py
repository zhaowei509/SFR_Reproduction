"""Offline check of Table 15, Fig. 16 and the additional tests in Appendix C.1."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import geometric_mean as gm, mean

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
SRC = ROOT / 'src'
BATCHES = {'bendT2val': (2, 500, 997201), 'bendJmain800': (3, 800, 998801),
           'bendJfinal1200': (3, 1200, 998821)}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(record, n):
    e, d = (np.array(record[k], dtype=float) for k in ('err2', 'den2'))
    assert e.shape == d.shape == (n,) and np.all(e > 0) and np.all(d > 0)
    w = np.ones(n)
    w[[0, -1]] = .5
    values = np.sqrt(e / d)
    st = math.sqrt((w @ e) / (w @ d))
    equal = math.sqrt(e.sum() / d.sum())
    for k, v in [('est', st), ('public', equal), ('initial', values[0]), ('final', values[-1])]:
        assert math.isclose(record[k], v, rel_tol=2e-10), (k, record[k], v)
    return st, equal, values


def comparison(dim):
    receipt = read(DATA / 'upstream.json')
    release = read(DATA / f'published{dim}.json')
    assert release['source'] == sha(SRC / 'released.py')
    assert release['release']['commit'] == receipt['commit']
    assert release['release']['models']['c0']['name'] == 'CA-Resample'
    model = release['models']['c0']
    st, equal, _ = stats(model, 101 if dim == 2 else 51)
    assert math.isclose(equal, release['release']['models']['c0']['expected'], rel_tol=8e-5)
    log = receipt['logs'][str(dim)]
    assert log['notebook'] in receipt['files']
    assert log['line'].startswith('iteration:300000/300000')
    seconds = float(re.search(r'\btime:\s*([\d.]+)', log['line']).group(1))
    assert seconds > 0
    return st, seconds / 3600, model, release['release']['ref']


def tasks_for(batch):
    # The source manifests also index development arms. Only the specified arms
    # contributed to these results. Keep the manifest hashes unchanged.
    tasks = read(DATA / 'allen' / batch / 'manifest.json')['config']['tasks']
    if batch in BATCHES:
        wanted = {'Fixed', 'SFR'}
        if batch == 'bendJfinal1200':
            wanted.add('Same')
        return [t for t in tasks if t['arm'] in wanted]
    if re.fullmatch(r'bendJ(?:screen|edge)(?:800|1200)', batch):
        return [t for t in tasks if re.fullmatch('[FS][0-9]', t['arm'])]
    raise ValueError(batch)


def load_runs(batch, dim, width):
    folder = DATA / 'allen' / batch
    lock = read(folder / 'complete.json')
    assert sha(folder / 'manifest.json') == lock['manifest']
    codes = read(folder / 'manifest.json')['code']
    for name in ['allen.py', 'junction.py', 'acjet.py', 'flower.py', 'periodic.py',
                 'study.py', 'ac_audit.py', 'acbend'] + (['accompose.py'] if dim == 3 else []):
        assert sha(SRC / ('acbend.py' if name == 'acbend' else name)) == codes[name], name
    audit = read(folder / 'audit.json')
    assert audit['sha'] == sha(SRC / 'ac_verify.py')
    assert audit['checked'] == len(audit['runs'])
    grid = read(DATA / f'grid{dim}.json')
    assert grid['script'] == sha(SRC / 'acgrid.py')
    _, _, model, reference = comparison(dim)
    assert grid['reference'] == reference and grid['size'] == 129**dim
    rows = {}
    for t in tasks_for(batch):
        idx = t['id']
        path = folder / (idx + '.json')
        assert sha(path) == lock['records'][idx], path
        r = read(path)
        assert t == r['task'] and idx == f"{t['arm']}_{t['seed']}"
        assert t['dim'] == dim and t['width'] == width and t['N'] == 500
        assert t['mode'] == 'sym' and not t['tilt'] and t.get('moment', 'native') == 'native'
        assert (t['train'], t['eps'], t['ridge']) == (
            (4096, .01, 1e-16) if dim == 2 else (32768, .02, 1e-12))
        seed = t['seed']
        assert seed not in rows.setdefault(t['arm'], {})
        rows[t['arm']][seed] = r
        if r['status'] == 'failed':
            assert batch not in BATCHES and idx not in audit['runs']
            continue
        assert r['status'] == 'completed' and r['reference'] == reference
        assert 0 <= r['setup'] + r['rk4'] <= r['seconds']
        assert audit['runs'][idx]['raw'] == r['raw_sha']
        assert audit['runs'][idx]['relative_delta'] < 5e-7
        assert r['updates'] == len(r['events'])
        assert (t['method'] == 'sfr') == (t['arm'].startswith('S') and t['arm'] != 'Same')
        if t['method'] == 'fixed':
            assert r['updates'] == 0
        prev = -t['gap']
        for evt in r['events']:
            assert prev+t['gap'] <= evt['step'] <= t['N'] and evt['pre'] > t['tau']
            assert 1 <= evt['p'] <= width and evt['ratio'] <= t['kappa'] * (1+1e-8)
            prev = evt['step']
        np.testing.assert_allclose(r['den2'], model['den2'], rtol=1e-12)
        r['st'], r['equal'], r['curve'] = stats(r, 101 if dim == 2 else 51)
    return rows


def pilot(width):
    arms = {}
    for batch in ['bendJscreen', 'bendJedge']:
        rows = load_runs(batch + str(width), 3, width)
        assert not rows.keys() & arms.keys()
        arms.update(rows)
    out = []
    for method, n in [('F', 10), ('S', 6)]:
        eligible = {}
        for i in range(n):
            a = method + str(i)
            cases = arms[a]
            assert set(cases) == {975451, 975452}
            keys = ('r', 'kappa', 'sigma', 'gap')
            params, = {tuple(r['task'][k] for k in keys) for r in cases.values()}
            success = [r['st'] for r in cases.values() if r['status'] == 'completed']
            if len(success) == 2:
                eligible[a] = gm(success)
            out.append([width, a, *params, len(success), eligible.get(a, '')])
        assert min(eligible, key=eligible.get) == ('F7' if method == 'F' else 'S1')
    assert [r[2] for r in out[:10]] == [2, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    assert out[11][2:6] == [1.5, 100, .35, 25]
    return out


def verify_cube(rows, model, extra):
    group = '3D M=1200'
    for seed, c in rows['Same'].items():
        f = rows['Fixed'][seed]
        s = rows['SFR'][seed]
        for k in ('initial_par', 'initial_c', 'initial', 'train_sha', 'test_sha', 'den2'):
            assert c[k] == s[k], (k, seed)
        assert c['task']['r'] == s['task']['r'] and c['initial'] < f['initial']
    same = gm(r['st'] for r in rows['Same'].values())
    sfr = gm(r['st'] for r in rows['SFR'].values())
    extra.extend([(group, 'same_initial_fixed_pct', '10.53', 100*same),
                  (group, 'same_initial_fixed_over_sfr', '295', same/sfr)])
    meta = read(DATA / 'section_bendJfinal1200.json')
    fields = DATA / 'section_bendJfinal1200.npz'
    assert sha(fields) == meta['array'] and meta['frame'] == [0, 25, 50]
    assert meta['code'] == sha(SRC / 'ac_slice.py') and meta['network'] == model['prediction']
    with np.load(fields, allow_pickle=False) as z:
        assert z['reference'].shape == (3, 129, 129)
        x, y = np.meshgrid(np.linspace(-1, 1, 129), np.linspace(-1, 1, 129), indexing='ij')
        u0 = -np.expm1(-x*x-y*y)*np.cos(np.pi*x)*np.cos(np.pi*y)
        np.testing.assert_allclose(z['reference'][0], u0, atol=5e-8)
        for arm, reported in [('Fixed', '0.138'), ('SFR', '0.00386')]:
            for r in rows[arm].values():
                assert meta['hashes'][r['task']['id']] == r['raw_sha']
                assert meta['reference'] == r['reference']
            assert z[arm].shape == (129, 129) and np.all(z[arm] > 0)
            extra.append(('Fig16', arm+'_peak_x0.5_z0', reported, float(z[arm][96].max())))
    for arm, j, printed in [('Fixed', 25, '0.20'), ('Fixed', 50, '5.21'), ('SFR', 50, '0.12')]:
        extra.append(('Fig16', f'{arm}_E{j}_pct', printed, 100*gm(r['curve'][j] for r in rows[arm].values())))
    # Independent reference scores are archived per run, not re-solved here.
    split = DATA / 'reference_split'
    record = read(split / 'rescore_bendJfinal1200.json')
    assert record['data'] == sha(split / 'compare3.json')
    assert record['audit'] == sha(DATA / 'allen/bendJfinal1200/audit.json')
    refs = read(split / 'compare3.json')
    assert record['code'] == refs['source'] == sha(SRC / 'ac_crossgrid.py')
    assert refs['pred'] == model['prediction'] and refs['physical'] == meta['reference']
    key = 's3_256_400'
    info = refs['field_info'][key]
    assert info['N'] == 400 and info['half_intervals'] == 256 and info['code'] == sha(SRC / 'ac_split_ref.py')
    score, = [r['pinn'][0] for r in refs['values'] if r['field'] == key]
    scores = []
    for r in rows['SFR'].values():
        q, = [q for q in record['rows'] if q['id'] == r['task']['id']]
        assert q['raw'] == r['raw_sha'] and math.isclose(q['original'][0], r['st'], rel_tol=1e-10)
        scores.append(q['scores'][key][0])
    extra.extend([('C.1', 'SFR_equal_pct', '0.03862', 100*gm(r['equal'] for r in rows['SFR'].values())),
                  ('C.1', 'CA_equal_pct', '0.28506', 100*stats(model, 51)[1]),
                  ('C.1', 'SFR_split_pct', '0.03524', 100*gm(scores)),
                  ('C.1', 'CA_split_pct', '0.28062', 100*score)])


def check_rounded(entries):
    for group, metric, expected, value in entries:
        digits = len(expected.partition('.')[2])
        assert format(value, f'.{digits}f') == expected, (group, metric, value, expected)


def write(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(header.split(','))
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    out = p.parse_args().out.resolve()
    if out.is_relative_to(ROOT) or not __debug__:
        p.error('Use a separate result directory and enable Python assertions.')
    printed = {
        500: ['0.71636', '0.04583', '5.42', '7.89', '0.07139', '12.78'],
        800: ['2.72622', '0.08540', '9.56', '20.52', '0.28034', '33.08'],
        1200: ['2.00986', '0.03564', '10.81', '33.85'],
    }
    pilots = pilot(800) + pilot(1200)
    table, extra, summaries = [], [], []
    for batch, (d, width, start) in BATCHES.items():
        group = f'{d}D M={width}'
        rows = load_runs(batch, d, width)
        a, b = rows['Fixed'], rows['SFR']
        ca, hours, model, _ = comparison(d)
        for arm, cases in rows.items():
            assert set(cases) == set(range(start, start+10))
            for seed, r in sorted(cases.items()):
                t = r['task']
                assert t['r'] == ((8 if d == 2 else 32) if arm == 'Fixed' else (2 if d == 2 else 1.5))
                assert t['tau'] == 1e-14
                if arm == 'SFR':
                    assert (t['kappa'], t['sigma'], t['gap']) == (100, .35, 25)
                assert r['train_sha'] == a[start]['train_sha'] and r['test_sha'] == a[start]['test_sha']
                summaries.append([batch, arm, seed, r['st'], r['equal'], r['initial'], r['final'],
                                  r['seconds'], r['updates'], r['raw_sha']])
        assert all(a[s]['st'] > b[s]['st'] for s in a)
        assert sum(r['st'] < ca for r in b.values()) == (8 if d == 2 else 10)
        f, s = [gm(v['st'] for v in arm.values()) for arm in (a, b)]
        numbers = [100*f, 100*s, mean(v['seconds'] for v in a.values()), mean(v['seconds'] for v in b.values())]
        labels = ['Fixed_Est_pct', 'SFR_Est_pct', 'Fixed_s', 'SFR_s']
        if width != 1200:   # The 3D model and training time occupy one shared row span.
            labels += ['CA_Est_pct', 'CA_train_h']
            numbers += [100*ca, hours]
        table.extend((group, metric, expected, obs) for metric, expected, obs in
                     zip(labels, printed[width], numbers, strict=True))
        extra.append((group, 'Fixed_over_SFR', {500:'15.6', 800:'31.9', 1200:'56.4'}[width], f/s))
        if width == 1200:
            verify_cube(rows, model, extra)
    check_rounded(table + extra)
    out.mkdir(parents=True, exist_ok=True)
    fields = 'group,metric_or_column,reported,recomputed'
    write(out / 'table_cells.csv', 'table,' + fields, [[15, *r] for r in table])
    write(out / 'diagnostics.csv', fields, extra)
    write(out / 'runs.csv', 'batch,arm,seed,Est,equal,initial,final,seconds,updates,raw_sha', summaries)
    write(out / 'pilots.csv', 'width,arm,r,kappa,sigma,gap,completed,Est', pilots)
    print(f'Table 15: {len(table)} numeric cells, {len(extra)} additional checks, {len(summaries)} runs and {len(pilots)} pilot pairs.')


if __name__ == '__main__':
    main()
