"""Prepare one periodic Allen-Cahn benchmark in a new directory.

Fetch pinned upstream inputs or read an existing checkout with --from-dir.
No notebooks, external Python modules or serialized pickles are executed.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import pickletools
import shutil
import subprocess
import sys
from urllib.request import urlopen
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
DATA = ROOT / 'data'
PINS = json.loads((DATA / 'upstream.json').read_bytes())


def stage(file, url, expected, size, checkout, name):
    if checkout is None:
        print('Fetching', url, flush=True)
        src = urlopen(url, timeout=120)
    else:
        src = (checkout / name).open('rb')
    h = sha256()
    with src, file.open('xb') as dest:
        for chunk in iter(lambda: src.read(2**20), b''):
            h.update(chunk)
            dest.write(chunk)
            if dest.tell() > size:
                raise ValueError(f'{name} exceeds its pinned size')
    if file.stat().st_size != size or h.hexdigest() != expected:
        raise ValueError(f'Input differs from pinned version: {name}')


def params(checkpoint, d):
    """Read numeric ZIP members only, in the order of the pinned state dictionaries."""
    keys = ('Mx My MX MY wx wy' if d == 2 else
            'Mx My Mz MxyX MxyY MxzX MxzZ MyzY MyzZ MX MY MZ wx wy wz').split()
    offset = len(keys)
    for layer in [f'layers.fc_{i}' for i in range(7)] + ['enc_U.fc_U', 'enc_V.fc_V']:
        keys.extend(['net.' + layer + '.weight', 'net.' + layer + '.bias'])
    with zipfile.ZipFile(checkpoint) as z:
        name, = [f for f in z.namelist() if f.endswith('/data.pkl')]
        base = name[:-8]
        assert z.read(base+'byteorder') == b'little'
        strings = [v for op, v, _ in pickletools.genops(z.read(name)) if op.name == 'BINUNICODE']
        order = sum(([key, str(i)] for i, key in enumerate(keys)), [])
        assert [s for s in strings if s in order][:len(order)] == order
        arrays = {}
        for i in range(offset, len(keys)):
            layer = (i-offset)//2
            rows = 1 if layer == 6 else 128
            cols = (26 if d == 2 else 28) if layer in (0, 7, 8) else 128
            a = np.frombuffer(z.read(base + 'data/' + str(i)), dtype='<f4')
            val = a.reshape(rows, cols) if (i-offset)%2 == 0 else a.reshape(rows)
            assert np.all(np.isfinite(val))
            arrays[f'c0_{i-offset+(6 if d==2 else 0)}'] = val
    return arrays


def parse_square(text, dest):
    raw = text.read_bytes()
    lines = raw.splitlines()
    t, x, y = [np.fromstring(lines[i].decode(), sep=' ') for i in (1, 4, 7)]
    times = [float(line.split(b'=')[1].split()[0].rstrip(b':')) for line in lines
             if line.startswith(b'# t =')]
    assert np.array_equal(x, np.linspace(-1, 1, 129)) and np.array_equal(x, y)
    for ts in [times, t]:
        np.testing.assert_allclose(ts, np.arange(101)/100, rtol=0, atol=1e-15)
    u = np.loadtxt(io.BytesIO(raw), skiprows=11).reshape(101, 129, 129)
    x1, x2 = np.meshgrid(x, y)
    initial = (1-np.exp(-x1*x1-x2*x2))*np.cos(np.pi*x1)*np.cos(np.pi*x2)
    assert np.max(np.abs(u[0]-initial)) < 6e-14 and np.all(np.isfinite(u))
    np.savez_compressed(dest, t=t, x=x, U=u)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dim', type=int, choices=(2, 3))
    p.add_argument('workspace', type=Path)
    p.add_argument('--from-dir', type=Path, help='Local pinned checkout. Place ac_3d.zip at its root for 3D.')
    args = p.parse_args()
    d = args.dim
    workspace = args.workspace.resolve()
    if workspace.exists() or workspace.is_relative_to(ROOT) or not __debug__:
        p.error('Choose a new directory outside this study and enable assertions.')
    if args.from_dir and not args.from_dir.is_dir():
        p.error('The local checkout does not exist.')
    workspace.mkdir(parents=True)
    run = workspace / 'run'
    shutil.copytree(SRC, run, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.DS_Store'))
    release = json.loads((DATA / f'published{d}.json').read_bytes())['release']
    assert release['commit'] == PINS['commit']
    model = release['models']['c0']
    for name, item in PINS['files'].items():
        if not name.startswith(f'AC_{d}D/'):
            continue
        file = workspace / 'upstream' / name
        file.parent.mkdir(exist_ok=True, parents=True)
        url = 'https://raw.githubusercontent.com/Chenrui-Z/Causal-Attention/' + PINS['commit'] + '/' + name
        stage(file, url, item['sha256'], item['size'], args.from_dir, name)
    upstream = workspace / 'upstream'
    log = PINS['logs'][str(d)]
    nb = json.loads((upstream / log['notebook']).read_bytes())
    text = ''.join(''.join(out['text']) for c in nb['cells'] for out in c.get('outputs', [])
                   if out.get('name') == 'stdout')
    assert text.count(log['line']) == 1
    print('Checked the original notebook at step 300000:', log['line'])
    assert np.loadtxt(upstream / model['log'])[-1, 0] == model['expected']
    arrays = params(upstream / model['file'], d)
    assert sum(a.size for a in arrays.values()) == model['parameters']
    if d == 2:
        dest = workspace / 'fixed24' / 'ca2'
        dest.mkdir(parents=True)
        truth = dest / 'truth.npz'
        parse_square(upstream / 'AC_2D/ac_2d.txt', truth)
        ref = sha256(truth.read_bytes()).hexdigest()
        weights = dest / 'weights.npz'
        meta = dest / 'meta.json'
    else:
        pin = json.loads((run / 'ca_assets.json').read_bytes())[0]['data'][0]
        stage(run / 'ac_3d.zip', pin['browser_download_url'], pin['digest'].split(':')[1],
              pin['size'], args.from_dir, 'ac_3d.zip')
        subprocess.run([sys.executable, '-IB', str(run / 'parse3.py')], check=True)
        ref = json.loads((run / 'truth3.json').read_bytes())['sha']
        weights = run / 'weights3.npz'
        meta = run / 'meta3.json'
    np.savez_compressed(weights, **arrays)
    meta.write_text(json.dumps(dict(commit=PINS['commit'], ref=ref, models={'c0': model},
                                    nets=sha256(weights.read_bytes()).hexdigest()), indent=2))
    # Store just the reported arms. Pilot failures remain in their plans.
    sys.path.insert(0, str(ROOT))
    import verify
    batches = ['bendT2val'] if d == 2 else [
        'bendJmain800', 'bendJfinal1200', 'bendJscreen800', 'bendJedge800', 'bendJscreen1200', 'bendJedge1200']
    for b in batches:
        m = json.loads((DATA / 'allen' / b / 'manifest.json').read_bytes())
        cfg = m['config']
        cfg['tasks'] = verify.tasks_for(b)
        (run / (b + '.json')).write_text(json.dumps(cfg, indent=2))
    (run / 'batches.json').write_text(json.dumps(dict(dim=d, keys=batches)))
    subprocess.run([sys.executable, '-IB', str(run / 'replay.py'), 'grid'], check=True)
    print('Prepared', run)


if __name__ == '__main__':
    main()
