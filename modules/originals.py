"""Trace the selected study artifacts to the original run records and weight hashes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / 'studies'

def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
        return h.hexdigest()

def expected():
    files = {}
    for key, base, arms in (
        ('allen', STUDIES/'allen_cahn/data/allen', {
            'bendT2val': ('Fixed','SFR'), 'bendJmain800': ('Fixed','SFR'),
            'bendJfinal1200': ('Fixed','SFR','Same')}),
        ('results', STUDIES/'transport/records', {
            **dict.fromkeys(('confirmdisk','confirmstar','confirm2w','equal3test',
                            'disk_hold','star_hold','check2wtilt'), ('Fixed','SFR')),
            **dict.fromkeys(('asp2base','asp3hold'), ('DirectionalFixed','SFR'))})):
        for batch, methods in arms.items():
            for method in methods:
                runs = sorted((base/batch).glob(method + '_*.json'))
                if len(runs) != 10:
                    raise ValueError((batch, method, len(runs)))
                for p in runs:
                    files[f'{key}/{batch}/{p.name}'] = sha(p)
                    raw = f'allen/{batch}/raw' if key == 'allen' else f'raw/{batch}'
                    files[f'{raw}/{p.stem}.npz'] = json.loads(p.read_bytes())['raw_sha']
    for batch in ('ca_full2w1024l3', 'ca_full3w512l3', 'ca_full3w1280l3'):
        for p in (STUDIES/'pinn/records'/batch).glob('*/score.json'):
            folder = f'ca/{batch}/{p.parent.name}'
            files[folder+'/score.json'] = sha(p)
            files[folder+'/pred.npz'] = json.loads(p.read_bytes())['snapshots']['300000']['file']
            for step in json.loads((p.parent/'learning.json').read_bytes())['steps']:
                if step.get('sha'):
                    files[f"{folder}/model{step['step']}.npz"] = step['sha']
    return files

def check(full_archive=None):
    with (ROOT/'provenance/original_files.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    plan = expected()
    if len(plan) != len(rows) or len(rows) != 605 or {r['path'] for r in rows} != set(plan):
        raise ValueError('Original file index is incomplete or contains duplicate entries')
    for row in rows:
        name = row['path']
        if plan[name] != row['sha256'] or int(row['bytes']) <= 0:
            raise ValueError(f'Unmatched run record: {name}')
        if full_archive is not None:
            p = full_archive / name
            if p.stat().st_size != int(row['bytes']) or sha(p) != row['sha256']:
                raise ValueError(f'Original file changed: {name}')
    what = 'original files and local records' if full_archive else 'local run records and recorded digests'
    print(f'Original file index: {len(rows)} entries matched to {what}.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Optional full order24 tree containing raw arrays.')
    check(parser.parse_args().archive)
