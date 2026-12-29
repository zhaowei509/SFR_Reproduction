"""Run archived transport tasks in a fresh directory. See README.md for resources."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'records'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_batch(key):
    """Recover tasks from original JSON and verify their archived fingerprints."""
    if not key.isidentifier():
        raise ValueError('Invalid batch')
    path = INPUT / key
    index = json.loads((path / 'index.json').read_bytes())
    for filename, expected in index['source'].items():
        source = (ROOT / 'src' / filename).resolve()
        if not source.is_relative_to(ROOT / 'src') or digest(source) != expected:
            raise ValueError(f'{key}: source mismatch in {filename}')
    records = []
    for meta in index['rows']:
        name = meta['id']
        src = path / (name + '.json')
        if not name.isidentifier() or digest(src) != meta['sha']:
            raise ValueError(f'{key}: invalid or altered run {name}')
        rec = json.loads(src.read_bytes())
        if rec['task']['id'] != name or rec['raw_sha'] != meta['raw_sha']:
            raise ValueError(f'{key}: incorrect provenance in {name}')
        records.append(rec)
    return index, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', choices=sorted(p.name for p in INPUT.iterdir() if p.is_dir() and (p / 'index.json').exists()))
    parser.add_argument('--out', type=Path, required=True, help='New directory outside the repository.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--case', help='Original run ID without extension.')
    group.add_argument('--all', action='store_true', help='All included tasks in this batch.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true', help='Only run analytic and implementation checks.')
    mode.add_argument('--prepare-only', action='store_true', help='Only prepare the source tree and selected plan.')
    args = parser.parse_args()
    out = args.out.resolve()
    repository = ROOT.parents[1] if ROOT.parent.name == 'studies' else ROOT
    if out.is_relative_to(repository) or out.exists():
        parser.error('Choose an unused directory outside this repository.')
    index, records = load_batch(args.batch)
    tasks = [r['task'] for r in records if args.all or r['task']['id'] == args.case]
    if not tasks:
        parser.error('Unknown task in batch. Use a file stem from records/<batch>/ other than index.')
    config = dict(index['config'], tasks=tasks)
    config['arms'] = list(dict.fromkeys(t['arm'] for t in tasks))
    shutil.copytree(ROOT / 'src', out, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    folder = out / 'solver'
    plan = folder / (args.batch + '.json')
    plan.write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f'Prepared {len(tasks)} task(s) in {plan}', flush=True)
    if args.prepare_only:
        return
    command = [sys.executable, '-IB', '-u', str(folder / index['stage']), plan.name]
    if args.preflight:
        subprocess.run(command + ['--check'], check=True, cwd=out)
        return
    try:
        subprocess.run(command, check=True, cwd=out)
    except subprocess.CalledProcessError:
        print((folder / 'logs' / (args.batch + '.log')).read_text(encoding='utf-8')[-4000:], file=sys.stderr)
        raise
    subprocess.run([sys.executable, '-IB', str(folder / index['audit']), args.batch, '--full'],
                   cwd=out, check=True)
    original = {r['task']['id']: r for r in records}
    print('case,archived_est,new_est,archived_seconds,new_seconds')
    for task in tasks:
        name = task['id']
        new = json.loads((folder / 'results' / args.batch / (name + '.json')).read_bytes())
        old = original[name]
        print(name, old['est'], new['est'], old['seconds'], new['seconds'], sep=',')


if __name__ == '__main__':
    main()
