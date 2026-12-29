"""Verify an SFR release locally. Never train a model or start a PDE solve."""
from pathlib import Path
import argparse
import csv
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'generated'
sys.path.insert(0, str(ROOT / 'modules'))
import originals
import periodic
import tables

def check_files():
    files = json.loads((ROOT / 'SHA256.json').read_bytes())
    for name, expected in files.items():
        path = ROOT / name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or not path.is_file():
            raise SystemExit(f'Missing or invalid input: {name}')
        if originals.sha(path) != expected:
            raise SystemExit(f'Checksum mismatch: {name}')
    print(f'Checksums passed for {len(files)} files.', flush=True)

def run(script, *args):
    env = dict(os.environ)
    for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[key] = '1'
    result = subprocess.run([sys.executable,'-IB','-X','utf8',str(ROOT/script),*args],cwd=ROOT,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',
                            errors='replace',env=env)
    if result.returncode:
        raise SystemExit(f'{script} failed.\n{result.stdout}')
    if script == 'experiments/cross/replay_native.py':
        message = 'Native solver plans and reference files passed.'
    elif script == 'modules/section5.py':
        message = 'Verified the time refinement, propagation and initial renewal studies in Section 5.'
    elif script == 'modules/section6.py':
        message = 'Verified the network, domain, parameter and timing comparisons in Section 6.'
    elif script.endswith('verify_fields.py'):
        def ids(report):
            with (OUT / 'transport' / report).open(newline='') as f:
                return sorted((r['batch'], r['id']) for r in csv.DictReader(f))
        summary = ids('terminal_fields.csv')
        if len(summary) != 100 or summary != ids('snapshots.csv'):
            raise SystemExit('Mismatch between transport snapshots and evaluated networks.')
        message = f'Checked {len(summary)} terminal transport networks and their gradients.'
    else:
        message = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else f'{script} passed.'
    print(message, flush=True)

def report(source):
    for section in (4,5,6):
        run(f'modules/section{section}.py')
    for study in ('allen_cahn','transport','pinn'):
        run(f'studies/{study}/verify.py','--out',str(OUT/study))
    originals.check()
    periodic.build()
    tables.assemble(source)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--files-only',action='store_true',help='Inspect file integrity with the standard library.')
    parser.add_argument('--references',action='store_true',help='Check reference norms and stored controls with SciPy and h5py.')
    parser.add_argument('--manuscript',type=Path,help='Optionally compare all checked entries to the matching LaTeX source.')
    parser.add_argument('--plots',action='store_true',help='Also generate the manuscript figures from data and formulas.')
    parser.add_argument('--models',action='store_true',help='Evaluate saved final transport and PINN networks on the CPU.')
    args = parser.parse_args()
    if args.files_only and (args.references or args.manuscript or args.plots or args.models):
        parser.error('--files-only must be used alone.')
    if args.manuscript is not None and not args.manuscript.is_file():
        parser.error('The specified LaTeX source does not exist.')
    check_files()
    if args.files_only:
        return
    if OUT.is_symlink():
        parser.error('Choose a workspace without a generated/ symlink.')
    report(args.manuscript)
    if args.references:
        run('experiments/cross/replay_native.py','--verify')
        run('modules/arrays.py')
        print('Reference norms, control arrays and primary plans passed.', flush=True)
    if args.models:
        run('studies/transport/verify_fields.py', '--out', str(OUT / 'transport'))
        run('studies/pinn/evaluate.py', '--out', str(OUT / 'pinn'))
    if args.plots:
        run('figures/plot.py')
    print('Verification complete.', flush=True)

if __name__=='__main__':
    main()
