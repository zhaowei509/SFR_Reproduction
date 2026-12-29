"""Regenerate figures offline after the table checks. Use python -IB verify.py --plots."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'generated'
JOBS = [
    ('figures/overview/intro.py', ['1','2']),
    ('figures/accuracy/plot.py', ['3','4','5','6']),
    ('figures/mechanism/plot.py', ['7','8','9','10','11','12','13','C_1']),
    ('figures/overview/parameters.py', ['14','15']),
    ('studies/allen_cahn/plot.py', ['16']),
    ('figures/fields/plot.py', ['17','18','19','20','21','22','23','D_1','D_2']),
    ('figures/overview/costs.py', ['24','E_1']),
]

def main():
    if not (OUT/'periodic_comparison.csv').is_file():
        raise SystemExit('Run python -IB verify.py --plots from the project root first.')
    destination = OUT/'figures'
    if destination.is_symlink():
        raise SystemExit('The figure destination must not be a symlink.')
    destination.mkdir(exist_ok=True)
    env = dict(os.environ,MPLBACKEND='Agg', MPLCONFIGDIR=str(OUT/'mpl-cache'))
    for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[key]='1'
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        files=[]
        for script, numbers in JOBS:
            subprocess.run([sys.executable,'-IB','-X','utf8',str(ROOT/script),'--out',work],
                           env=env,cwd=ROOT,check=True)
            for num in numbers:
                p=Path(work)/f'Figure_{num}.pdf'
                if p in files or not p.is_file() or not p.read_bytes().startswith(b'%PDF-'):
                    raise ValueError(f'Missing, invalid or duplicate plot {p.name}')
                files.append(p)
        if len(files)!=28:
            raise ValueError('Expected 28 figures')
        for p in files:
            p.replace(destination/p.name)
    print('Regenerated all 28 figures in generated/figures/.')

if __name__=='__main__':
    main()
