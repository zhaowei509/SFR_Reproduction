"""Check cross-method comparability and build the points in Fig. E.1."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, mean

OUT = Path(__file__).resolve().parents[1] / 'generated'
STEPS = (50000, 100000, 200000, 250000, 300000)

def build():
    grid = defaultdict(set)
    groups = defaultdict(dict)
    for study in ('transport','pinn'):
        with (OUT/study/'periodic.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                d = int(row['dim'])
                grid[d].add(row['test_sha'])
                key = (d, row.get('method','PINN'), int(row.get('width', 800 if d==2 else 1200)),
                       int(row.get('steps', 0)))
                seed = row['seed']
                if seed in groups[key]:
                    raise ValueError(f'Duplicate {key}, seed {seed}')
                groups[key][seed] = float(row['est']), float(row['seconds'])
    if len(groups) != 19 or set(grid) != {2,3} or any(len(v)!=1 for v in grid.values()):
        raise ValueError('The test sets or the list of comparisons do not match')
    rows = []
    def emit(key, n):
        runs = groups[key]
        if len(runs) != n:
            raise ValueError(f'{key}: expected {n} runs')
        errors, times = zip(*runs.values())
        e, s = geometric_mean(errors), mean(times)
        rows.append([*key,n,e,100*e,s,next(iter(grid[key[0]]))])
        return e,s
    for d,m,widths in ((2,800,(1024,)), (3,1200,(512,1280))):
        fixed = (d,'Fixed',m,0)
        sfr = (d,'SFR',m,0)
        assert groups[fixed].keys() == groups[sfr].keys()
        a,_ = emit(fixed,10)
        b,t = emit(sfr,10)
        assert round(a/b,1)=={2:79.3,3:22.3}[d]
        for w in widths:
            prev = 0
            for n in STEPS:
                k = (d,'PINN',w,n)
                assert groups[k].keys()==groups[(d,'PINN',w,STEPS[0])].keys()
                e,s = emit(k,5)
                assert s > prev
                prev = s
            if d == 2:
                assert round(e/b,2) == 2.68 and t/s < 0.01
            else:
                assert e < b and s > t
    with (OUT/'periodic_comparison.csv').open('w', newline='') as f:
        w=csv.writer(f)
        w.writerow(['dim','method','width','adam_steps','runs','est','est_pct','seconds','test_sha'])
        w.writerows(rows)
    print('Periodic transport: identical evaluation grids and 19 verified points in Fig. E.1.')
