"""Assemble the current table index. Optional source check reads LaTeX as plain text."""
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
import csv
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "generated"
ORDER = [str(i) for i in range(1, 21)] + ["B.1", "C.1", "D.1", "E.1", "E.2"]
COUNTS = [45,39,30,60,48,20,16,60,27,27,64,42,48,63,16,66,10,48,12,12,91,32,15,24,24]
LABELS = ("settings main500 gradient rank equal phase-selection acceptance step advtime "
          "fine band-resolution sizes network trade periodic-ac shared-domains curved-fine "
          "dynamic native periodic-cost confirmation gain further-shear timing-equal phase-budget").split()

# Column numbers count the row labels. The two subpanels of B.1 have separate headers.
NAMED = {
    '1': (4, 'M N r cap epsilon tau m sigma'),
    '2': (3, 'est final updates p time'),
    '3': (3, 'est dx_est final dx_final time'),
    '4': (5, 'est max updates sampling time'),
    '5': (4, 'p updates est min max time'),
    '7': (3, 'proposed rejected est dx_est'),
    'C.1': (2, 'draws improved p5 median p95 refined5 refined50 refined95'),
    '15': (3, 'Fixed_Est_pct SFR_Est_pct CA_Est_pct Fixed_s SFR_s CA_train_h'),
}

def read(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)

def normalize(v):
    s = v.strip().replace('$', '').replace(' ', '').replace(r'\,', '').replace(r'\%', '')
    s = re.sub(r'\\times10\^\{(-?\d+)\}', r'e\1', s)
    return re.sub(r'^10\^\{(-?\d+)\}$', r'1e\1', s)

def cells():
    for v in read('sec4/table_cells.csv'):
        yield v['table'], v['row'], v['metric'], v['printed'], v['calculated']
    for v in read('sec5/table_checks.csv'):
        if v['match'] != 'True':
            raise ValueError(v)
        t = v['table']
        g = v['group']
        if t in ('B.1a', 'B.1b'):
            g = ('upper ' if t.endswith('a') else 'lower ') + g
            t = 'B.1'
        yield t,g,v['cell'],v['printed'],v['recomputed']
    for v in read('sec6/table_cells.csv'):
        if v['match'] != 'True':
            raise ValueError(v)
        yield v['table'], v['case'], v['column'], v['printed'], v['from_runs']
    for study in ('allen_cahn', 'transport', 'pinn'):
        for v in read(study + '/table_cells.csv'):
            yield tuple(v[k] for k in ('table','group','metric_or_column','reported','recomputed'))

def tex_rows(path):
    """Read the 25 numbered tabular environments of this release. No TeX execution."""
    src = path.read_text(encoding='utf-8')
    blocks = re.findall(r'\\begin\{table\}(.*?)\\end\{table\}', src, re.S)
    labels = [re.search(r'\\label\{tab:([^}]+)\}', b)[1] for b in blocks]
    if labels != LABELS:
        raise ValueError(f'Unexpected table order or edition: {labels}')
    tables = {}
    for t, block in zip(ORDER, blocks):
        rows = []
        for part in block.split(r'\midrule')[1:]:
            for line in part.splitlines():
                if '&' not in line or 'Different scales' in line or line.startswith('Initial &'):
                    continue
                row = []
                for value in line.split(r'\\')[0].split('&'):
                    value = value.strip()
                    multi = re.fullmatch(r'\\multicolumn\{(\d+)\}\{.*?\}\{([^{}]*)\}', value)
                    span = re.fullmatch(r'\\multirow\{\d+\}\{\*\}\{([^{}]+)\}', value)
                    if multi:
                        row.extend([normalize(multi[2])] + ['']*(int(multi[1])-1))
                    else:
                        row.append(normalize(span[1] if span else value))
                rows.append(row)
        tables[t] = rows
    return tables

def assemble(manuscript=None):
    reference = tex_rows(manuscript) if manuscript else None
    indexes = defaultdict(dict)
    rows = {}
    for t, group, metric, printed, actual in cells():
        if t not in ORDER:
            raise ValueError(f'Unknown table {t}')
        i = indexes[t].setdefault(group, len(indexes[t])+1)
        if t in NAMED:
            start, names = NAMED[t]
            j = start + names.split().index(metric)
        elif t in ('17','20'):
            j = 2 + sum(1 for k in rows if k[:2] == (t,i))
        else:
            j = int(metric)
        key = (t,i,j)
        if key in rows:
            raise ValueError(f'Duplicate cell {key}')
        p = normalize(printed)
        if reference is not None:
            token = reference[t][i-1][j-1]
            if p != token:
                raise ValueError(f'LaTeX mismatch at {key}: {p!r} vs {token!r}')
        try:
            target = Decimal(p)
        except InvalidOperation:
            if p != actual:
                raise ValueError((key,p,actual))
        else:
            tol = Decimal('0.500001').scaleb(target.as_tuple().exponent)
            if not Decimal(actual).is_finite() or abs(target - Decimal(actual)) > tol:
                raise ValueError((key,p,actual))
        rows[key] = [t,i,j,group,metric,p,actual]
    counts = Counter(t for t, i, j in rows)
    if counts != dict(zip(ORDER, COUNTS)):
        raise ValueError(f'Incomplete table coverage: {counts}')
    with (OUT/'all_tables.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['table','data_row','column','group','metric_or_column','reported','recomputed'])
        for k in sorted(rows, key=lambda k:(ORDER.index(k[0]), k[1], k[2])):
            writer.writerow(rows[k])
    print(f'Checked {len(rows)} entries across {len(counts)} tables. See generated/all_tables.csv.')
    if reference is not None:
        print('Each checked entry agrees with its row and column in the supplied LaTeX source.')
