"""Optional independent CPU evaluation of saved test grids and terminal models."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'src' / 'solver')]
from verify import load_batch, require, save, snapshots, stamp
import numpy as np
from verify_variant import values


def predict(X, p, c, t):
    """Differentiate the network using its actual saved coefficients."""
    if t['case'] == 'compress':
        sin = np.sin(np.pi * X)
        cos = np.cos(np.pi * X)
        features = np.stack((sin, cos), axis=2).reshape(len(X), -1)
        derivative = np.pi * np.stack((cos, -sin), axis=2)
        boundary = np.ones(len(X))
    else:
        x, y = X.T
        z = x + 1j*y
        r2 = x*x + y*y
        a = t['alpha']
        f = 1 + a * (z**5).real
        boundary = 1 - r2 * f**(-0.4)
        df = 5*a*np.column_stack(((z**4).real, -(z**4).imag))
        db = -2*X*f[:, None]**(-0.4) + 0.4*r2[:, None]*f[:, None]**(-1.4)*df
        features = X
    hidden = np.tanh(features @ p[:, :-1].T + p[:, -1])
    v = hidden @ c[:-1] + c[-1]
    g = ((1 - hidden**2) * c[:-1]) @ p[:, :-1]
    if t['case'] == 'compress':
        grad = np.sum(derivative*g.reshape(derivative.shape), axis=2)
    else:
        grad = boundary[:, None]*g + db*v[:, None]
    return boundary*v, grad


def check(batch):
    index, records = load_batch(batch)
    list(snapshots(batch, index, records))
    with np.load(ROOT / 'snapshots' / (batch + '.npz'), allow_pickle=False) as data:
        Z = data['Z']
        # Independent angular characteristic or 20-point quadrature and finite differences.
        U, G = values(Z, records[0]['task'])
        den = np.sum(U**2, axis=1)
        for r, meta in zip(records, index['rows']):
            key = r['task']['id']
            require(stamp(Z) == r['test_sha'], key)
            np.testing.assert_allclose(den, r['den2'], rtol=2e-10)
            k = meta['snapshot']['prefix']
            p, c = data[k+'_P'][-1], data[k+'_c'][-1]
            segments = [predict(Z[start:start+1024], p, c, r['task'])
                        for start in range(0, len(Z), 1024)]
            v, dv = (np.concatenate(rows) for rows in zip(*segments))
            e = np.linalg.norm(v-U[-1])/np.linalg.norm(U[-1])
            g = np.linalg.norm(dv-G)/np.linalg.norm(G)
            np.testing.assert_allclose([e, g], [r['final'], r['gradient']], rtol=1.e-4, atol=1.e-10,
                                       err_msg=f'{batch}/{key}')
            yield (batch, key, r['final'], e, r['gradient'], g)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch', choices=sorted(path.stem for path in (ROOT/'snapshots').glob('*.npz')))
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        parser.error('Choose a report directory outside the study.')
    out.mkdir(exist_ok=True, parents=True)
    batches = [args.batch] if args.batch else sorted(p.stem for p in (ROOT/'snapshots').glob('*.npz'))
    rows = []
    for batch in batches:
        group = list(check(batch))
        print(f'{batch}: {len(group)} terminal networks verified', flush=True)
        rows.extend(group)
    save(out, 'terminal_fields', 'batch,id,stored_final,replayed_final,stored_gradient,replayed_gradient', rows)


if __name__ == '__main__':
    main()
