"""SFR lambda sensitivity in the existing SDTM working copy. Run from cross/.
Use --smoke first; --qr-only is an explicit, separate diagnostic, never automatic.
"""
import os
import sys
import argparse
import gc
import json
import math
import time
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
HERE = Path(__file__).resolve().parent
CROSS = HERE.parent
sys.path[:0] = [str(HERE), str(CROSS)]
import study as R


def spectrum(aug, m, R_factor, step):
    """Numerical rank is for the *unaugmented* matrix at the first attempted update."""
    B = aug[:-m-1].detach().cpu().numpy()
    sv = np.linalg.svd(B, compute_uv=False)
    thresh = max(B.shape) * np.finfo(B.dtype).eps * sv[0]
    if R_factor is None:
        tiled = np.linalg.svd(aug.detach().cpu().numpy(), compute_uv=False)
        mode = 'explicit'
    else:
        tiled = np.linalg.svd(R_factor.detach().cpu().numpy(), compute_uv=False)
        mode = 'qr'
    return dict(step=int(step), rank_A=int(np.count_nonzero(sv > thresh)),
                tol_A=float(thresh), smax_A=float(sv[0]), smin_A=float(sv[-1]),
                smin_aug=float(tiled[-1]), cond_aug=float(tiled[0]/tiled[-1]),
                spectrum_source=mode)


def audit_score(path, p, row, record):
    """Re-read raw off-grid fields and compute compact independent time-slice norms."""
    raw = path/(p['id']+'.npz')
    assert R.sha(raw) == row['raw_sha']
    with np.load(raw, allow_pickle=False) as data:
        x = data['u']
        assert x.shape == (101, p['eval_n']) and np.all(np.isfinite(x))
        np.testing.assert_allclose(data['states'][:, 0], np.linspace(0, 1, 101), atol=3e-14, rtol=0)
    if p['problem'] == 'front':
        y, dy = F.fields('front', p['eval_n'])
        file = path/(p['id']+'_dx.npy')
        assert R.sha(file) == row['dx_sha']
        deriv = np.load(file, allow_pickle=False)
        assert deriv.shape == dy.shape and np.all(np.isfinite(deriv))
        record.update(dx_sha=row['dx_sha'], dx_est=row['dx_est'],
                      dx_err_norm=np.linalg.norm(deriv-dy, axis=1).tolist(),
                      dx_ref_norm=np.linalg.norm(dy, axis=1).tolist())
    else:
        y = D.truth('burgers', p['eval_n'])
    record.update(raw_sha=row['raw_sha'], est=row['metrics']['est'],
                  err_norm=np.linalg.norm(x-y, axis=1).tolist(),
                  ref_norm=np.linalg.norm(y, axis=1).tolist())


def one(case, dest, args, until, controls=False):
    """All instrumentation is process-local; the native solver and SFR routines are untouched."""
    lam = case['lam']
    front = case['config']['problem'] == 'front'
    p = (F.parameters if front else D.parameters)(case['id'], **case['config'])
    result = dict(id=p['id'], problem=p['problem'], seed=p['seed'], config=p, lam=lam,
                  mode='qr_only' if args.qr_only else 'native', tail_sqrt=None,
                  est=None, dx_est=None, events=[], tail_checks=0, spectrum={})
    saved = [(obj, key, getattr(obj, key)) for obj, keys in [
        (D, ['run', 'parameters', 'score', 'setup', 'Record']),
        (S, ['configure', 'operator_jet', 'rhs']), (F.sdtm_check, ['check'])] for key in keys]
    configure = S.configure
    m = p['width']
    log, before = [], {}
    if front:
        F.bind()
    ordinary = D.setup

    def config(*a, **kw):
        cfg = configure(*a, **kw, penalty=lam)
        if args.qr_only:
            cfg.set('optim.linear_solver.rcond', 0.0)
        return cfg

    def instrument(p, *a, **kw):
        tr = ordinary(p, *a, **kw)
        assert tr.weight == lam and tr.X.dtype == torch.float64
        sol = tr.linear_solver
        assert sol.rcond == (0. if args.qr_only else None)
        sr.enable(tr, p, log)
        if controls:
            return tr
        build = sol._build_factor
        choose = tr.feature_evolver.omp_solver
        refresh = tr.maybe_refresh_features
        eye = torch.eye(m+1, dtype=tr.X.dtype, device=tr.X.device) * math.sqrt(lam)

        def check_factor(A):
            assert A.shape == (p['n']+m+1, m+1) and A.dtype == torch.float64
            assert torch.equal(A[-m-1:], eye), 'actual Tikhonov rows differ'
            if result['tail_sqrt'] is None:
                result['tail_sqrt'] = float(A[-1, -1])
            result['tail_checks'] += 1
            try:
                build(A)
            except getattr(torch.linalg, 'LinAlgError', ()) as exc:
                raise D.P.NumericalFailure('factorization: ' + str(exc)) from exc
            if sol._factor[0] == 'svd':
                result.setdefault('svd_steps', []).append(int(tr.t))

        def coef_norm():
            out = S.layers(tr.model)[1]
            assert out.weight.dtype == out.bias.dtype == torch.float64
            return math.sqrt(float(out.weight.detach().square().sum() + out.bias.detach().square().sum()))

        @torch.no_grad()
        def capture(dictionary, target, n_nonzero, **kw):
            assert dictionary is sol._augmented and target.dtype == torch.float64
            assert not torch.count_nonzero(target[-m-1:])
            mode, _, right = sol._factor
            if not result['spectrum']:
                result['spectrum'] = spectrum(dictionary, m, right if mode == 'qr' else None, tr.t)
            if mode != 'qr':
                # The unmodified SFR callback requires a QR factor. Record this
                # outcome rather than substituting a different selector.
                result['unsupported_step'] = int(tr.t)
                raise D.P.NumericalFailure('residual_omp requires QR; SDTM switched to SVD')
            before['norm'] = coef_norm()
            before['target'] = tr.target.detach().clone()
            try:
                return choose(dictionary, target, n_nonzero, **kw)
            except FloatingPointError as exc:
                raise D.P.NumericalFailure('OMP: ' + str(exc)) from exc

        def update(*a, **kw):
            t = len(log)
            info = refresh(*a, **kw)
            if len(log) != t:
                step, k, J, excess = log[-1]
                assert len(log) == t+1 and info['step'] == step and info['elite_count'] == k
                assert torch.equal(before['target'], tr.target), 'target changed on refit'
                result['events'].append([int(step), int(k), float(info['pre_refresh_loss']),
                                         before['norm'], float(info['post_refresh_loss']),
                                         coef_norm(), J, excess])
            return info

        sol._build_factor = check_factor
        tr.feature_evolver.omp_solver = capture
        tr.maybe_refresh_features = update
        return tr

    if front:
        class CheckedFront(D.Record):
            def on_eval_begin(self):
                super().on_eval_begin()
                if not np.isfinite(F.dx[-1]).all():
                    raise D.P.NumericalFailure('non-finite front derivative')
        D.Record = CheckedFront
    S.configure, D.setup = config, instrument
    try:
        val = D.run(dest, p, device=args.device, until=until, limit=400, steps=6 if args.smoke else None)
    finally:
        for obj, key, attr in saved:
            setattr(obj, key, attr)
    if args.smoke:
        row, raw, tr = val
        assert [v[0] for v in row['events']] == [1, 4]
        if controls:
            return raw
        if lam == 1.e-20:
            control = one(case, dest/'control', args, until, controls=True)
            for key in ('u', 'states', 'loss'):
                np.testing.assert_array_equal(control[key], raw[key])
            result['unobserved_match'] = True
    else:
        row = val
        if row['status'] == 'completed':
            audit_score(dest, p, row, result)
    for key in ('status', 'step', 'updates', 'initial', 'solver', 'stopped_at', 'error'):
        result[key] = row[key]
    if 'unsupported_step' in result:
        assert row['status'] == 'numerical_failure'
        result['status'] = 'unsupported_svd'
    assert result['updates'] == len(result['events'])
    if result['status'] == 'completed':
        assert result['tail_checks'] == row['solver']['factorizations']
    return result


def run(args, dest):
    cases, source = R.design(CROSS)
    if args.smoke:
        cases = cases[:6]
        for x in cases:
            x['config'].update(seed=851327, width=48, K=48, n=257, tau=0., gap=3)
            x['id'] = 'smoke_' + x['config']['problem'] + '_L' + str(-round(math.log10(x['lam'])))
    mode = 'qr_only' if args.qr_only else 'native'
    baseline = dict(cases=cases, source=source, smoke=args.smoke, mode=mode,
                    event_keys=R.EVENT_KEYS, device=args.device, torch=str(torch.__version__),
                    device_name=torch.cuda.get_device_name() if args.device=='cuda' else 'cpu',
                    solver_manifest=D.P.verify_solver(),
                    hashes={n: R.sha(HERE/n) for n in ('run.py', 'study.py')},
                    support={n: R.sha(CROSS.parent/n) for n in ('fast_trainer.py','paired.py','taylor_start.py')})
    path = dest/'records.json'
    if path.exists():
        packet = json.loads(path.read_bytes())
        assert all(packet[k] == v for k,v in baseline.items()), 'use a separate directory for this protocol'
        R.report(path)
    else:
        packet = dict(**baseline, rows=[], start=time.time())
        D.save(path, packet)
    until = time.time() + 3600.
    for case in cases[len(packet['rows']):]:
        if time.time() > until or (CROSS/'STOP').exists() or (dest/'STOP').exists():
            raise InterruptedError('study deadline or STOP')
        row = one(case, dest, args, until)
        packet['rows'].append(row)
        D.save(path, packet)
        R.report(path)
        print(row['id'], row['status'], row['updates'], row['est'], row['dx_est'], flush=True)
        gc.collect()
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        if len(packet['rows']) >= 3 and all(r['status'] != 'completed' for r in packet['rows'][-3:]):
            raise RuntimeError('three consecutive incomplete trajectories')
    R.report(path, complete=True)
    D.save(dest/'finished.json', dict(attempted=len(packet['rows']),
                                     completed=sum(r['status']=='completed' for r in packet['rows']),
                                     records=R.sha(path),
                                     finished=time.time(), mode=mode))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--qr-only', action='store_true', help='Additional QR diagnostic, set rcond=0 uniformly')
    args = ap.parse_args()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import sdtm_run as D
    import sdtm_omp as S
    import extra_run as F
    import residual_omp as sr
    from sdtm_run import torch, np, threadpool_limits
    lock = CROSS/'in_progress.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()) + ' ' + dest.name)
    try:
        with threadpool_limits(limits=1):
            run(args, dest)
    except Exception as exc:
        D.save(dest/'interrupted.json', dict(utc=time.time(), exception=type(exc).__name__,
                                             message=str(exc)))
        raise
    finally:
        lock.unlink()
