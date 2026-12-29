"""Dispatch independent numerical reruns inside a prepared workspace."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def preflight():
    import accompose
    import ac_split_ref as split
    import allen as a
    print(a.st.precheck(a.F.prefix))
    for d in (2, 3):
        print('RK4, BDF4-2 and derivatives', d, a.audit.preflight(d, 'sym'))
        print('Split reference checks', d, split.test(d))
    print('Taylor evaluation order', accompose.verify('cpu'))
    import acbend
    for d, eps in [(2, .01), (3, .02)]:
        acbend.base.argument = lambda X, mode, n=8: acbend.expansion(X, eps, n)
        a.audit.sym = lambda X, mode: acbend.value(X, eps)
        print('Fixed embedding', d, acbend.alt_check(d, eps))


def solve(key, case):
    import allen as a
    import acbend as bend
    import accompose as fast
    cfg = a.st.read(HERE / (key+'.json'))
    if case:
        task, = [t for t in cfg['tasks'] if t['id'] == case]
        key = key + '_' + case
        cfg['tasks'] = [task]
        with (HERE / (key+'.json')).open('x') as f:
            json.dump(cfg, f, indent=2)
    if (HERE / 'allen' / key).exists():
        raise FileExistsError('Choose a fresh workspace for this batch.')
    for t in cfg['tasks']:
        assert not t['tilt'] and t.get('moment', 'native') == 'native' and t['parent'] == 'coeff'
    if cfg['tasks'][0]['dim'] == 3:
        print('Taylor evaluation order', fast.verify('cuda'))
        a.step = fast.step
        old = a.code
        a.code = lambda: dict(**old(), **{'accompose.py': a.sha(Path(fast.__file__))})
    bend.launch(key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['check', 'grid', 'pinn', 'solve', 'slice', 'split'])
    p.add_argument('batch', nargs='?')
    p.add_argument('--case', help='Run a single task in a separate directory within the workspace.')
    args = p.parse_args()
    if not __debug__:
        p.error('Enable Python assertions.')
    if args.action == 'grid':
        import acgrid
        acgrid.make(json.loads((HERE / 'batches.json').read_bytes())['dim'])
        return
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with threadpool_limits(limits=1):
        if args.action == 'check':
            preflight()
            return
        desc = json.loads((HERE / 'batches.json').read_bytes())
        dim = desc['dim']
        if args.action in ('solve', 'pinn') and not torch.cuda.is_available():
            p.error('A CUDA device is required for this action.')
        if args.action == 'solve':
            if args.batch not in desc['keys']:
                p.error('Choose one of ' + ', '.join(desc['keys']))
            solve(args.batch, args.case)
        elif args.action == 'pinn':
            import released
            released.run(dim)
        elif args.action == 'slice':
            if dim != 3:
                p.error('Prepare the 3D benchmark first.')
            import ac_slice
            ac_slice.extract('bendJfinal1200')
        elif args.action == 'split':
            if dim != 3:
                p.error('Prepare the 3D benchmark first.')
            import ac_split_ref as ref
            import ac_crossgrid as compare
            ref.F.mkdir(exist_ok=True)
            for n in (128, 256):
                for steps in (200, 400):
                    ref.calc(3, n, steps)
            compare.grade('bendJfinal1200', {3: compare.build(3)})


if __name__ == '__main__':
    main()
