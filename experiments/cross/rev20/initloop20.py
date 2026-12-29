"""Diagnostic for the advection error floor. Change only how the initial data are fitted.
There is no access to later reference profiles in the update rule."""
from study import *
import advqr20 as A
from initial20 import HELD
from sdtm_run import torch
CAP=20

def task(seed,N):
    return dict(A.config(seed,N,'scaled'),gap=1,id=f'ready_{seed}_{N}',cap=CAP,
                control=f'h{seed}_open_8000',paired=f'h{seed}_scaled_{N}')

def with_initial(t,raw,short=False):
    source=RESULTS/'confirmation'
    ref=read(source/(t['paired']+'.json'))
    ctrl=read(source/(t['control']+'.json'))
    original=A.D.setup
    state={}
    def setup(p,*a,**kw):
        tr=original(p,*a,**kw)
        assert p['gap']==1 and p['eval_n']==8192 and p['width']==500 and p['tau']==t['tau']
        assert {k for k,v in p.items() if ref['config'][k]!=v}=={'id'}
        ev=tr.feature_evolver
        pre=tr.pretrain
        old=ev.should_refresh
        def allow(step,current_loss=None):
            if step==0:return float(current_loss)>p['tau']
            return old(step,current_loss=current_loss)
        def begin(*args,**opts):
            pre(*args,**opts)
            assert tr.t==0 and tr.weight==1.e-20 and not tr.refresh_history
            with torch.no_grad():
                y=tr.target.clone()
                x=tr.X.new_tensor(-1+(np.arange(8192)+.5)/4096)[:,None]
                def ident0():
                    return A.D.P.fingerprint(tr.model,include_output=False),stamp(tr.model(x).cpu().numpy().ravel())
                first=ident0()
                assert first==(ctrl['initial'],ctrl['initial_u'])
                losses=[float((tr.value-y).square().mean())]
                state.update(initial=first[0],initial_u=first[1],before=losses[0])
                assert losses[0]==ref['init_compare']['before'] and losses[0]>p['tau']
                for j in range(t['cap']):
                    if losses[-1]<=p['tau']:break
                    if j:tr.trainloss[-1]=float(tr.compute_loss())
                    assert float(tr.trainloss[-1])==losses[-1]
                    info=tr.maybe_refresh_features(log=False)
                    assert info is not None and info['step']==0 and torch.equal(tr.target,y)
                    assert len(tr.refresh_history)==j+1
                    losses.append(float((tr.value-y).square().mean()))
                    assert losses[-1]==info['post_refresh_loss'] and losses[-2]==info['pre_refresh_loss']
                    if j==0:
                        matched=ident0()
                        assert matched==(ref['initial'],ref['initial_u'])
                        assert losses[-1]==ref['init_compare']['after']
                        assert info['elite_count']==ref['events'][0][3]
                        state.update(after=losses[-1],first=matched[0],first_u=matched[1])
                state.update(losses=losses,achieved=losses[-1]<=p['tau'],rounds=len(losses)-1)
                assert state['achieved'] or state['rounds']==CAP
                assert all(np.isfinite(losses)) and len(losses)>1
        ev.should_refresh=allow
        tr.pretrain=begin
        return tr
    A.D.setup=setup
    try:
        if short:
            (r,data,tr),log,d,obs,dx,_=A.integrate(raw,A.params(t),True)
            assert len(data['loss'])==8 and len(d['mse'])==8
            assert np.isfinite(data['u']).all()
            z,T=A.F.propagator(t['steps'])
            checks=[float(np.linalg.norm(d['g'][j]-T(d['u'],j))) for j in range(1,8)]
            assert max(checks)<1.e-8,checks
            return dict(rounds=state['rounds'],match=True,maximum=max(checks),achieved=state['achieved'])
        r=A.runner(t,raw)
    finally:A.D.setup=original
    assert r['status']=='completed'
    k=state['rounds']
    assert r['events'][0]==ref['events'][0]
    assert k==sum(u[0]==0 for u in r['events'])
    assert r['propagation']['counts'][3]==r['updates']-k and r['propagation']['counts'][2]==0
    assert r['solver']['solves']==t['steps']+1+r['updates']
    assert all(e[1]>t['tau'] for e in r['events'])
    for idx,e in enumerate(r['events'][:k]):assert e[1:3]==state['losses'][idx:idx+2]
    r['init_compare']=state
    return r

def main(key):
    assert key in ('ready','trial_ready')
    out,raw=folder(key)
    ref=RESULTS/'confirmation/manifest.json'
    assert read(ref)['status']=='complete'
    config=A.S.configure
    def configure(*a,**kw):
        cfg=config(*a,**kw)
        cfg.set('optim.linear_solver.rcond',0.)
        return cfg
    A.S.configure=configure
    init=A.params
    def tested(t):
        return dict(init(t),eval_n=8192,gap=1)
    A.params=tested
    tests=A.smoke(raw)
    tests.update(rcond=0.,control=digest(ref))
    class Locations:
        def __truediv__(self,name):return out if name=='advection_qr' else RESULTS/name
    A.RESULTS=Locations()
    tests['first']=with_initial(task(HELD[0],8000),raw,True)
    print('initial replay, RK4 and BDF checks',tests['first'],flush=True)
    if key=='trial_ready':return
    plan=[task(s,N) for s in HELD for N in [1000,2000,4000,8000]]
    assert len({t['id'] for t in plan})==20
    import initial20 as I
    campaign(key,[m.__file__ for m in (A,A.D,A.S,A.O,A.F,I)]+[Path(__file__).resolve()],
             plan,tests,with_initial)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
