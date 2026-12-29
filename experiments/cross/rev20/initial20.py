"""Exploratory, one additional opportunity to renew at t=0, before RK4.
The control uses m=1, so the availability of the trigger at step 1 is unchanged.
This diagnostic is not a change to the main solver or baseline settings."""
from study import *
import advqr20 as A
import modes20 as F
from sdtm_run import torch
HELD=[887011,887029,887033,887047,887053]
def confirmation():
    assert not set(HELD)&set(A.SEEDS)
    for s in HELD:
        def run(setting,N=8000):
            arm='scaled' if setting=='scaled' else 'base'
            return dict(A.config(s,N,arm),id=f'h{s}_{setting}_{N}',gap=N//200 if setting=='default' else 1,
                        setting=setting,control=f'h{s}_open_8000')
        yield run('default')
        yield run('open')
        yield run('start')
        for n in (1000,2000,4000,8000):yield run('scaled',n)
def main(key):
    assert key in ('initial','confirmation')
    out,raw=folder(key)
    archive=RESULTS/'independent'
    meta=read(archive/'manifest.json')
    assert meta['status']=='complete' and meta['tests']['test']==8192
    config=A.S.configure
    def configure(*a,**kw):
        cfg=config(*a,**kw)
        cfg.set('optim.linear_solver.rcond',0.)
        return cfg
    A.S.configure=configure
    params=A.params
    def tested(t):
        p=params(t)
        p.update(eval_n=8192,gap=t.get('gap',p['gap']))
        return p
    A.params=tested
    checks=A.smoke(raw)
    checks.update(rcond=0.,control=digest(archive/'manifest.json'))
    class Locations:
        def __truediv__(self,name):return out if name=='advection_qr' else RESULTS/name
    A.RESULTS=Locations()
    def runner(t,d):
        if key=='confirmation' and t['setting'] in ('default','open'):
            r=A.runner(t,d)
            assert r['status']=='completed' and r['solver']['solves']==8001+r['updates']
            if t['setting']=='open':
                ref=read(out/(f"h{t['seed']}_default_8000.json"))
                assert {k for k,v in r['config'].items() if v!=ref['config'][k]}=={'id','gap'}
                assert all(ref[k]==r[k] for k in ('initial','initial_u'))
            return r
        control=read((archive if key=='initial' else out)/(t['control']+'.json'))
        original=A.D.setup
        record={}
        def setup(p,*args,**kw):
            tr=original(p,*args,**kw)
            ev=tr.feature_evolver
            should=ev.should_refresh
            pre=tr.pretrain
            def allow(step,current_loss=None):
                if step==0:return float(current_loss)>p['tau']
                return should(step,current_loss=current_loss)
            def initial(*a,**k):
                pre(*a,**k)
                assert tr.t==0 and p['gap']==1 and tr.weight==1.e-20
                with torch.no_grad():
                    init=A.D.P.fingerprint(tr.model,include_output=False)
                    x=tr.X.new_tensor(-1+(np.arange(8192)+.5)/4096)[:,None]
                    before=stamp(tr.model(x).cpu().numpy().ravel())
                    g=tr.target.clone()
                    assert init==control['initial'] and before==control['initial_u']
                    record.update(initial=init,initial_u=before,before=float((tr.value-g).square().mean()))
                tr.maybe_refresh_features(log=False)
                assert torch.equal(tr.target,g)
                assert len(tr.refresh_history)==int(record['before']>p['tau'])
                record.update(after=float((tr.value-g).square().mean()))
            ev.should_refresh=allow
            tr.pretrain=initial
            return tr
        A.D.setup=setup
        try:r=A.runner(t,d)
        finally:A.D.setup=original
        assert r['status']=='completed'
        keys={k for k,v in r['config'].items() if v!=control['config'][k]}
        expected={'id'}
        if t['steps']!=8000:expected.add('steps')
        if t['tau']!=1.e-20:expected.add('tau')
        assert keys==expected,(keys,expected)
        assert r['events'][0][0]==0 and r['solver']['solves']==t['steps']+1+r['updates']
        np.testing.assert_allclose(r['events'][0][1:3],[record['before'],record['after']],rtol=1.e-10,atol=0)
        assert r['propagation']['counts'][3]==r['updates']-1 and r['propagation']['counts'][2]==0
        r['init_compare']=record
        return r
    plan=[dict(A.config(s,8000,'base'),id='start_'+str(s),gap=1,control='test_g'+str(s)+'_m1') for s in A.SEEDS]
    if key=='confirmation':
        plan=list(confirmation())
        assert len(plan)==35 and len({t['id'] for t in plan})==35
    campaign(key,[m.__file__ for m in (A,A.D,A.S,A.O,F)]+[Path(__file__).resolve()],plan,checks,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
