"""Native solver comparison. Do not interpret as an ablation of the adaptive step."""
from study import *
import sdtm_run as D, sdtm_omp as S,residual_omp as O,reference
import ddad as A
from src.utils import Config
from scipy.special import roots_legendre
import platform,scipy
import torch
DEV=[541221,541222]
FINAL=[541231,541232,541233,541234,541235]
class Measure(D.Record):
    def on_epoch_begin(self):
        if self.trainer.t%200==0:
            checkstop(self.d)
            if time.perf_counter()-self.start>self.limit:raise TimeoutError(self.trainer.t)
    def on_eval_begin(self):
        t=A.now()
        super().on_eval_begin()
        self.predict+=A.now()-t
        if self.trainer.t==0:self.init=A.now()
def sfr(t,raw,trial=False):
    p=D.parameters(t['id'],seed=t['seed'],width=500,K=500,keep=1.,backend='relative9999',
                   tau=1.e-21,gap=20,sigma=.06)
    rec=Measure(raw,p,900,1.e30,False)
    rec.predict=0.
    original=Config.save
    Config.save=lambda *args,**kw:None # suppress the framework's YAML writes
    t0=A.now()
    try:tr=D.setup(p,raw,rec,device='cuda',steps=5 if trial else None)
    finally:Config.save=original
    linear=[0.]
    solve=tr.linear_solver.solve
    def measured(*a,**k):
        start=A.now()
        v=solve(*a,**k)
        linear[0]+=A.now()-start
        return v
    tr.linear_solver.solve=measured
    tr.train(log=False)
    sec=A.now()-t0
    log=tr.refresh_history
    assert tr.completed_steps==(5 if trial else 10000)
    assert not tr.linear_solver.stats['svd_fallbacks']
    if trial:return 'SFR 5 steps passed'
    assert tr.linear_solver.stats['solves']==10001+len(log) and tr.weight==1.e-20
    assert len(rec.U)==101 and tr.pde.stepper.method=='bdf4-2'
    state=np.array(rec.states)
    np.testing.assert_allclose(state[:,0],np.arange(101)/100.,atol=1.e-13,rtol=0.)
    events=[[u['step'],u['pre_refresh_loss'],u['post_refresh_loss'],u['elite_count']] for u in log]
    assert all(x[1]>p['tau'] and 1<=x[3]<=500 for x in events)
    assert min(np.diff([x[0] for x in events]))>=20
    return dict(status='completed',seconds=sec,updates=len(log),initial=rec.initial,
            events=events,config=p,solver=tr.linear_solver.stats,timings=dict(**tr.timer,init=rec.init-t0,
            test=rec.predict,linear=linear[0],selection=sum(x['selection_and_completion_s'] for x in log))),np.array(rec.U),state
def validate(raw,formal):
    tests=A.check()
    tests.update(reference.audit_truth())
    z,w=roots_legendre(450)
    theta=np.pi*(np.array([-1.,1.])[:,None,None]+13*z*np.sqrt(4*A.nu*np.linspace(0,1,101))[:,None])
    f=w*np.exp(-(13*z)**2-50*np.cos(theta))
    tests['endpoint']=float(abs((np.sin(theta)*f).sum(2)/f.sum(2)).max())
    assert tests['endpoint']<1.e-14
    tests.update(solver=D.P.verify_solver(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                 cpu=platform.processor(),scipy=scipy.__version__,numpy=np.__version__,options=A.OPTIONS)
    if formal:
        tests['sfr']=sfr(dict(id='warmup',seed=DEV[0]),raw,True)
        # Also prime the pivoted QR, matrix and GPU least squares kernels.
        A.eq(A.uniform(1500),A.draw(DEV[1],700),4.,.001,1.,A.OPTIONS)
        torch.linalg.lstsq(torch.randn(2200,700,dtype=torch.float64,device='cuda'),torch.ones(2200,1,dtype=torch.float64,device='cuda'),driver='gels')
        A.now()
    return tests
def runner(t,raw):
    try:
        r,u,path=(sfr if t['solver']=='sfr' else A.run)(t,raw)
    except (FloatingPointError,TimeoutError,D.P.NumericalFailure) as e:
        return dict(status='failed',message=repr(e))
    assert u.shape==(101,4096) and np.isfinite(u).all()
    y=reference.truth('burgers',4096)
    e2=((u-y)**2).sum(1)
    q2=(y*y).sum(1)
    W=np.ones(101);W[[0,100]]=.5
    est=float(np.sqrt((W@e2)/(W@q2)))
    assert abs(np.linalg.norm((u-y)*np.sqrt(W[:,None]))/np.linalg.norm(y*np.sqrt(W[:,None]))/est-1)<1.e-11
    file=raw/(t['id']+'.npz')
    np.savez(file,u=u,path=path)
    r.update(raw_sha=digest(file),est=est,err2=e2,den2=q2,final=np.sqrt(e2[-1]/q2[-1]),
             grid_l2=math.sqrt(e2.sum()/q2.sum()),peak=np.sqrt(max(e2/q2)))
    if t['solver']=='ddad':
        r.update(path=path.tolist())
        print('DDAD r/rank',r['final_r'],r['rank'],'time',r['timings'],flush=True)
    return r
def main(key):
    formal=key.startswith('compare')
    assert key.startswith('devad') or formal
    O.bind()
    _,raw=folder(key)
    tests=validate(raw,formal)
    print('checks',tests['fd'],tests['gradient'],tests['endpoint'],tests['local_errors'],flush=True)
    if formal:
        previous=read(RESULTS/('devad'+key[7:])/'manifest.json')
        assert previous['status']=='complete' and previous['tests']['options']==A.OPTIONS
        assert all(x['status']=='completed' for x in previous['runs'])
        assert read(RESULTS/'sigma_front'/'manifest.json')['status']=='complete'
        pairs=[(s,q,1000 if q=='ddad' else 10000) for j,s in enumerate(FINAL) for q in (('ddad','sfr') if j%2==0 else ('sfr','ddad'))]
    else:pairs=[(s,'ddad',n) for s in DEV for n in (500,1000)]
    ts=[dict(id=f'{q}_{s}_{n}',solver=q,seed=s,N=n) for s,q,n in pairs]
    campaign(key,[m.__file__ for m in (D,S,O,A,reference)]+[__file__],ts,tests,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
