"""Exploratory comparison. Tie the permitted loss of the retained fit to the
existing update threshold rather than the provisional least-squares minimum.
The SDTM step, trigger, parent sampling, QR pursuit and refit are unchanged.
"""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import residual_omp as R
from residual_omp import torch,np,D,SimpleNamespace,threadpool_limits

def criterion(p):
    assert p['arm']=='omp' and p['keep']==1 and p['K']==p['width']
    assert p['backend'].startswith('trigger')
    eta=float(p['backend'][7:])
    assert eta>0 and p['tau']>0
    return eta*p['n']*p['tau']

def enable(tr,p,obs):
    limit=criterion(p)
    ev=tr.feature_evolver
    @torch.no_grad()
    def choose(dictionary,target,n_nonzero,tol=None,normalize_columns=True,initial_support=None):
        mode,Q,A=tr.linear_solver._factor
        m=p['width']
        assert mode=='qr' and n_nonzero==m+1 and normalize_columns and initial_support==[m]
        assert dictionary is tr.linear_solver._augmented and len(target)==p['n']+m+1
        t=time.perf_counter()
        y=Q.T@target
        order,deleted=R.prefix(A.cpu().numpy(),y[:,0].cpu().numpy(),limit)
        ev.selector_seconds+=time.perf_counter()-t
        assert len(order)==m or deleted<=limit
        obs.append((tr.t,len(order),deleted/limit))
        return SimpleNamespace(support=[m]+order,residual_norm=None)
    ev.omp_solver=choose
    return tr

def bind():
    R.bind()
    old_setup,old_run=D.setup,D.run
    trace=[]
    def setup(p,*a,**kw):
        tr=old_setup(p,*a,**kw)
        return enable(tr,p,trace) if p['backend'].startswith('trigger')else tr
    def run(d,p,*a,**kw):
        trace.clear()
        row=old_run(d,p,*a,**kw)
        if isinstance(row,dict)and p['backend'].startswith('trigger'):
            assert row['updates']==len(trace)
            if trace:
                t,k,reached=np.array(trace).T
                assert np.array_equal(k,[u[-1]for u in row['events']])
                row.update(low_kept=int(k.min()),avg_kept=float(k.mean()),high_kept=int(k.max()),
                           unchanged=int((k==p['width']).sum()),largest_fraction=float(reached.max()))
        return row
    D.setup=setup
    D.run=run

def check(device):
    rng=np.random.default_rng(876412)
    A=rng.normal(size=(220,81));b=rng.normal(size=220)
    Q,T=np.linalg.qr(A,mode='reduced');y=Q.T@b
    p=D.parameters('train',n=220,width=80,K=80,keep=1,backend='trigger9999',tau=1.e-5)
    limit=criterion(p)
    assert abs(limit-21.9978)<1.e-10
    order,extra=R.prefix(T,y,limit)
    def best(ids):
        B=A[:,[80]+list(ids)]
        return np.linalg.norm(b-B@np.linalg.lstsq(B,b,rcond=None)[0])**2
    small=best(range(80))
    assert 1<len(order)<80 and best(order)-small<=limit<best(order[:-1])-small
    np.testing.assert_allclose(best(order)-small,extra,atol=2e-12,rtol=0)
    d=D.here/'short_trigger';d.mkdir(exist_ok=True)
    out={}
    for i,(pr,net) in enumerate((('burgers','ms'),('ac','gaussian'),('transport','tanh'))):
        p=D.parameters('test_'+pr,problem=pr,net=net,n=513,width=120,K=120,keep=1,backend='trigger1e14',
            tau=1.e-35,gap=3,seed=30427+i,sigma=.07)
        log=[]
        old=D.setup
        D.setup=lambda p,*a,**kw:enable(old(p,*a,**kw),p,log)
        try:row,u,tr=D.run(d,p,device,steps=6)
        finally:D.setup=old
        assert [v[0]for v in log]==[1,4],(pr,net,log)
        assert all(k==x['elite_count'] and (k==120 or f<=1) for (_,k,f),x in zip(log,tr.refresh_history))
        out[net]=log
    return out
if __name__=='__main__':
    act,name=sys.argv[1:3]
    with threadpool_limits(limits=1):
        if act=='check':
            print('previous',json.dumps(R.check(name)))
            print('trigger',json.dumps(check(name)))
        elif act=='cuda':
            bind()
            D.main(name)
        else:raise ValueError(act)
