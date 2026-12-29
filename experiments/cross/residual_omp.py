"""Optional variable-length OMP. Replace K and the copy fraction by the loss of the retained fit.

The augmented least-squares problem is shared with SDTM. Stop once the cost of deleting
the remaining atoms is no larger than eta times the cost of the original fit. Keep every
selected atom and perturb draws from the same list. There is no post-fit acceptance test.
"""
from pathlib import Path
import sys,os,time,math,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
if __name__=='__main__' and 'cpu' in sys.argv:os.environ['CUDA_VISIBLE_DEVICES']='-1'
from sdtm_omp import torch,np,SimpleNamespace
import sdtm_run as D
from threadpoolctl import threadpool_limits

def prefix(A,y,limit):
    a=np.asfortranarray(A)
    v=y.copy()
    m=len(y)-1
    assert a.shape==(m+1,m+1) and limit>=0
    norm=np.sqrt(np.einsum('ij,ij->j',a,a))
    if not (np.isfinite(y).all() and np.isfinite(norm).all() and np.all(norm>0)):
        raise FloatingPointError('invalid reduced system')
    scale=1/norm
    Z=np.empty_like(a,order='F')
    order=[]
    index=m
    for j in range(m+1):
        z=a[:,index].copy()
        if j:
            B=Z[:,:j]
            z-=B@(B.T@z)
            z-=B@(B.T@z)
        length=np.sqrt(z@z)
        if not length>np.finfo(float).eps*max(1.,norm[index]):
            raise FloatingPointError('dependent column')
        z/=length
        Z[:,j]=z
        v-=z*(z@v)
        scale[index]=0.
        extra=float(v@v)
        if j==m or (j>0 and extra<=limit):break
        scores=np.abs(a.T@v)*scale
        scores[scale==0]=-1
        index=int(np.argmax(scores))
        order.append(index)
    return order,extra

def enable(tr,p,log):
    if not p['backend'].startswith('relative'):return tr
    assert p['arm']=='omp' and p['keep']==1 and p['K']==p['width']
    ratio=float(p['backend'][len('relative'):])
    assert ratio>0
    ev=tr.feature_evolver
    @torch.no_grad()
    def choose(dictionary,target,n_nonzero,tol=None,normalize_columns=True,initial_support=None):
        mode,Q,R=tr.linear_solver._factor
        m=R.shape[1]-1
        assert mode=='qr' and n_nonzero==m+1 and normalize_columns and initial_support==[m]
        tic=time.perf_counter()
        y=Q.T@target
        J0=float((target-Q@y).square().sum())
        ids,g=prefix(R.cpu().numpy(),y[:,0].cpu().numpy(),J0*ratio)
        ev.selector_seconds+=time.perf_counter()-tic
        log.append((tr.t,len(ids),J0,g))
        return SimpleNamespace(support=[m]+ids,residual_norm=None)
    ev.omp_solver=choose
    return tr

def bind():
    base=D.setup
    run=D.run
    measurements=[]
    def setup(p,*args,**kw):
        return enable(base(p,*args,**kw),p,measurements)
    def solve(d,p,*args,**kw):
        measurements.clear()
        row=run(d,p,*args,**kw)
        if isinstance(row,dict) and p['backend'].startswith('relative'):
            assert row['updates']==len(measurements)
            if measurements:
                t,k,j,g=np.array(measurements).T
                assert (k<=p['width']).all() and np.isfinite(g).all()
                row.update(avg_kept=float(k.mean()),low_kept=int(k.min()),high_kept=int(k.max()),
                    unchanged=int((k==p['width']).sum()),max_omitted=float((g/np.maximum(j,1.e-300)).max()))
        return row
    D.setup=setup
    D.run=solve

def check(device):
    from select_cols import select
    gen=np.random.default_rng(721)
    A=gen.normal(size=(102,41))
    b=gen.normal(size=102)
    Q,R=np.linalg.qr(A,mode='reduced');y=Q.T@b
    before=np.linalg.norm(b-Q@y)**2
    def cost(ids):
        B=A[:,[40]+ids]
        return np.linalg.norm(b-B@np.linalg.lstsq(B,b,rcond=None)[0])**2
    for eta in (.01,.25,1.):
        order,extra=prefix(R,y,before*eta)
        np.testing.assert_allclose(cost(order)-before,extra,atol=5e-13)
        assert order==list(select(R,y,len(order))) and extra<=before*eta
        if len(order)>1:assert cost(order[:-1])-before>before*eta
    d=D.here/'short_prefix';d.mkdir(exist_ok=True)
    stats={}
    for prob in ('burgers','ac','transport'):
        p=D.parameters('prefix_'+prob,problem=prob,n=513,width=120,K=120,tau=0.,gap=3,
            seed=75956,keep=1.,backend='relative1',sigma=.08)
        log=[]
        original=D.setup
        D.setup=lambda p,*a,**kw:enable(original(p,*a,**kw),p,log)
        try:row,u,tr=D.run(d,p,device,steps=6)
        finally:D.setup=original
        assert [r[0]for r in log]==[1,4]
        assert all(j>=g or k==120 for _,k,j,g in log)
        assert all(t['elite_count']==k for t,(_,k,_,_) in zip(tr.refresh_history,log))
        stats[prob]=[r[1] for r in log]
    return stats
if __name__=='__main__':
    action,n=sys.argv[1:3]
    with threadpool_limits(limits=1):
        if action=='check':print(json.dumps(check(n)))
        else:
            if action=='plane':
                import sdtm2_run
                sdtm2_run.bind()
            bind()
            if action=='cpu':
                import cpu_lane
                cpu_lane.main(n)
            elif action in ('cuda','plane'):D.main(n)
            else:raise ValueError(action)
