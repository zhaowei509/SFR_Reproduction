"""Independent check of every accepted prefix in the two equal-tolerance trials.
Replay observations never enter a fit or a timer used in the manuscript."""
from study import *
from scipy.linalg import qr
from scipy.linalg.lapack import dormqr
def audit(A,b,L):
    # One ordered Householder QR on the full augmented problem. For each prefix
    # the unused entries of Q^T b give its norm without subtracting two energies.
    m=A.shape[1]-1
    n=A.shape[0]-m-1
    keep=L['ids'];p=len(keep)
    assert p==len(set(keep))==L['p'] and p>=1 and min(keep)>=0 and max(keep)<m
    assert b.shape==(len(A),) and not np.any(b[n:])
    assert np.count_nonzero(A[n:])==m+1 and np.all(A[n:].diagonal()==1.e-10)
    rest=sorted(set(range(m))-set(keep))
    (raw,tau),R=qr(A[:,[m]+keep+rest],mode='raw',check_finite=False,overwrite_a=True)
    v=b.reshape(-1,1)
    _,w,i=dormqr('L','T',raw,tau,v,lwork=-1)
    assert i==0
    y,_,i=dormqr('L','T',raw,tau,v,lwork=int(w[0]))
    assert i==0
    tail=np.cumsum(y[:,0][::-1]**2)[::-1][1:m+2]
    assert len(tail)==m+1 and 0<tail[-1]<=tail[0]
    def cuts(j):
        values=np.sqrt(tail/j)
        ok=np.flatnonzero(values[1:]<=100)+1
        return dict(previous=values[p-1],current=values[p],first=int(ok[0]) if len(ok) else None,
                    passed=bool(len(ok) and ok[0]==p))
    return dict(step=L['step'],p=p,J=tail[-1],J0=L['j0'],previous=L['before'],current=L['after'],
                shared=cuts(L['j0']),independent=cuts(tail[-1]))
def preflight():
    gen=np.random.default_rng(20261220)
    n=95;m=19
    H=gen.normal(size=(n,m+1))
    target=H[:,[m,3,10,1]]@np.arange(4.)+.00001*gen.normal(size=n)
    A=np.vstack((H,1.e-10*np.eye(m+1)))
    b=np.r_[target,np.zeros(m+1)]
    def direct(ids):
        x=A[:,ids]
        return np.linalg.norm(x@np.linalg.lstsq(x,b,rcond=None)[0]-b)
    J=direct(list(range(m+1)))**2
    a=audit(A,b,dict(ids=[3,10,1],p=3,before=0,after=0,step=1,j0=J))
    assert a['independent']['passed'] and a['shared']['passed']
    for k,x in [('previous',[m,3,10]),('current',[m,3,10,1])]:
        np.testing.assert_allclose(a['shared'][k],direct(x)/np.sqrt(J),rtol=1.e-8)
    np.testing.assert_allclose(J,a['J'],rtol=1.e-8)
    return a
def burg(B,t,raw,states):
    base=B.D.setup
    old=B.select
    active=[]
    def first(*a,**kw):
        tr=base(*a,**kw)
        active.append(tr)
        return tr
    def select(*a,**kw):
        ids,L=old(*a,**kw)
        (tr,)=active
        assert tr.t==L['step'] and tr.weight==1.e-20
        A=tr.linear_solver._augmented.detach().cpu().numpy()
        g=tr.target.detach().cpu().numpy().ravel()
        b=np.r_[g,np.zeros(A.shape[1])]
        states.append(audit(A,b,L))
        return ids,L
    B.D.setup=first
    B.select=select
    try:return B.runner(t,raw)
    finally:B.D.setup=base;B.select=old
def phase(Q,t,raw,states):
    base=Q.P.Basis.fit
    old=Q.select
    last={}
    def fitting(B,g):
        last.update(A=B.A,g=g)
        return base(B,g)
    def select(*a,**kw):
        ids,L=old(*a,**kw)
        m=last['A'].shape[1]
        A=np.vstack([last['A'],1.e-10*np.eye(m)])
        b=np.r_[last['g'],np.zeros(m)]
        states.append(audit(A,b,L))
        return ids,L
    Q.P.Basis.fit=fitting
    Q.select=select
    try:return Q.runner(t,raw)
    finally:Q.P.Basis.fit=base;Q.select=old
def main(key):
    assert key in ('prefix_burg','prefix_phase')
    parent={'prefix_burg':'burg_equal','prefix_phase':'phase_equal'}[key]
    source=RESULTS/parent
    checks=dict(qr=preflight(),control=digest(source/'manifest.json'))
    manifest=read(source/'manifest.json')
    assert manifest['status']=='complete'
    for file,h in manifest['source'].items():assert digest(CROSS.parent/file)==h
    if key=='prefix_burg':
        import burg20 as M
        fun=burg
        checks['solver']=M.D.P.verify_solver()
    else:
        import phase20 as M
        fun=phase
        M.deep.validate_source()
        M.ref=M.A.prep_ref(CROSS/'fem19',False)[.55]
        M.z=M.fem.testpoints(1600,.55,80957)
        checks['fem']=M.ref['sha']
    def runner(t,raw):
        start=time.perf_counter()
        old=read(source/(t['id']+'.json'))
        states=[]
        output=fun(M,t,raw,states)
        assert len(states)==old['updates'] and output['status']==old['status']
        assert output['raw_sha']==old['raw_sha']
        assert json.loads(json.dumps(output['prefixes'],default=ident))==old['prefixes']
        for i,q in enumerate(states):
            if key=='prefix_phase':q['step']=output['prefixes'][i]['step']
            assert q['step']==old['prefixes'][i]['step']
        return dict(id=t['id'],seconds=time.perf_counter()-start,status='ok',updates=len(states),checks=states,
                    raw_sha=output['raw_sha'],prefix_match=True,control=digest(source/(t['id']+'.json')))
    campaign(key,[M.__file__,Path(__file__).resolve()],manifest['plan'],checks,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
