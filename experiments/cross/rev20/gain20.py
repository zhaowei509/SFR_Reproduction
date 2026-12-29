"""Replay the native draws, then measure the sample bound independently by
orthogonal transformations on the retained and replacement columns."""
from study import *
from types import SimpleNamespace
import sdtm_run as D, sdtm_omp as S
from sdtm_run import torch
from src.tools.linear_solve import LeastSquaresSolver
from scipy.linalg import qr,solve
from scipy.linalg.lapack import dormqr
LAM=1.e-20
ORIG=CROSS/'parent19'
def eliminate(h):
    (packed,tau),_=qr(h,mode='raw',check_finite=False)
    def tail(y):
        _,work,i=dormqr('L','T',packed,tau,y,lwork=-1)
        assert not i
        data,_,i=dormqr('L','T',packed,tau,y,lwork=int(work[0]))
        assert not i
        return data[h.shape[1]:,:]
    return tail
def extend(v,n):
    return np.vstack([v,np.zeros((n,v.shape[1]))])
def ridge(h,b,lam=LAM):
    m=h.shape[1]
    return np.sum(eliminate(np.vstack([h,np.eye(m)*np.sqrt(lam)]))(extend(b,m))**2)
def realized(r,w,lam=LAM):
    s=w.shape[1]
    scale=np.sqrt(np.sum(w**2,0)+lam)
    Z=w/scale
    t=Z.T@r
    G=Z.T@Z
    # beta=Z.T v, found in the smaller column space. Check the identity
    # independently in the projected least-squares problem.
    beta=solve(np.eye(s)+(1-1/s)*G,t,assume_a='pos',check_finite=False)
    cert=float(t@beta)
    variance=float(np.diag(G)@(beta**2) - beta@(G@beta)/s)
    alpha=beta/scale
    residual=r-w@alpha
    trial=float(r@r-residual@residual-lam*(alpha@alpha))
    assert variance>=-1.e-13*(r@r) and abs(trial-cert-variance)<1.e-11*(r@r)
    return cert,float(t@t/s),variance,trial
def preflight():
    gen=np.random.default_rng(2031)
    for s in [1,3,15]:
        w=gen.normal(size=(28,s));r=gen.normal(size=28);lam=.01
        a,marg,spread,trial=realized(r,w,lam)
        Z=w/np.sqrt(np.sum(w**2,0)+lam)
        c=Z@Z.T/s
        cert=s*r@c@np.linalg.solve(np.eye(len(r))+(s-1)*c,r)
        gain=r@r-ridge(w,r[:,None],lam)
        np.testing.assert_allclose(a,cert,rtol=1.e-12)
        if s==1:np.testing.assert_allclose(a,gain,rtol=1.e-10)
        vec=np.linalg.solve(np.eye(len(r))+(s-1)*c,r)
        direct=((Z*(Z.T@vec)-(c@vec)[:,None])**2).sum()
        np.testing.assert_allclose(direct,spread,atol=1.e-13,rtol=1.e-10)
        assert a<=trial+1.e-11 and trial<=gain+1.e-11
    return 'sample formula and variance identity checked in the full and column coordinates, including s=1'
@torch.no_grad()
def run(t,raw):
    start=time.perf_counter()
    state=read(ORIG/(t['state']+'.json'))
    p=read(ORIG/(state['case']+'.json'))['config']
    assert state['draws']==64 and state['frozen_sha']==digest(ORIG/(t['state']+'.npz'))
    tr=D.setup(p,raw,D.Record(raw,p,3600,1.e20,True),'cuda',steps=7)
    ev=tr.feature_evolver
    assert ev.parent_temperature==ev.elite_keep_ratio==ev.local_ratio==1
    with np.load(ORIG/(t['state']+'.npz')) as data:
        z,w,a,c,b=[torch.as_tensor(data[k],device='cuda') for k in ('z','w','a','c','target')]
        ids=data['ids'].tolist()
    assert z.dtype==torch.float64 and len(ids)==state['kept'] and p['net']=='tanh'
    H=SimpleNamespace(weight=w,bias=a)
    n,m=len(b),len(w)
    k=len(ids);s=m-k
    assert m==500 and 0<k<m
    truth=b.cpu().numpy()
    hidden=lambda W,B:torch.nn.functional.linear(z,W,B).tanh()
    X=hidden(w,a).cpu().numpy()
    old=np.column_stack((X,np.ones(n)))
    keep=old[:,ids+[m]]
    project=eliminate(np.vstack([keep,np.eye(k+1)*np.sqrt(LAM)]))
    r=project(extend(truth,k+1)).ravel()
    jr=r@r
    j0=ridge(old,truth)
    assert abs(j0/state['J_pre']-1)<.002 and abs(jr/state['J_retained']-1)<.002
    assert jr>j0>0
    scores=c[ids].abs()
    gen=torch.cuda.default_generators[z.device.index]
    solver=LeastSquaresSolver(cache=True)
    samples=[]
    with torch.random.fork_rng(devices=[z.device.index]):
        for i in range(t['draws']):
            checkstop(raw)
            seed=state['stream']*2**20+i
            gen.manual_seed(seed)
            W,B,plan=ev._mixed_evolve_hidden_layer(H,ids,scores)
            assert plan['exact_keep']==k and plan['local']==s
            assert torch.equal(W[:k],w[ids]) and torch.equal(B[:k],a[ids])
            h=hidden(W,B)
            A=torch.cat([h,torch.ones_like(b)],1)
            co,_,_=solver.solve(A,b,weight=LAM)
            assert solver._factor[0]=='qr'
            e=torch.nn.functional.linear(h,co[:-1].T,co[-1])-b
            jgpu=float(e.square().sum()+LAM*co.square().sum())
            archived=state['outcomes']['weighted'][i][0]
            assert abs(jgpu/archived-1)<.002,(jgpu,archived)
            new=h[:,k:].cpu().numpy()
            Wp=project(extend(new,k+1))
            cert,marg,spread,trial=realized(r,Wp)
            jp=ridge(Wp,r[:,None])
            assert abs(jp/jgpu-1)<.003,(jp,jgpu)
            if i==0:
                check=ridge(np.hstack((keep,new)),truth)
                assert abs(jp/check-1)<.003,(jp,check)
            a1=marg/jr
            upper=s*a1/(1+(s-1)*a1)
            gain=jr-jp
            assert gain>0 and 0<=cert<=gain*(1+1.e-9) and cert/jr<=upper+1.e-10
            assert cert-1.e-10*jr<=trial<=gain+1.e-10*jr
            samples.append(dict(i=i,stream=seed,jp=jp,native=jgpu,archive=archived,lower=cert,
                variance=spread,trial=trial,tighter=(cert+spread)/gain,
                improved_certificate=bool(cert+spread>jr-j0),
                gain=gain,coverage=cert/gain,alpha=a1,upper=upper,improve=bool(jp<j0),
                certified=bool(cert>jr-j0)))
    return dict(status='ok',seconds=time.perf_counter()-start,j0=j0,jr=jr,discard=1-j0/jr,
                need=(jr-j0)/(jr+(s-1)*j0),s=s,problem=p['problem'],p=k,step=state['step'],
                case=state['case'],phase=state['phase'],frozen=state['frozen_sha'],
                original=digest(ORIG/(t['state']+'.json')),samples=samples)
def main(key):
    assert key in ('gain','gain_check')
    tests=dict(solver=D.P.verify_solver(),code=preflight(),cuda=torch.cuda.get_device_name())
    states=[x.stem for x in sorted(ORIG.glob('*_omp_*.npz'))]
    assert len(states)==27
    plan=[dict(id=name,state=name,draws=64 if key=='gain' else 2) for name in states]
    campaign(key,[D.__file__,S.__file__,Path(__file__).resolve()],plan,tests,run)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
