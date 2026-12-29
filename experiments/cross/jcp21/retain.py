"""Three retention policies conditional on the *same* input state and added columns.
Only the original A group enters the historical PDE paths. No time steps taken.
"""
from study import *
from types import SimpleNamespace
import sdtm_run as D, sdtm_omp as S
from sdtm_run import torch
from src.tools.linear_solve import LeastSquaresSolver
from scipy.linalg import qr
from scipy.linalg.lapack import dormqr
SRC=CROSS/'parent19'
LAM=1.e-20

def check_qr(A,b):
    m=A.shape[1]
    mat=np.vstack((A,np.eye(m)*np.sqrt(LAM)))
    rhs=np.vstack((b,np.zeros((m,1))))
    (packed,tau),_=qr(mat,mode='raw')
    _,work,k=dormqr('L','T',packed,tau,rhs,lwork=-1)
    assert k==0
    y,_,k=dormqr('L','T',packed,tau,rhs,lwork=int(work[0]))
    assert k==0
    return float(np.sum(y[m:]**2))

def stream(name,i,salt):
    return int.from_bytes(hashlib.sha256(f'jcp21/{name}/{i}/{salt}'.encode()).digest()[:8],'little')%(2**63-1)

def refit(z,b,W,B,validate):
    h=torch.nn.functional.linear(z,W,B).tanh()
    A=torch.cat([h,torch.ones_like(b)],1)
    # New solver for every fit. The retained-block projection is invalid in B/C.
    solver=LeastSquaresSolver(cache=True,rcond=0.)
    co,_,_=solver.solve(A,b,weight=LAM)
    assert solver._factor[0]=='qr' and solver.stats['factorizations']==1
    err=torch.nn.functional.linear(h,co[:-1].T,co[-1])-b
    ss=float(err.square().sum())
    reg=LAM*float(co.square().sum())
    out=dict(J=ss+reg,mse=ss/b.numel(),penalty=reg)
    assert out['J']>0 and math.isfinite(out['J'])
    if validate:
        cpu=check_qr(A.cpu().numpy(),b.cpu().numpy())
        out['rel_check']=abs(out['J']/cpu-1)
        assert out['rel_check']<.003,out
    return out

@torch.no_grad()
def runner(t,raw):
    tic=time.perf_counter()
    name=t['id']
    state=read(SRC/(name+'.json'))
    assert state['draws']==64 and state['frozen_sha']==digest(SRC/(name+'.npz'))
    p=read(SRC/(state['case']+'.json'))['config']
    tr=D.setup(p,raw,D.Record(raw,p,3600,1.e20,True),'cuda',steps=7)
    ev=tr.feature_evolver
    assert p['net']=='tanh' and ev.elite_keep_ratio==ev.parent_temperature==ev.local_ratio==1
    assert ev.shock_ratio==0 and ev.mutation_scale==ev.bias_mutation_scale==p['sigma']
    with np.load(SRC/(name+'.npz'),allow_pickle=False) as d:
        z,w,a,c,b=[torch.as_tensor(d[k],device='cuda') for k in ('z','w','a','c','target')]
        ids=d['ids'].tolist()
    H=SimpleNamespace(weight=w,bias=a)
    k=len(ids);m=len(w)
    assert m==500 and 0<k<m and len(set(ids))==k==state['kept']
    assert z.dtype==w.dtype==a.dtype==b.dtype==torch.float64 and b.shape==(4097,1)
    rW=w[ids];rB=a[ids];scores=c[ids].abs()
    q=scores.float()
    assert torch.isfinite(q).all() and q.sum()>0
    q=q/q.sum()
    scaleW=ev._weight_scale(rW,w);scaleB=ev._bias_scale(rB,a)
    np.testing.assert_allclose(scaleW.cpu().numpy(),rW.cpu().numpy().std(0)*p['sigma'],rtol=1e-12)
    np.testing.assert_allclose(scaleB,p['sigma']*max(.001,rB.cpu().numpy().std(),a.cpu().numpy().std()),rtol=1e-12)
    j0=refit(z,b,w,a,True)['J']
    jr=refit(z,b,rW,rB,True)['J']
    assert abs(j0/state['J_pre']-1)<.002 and abs(jr/state['J_retained']-1)<.002
    assert 0<j0<=jr<=1.e4*j0
    old=torch.cuda.default_generators[z.device.index]
    out=[]
    with torch.random.fork_rng(devices=[z.device.index]):
        for i in range(t['draws']):
            checkstop(raw)
            seed=state['stream']*2**20+i
            old.manual_seed(seed)
            W,B,plan=ev._mixed_evolve_hidden_layer(H,ids,scores)
            assert plan['exact_keep']==k and plan['local']==m-k
            assert torch.equal(W[:k],rW) and torch.equal(B[:k],rB)
            # Verify the SDTM re-draw law against its native fused implementation.
            if i==0:
                old.manual_seed(seed)
                parent=torch.multinomial(q,m-k,replacement=True)
                assert torch.equal(W[k:],rW[parent]+torch.randn_like(rW[parent])*scaleW)
                assert torch.equal(B[k:],rB[parent]+torch.randn_like(rB[parent])*scaleB)
            g=torch.Generator(device=z.device).manual_seed(stream(name,i,'noise'))
            h=torch.Generator(device=z.device).manual_seed(stream(name,i,'parent'))
            dw=torch.randn(rW.shape,dtype=w.dtype,device=w.device,generator=g)*scaleW
            db=torch.randn(rB.shape,dtype=a.dtype,device=a.device,generator=g)*scaleB
            parents=torch.multinomial(q,k,replacement=True,generator=h)
            assert bool((dw.norm(dim=1)>0).all())
            child=stamp(torch.column_stack((W[k:],B[k:])).cpu().numpy())
            rec=dict(i=i,stream=seed,child=child,parents=int(parents.unique().numel()))
            for mode,U,V in [('A',rW,rB),('B',rW+dw,rB+db),('C',rW[parents]+dw,rB[parents]+db)]:
                X=W.clone();Y=B.clone()
                X[:k]=U;Y[:k]=V
                assert torch.equal(X[k:],W[k:]) and torch.equal(Y[k:],B[k:])
                rec[mode]=refit(z,b,X,Y,i==0)
            ja=rec['A']['J']
            rec['hist_rel']=abs(ja/state['outcomes']['weighted'][i][0]-1)
            assert rec['hist_rel']<.002 and ja<=(1+1e-6)*jr,rec
            out.append(rec)
    assert len(set(v['child'] for v in out))==len(out)
    return dict(status='ok',seconds=time.perf_counter()-tic,case=state['case'],problem=p['problem'],seed=p['seed'],
                phase=state['phase'],step=state['step'],frozen=state['frozen_sha'],j0=j0,jr=jr,p=k,sigma=p['sigma'],samples=out)

def main(key):
    assert key in ('retain_check','retain')
    names=sorted(f.stem for f in SRC.glob('*_omp_*.npz'))
    assert len(names)==27
    values=[stream(name,i,salt) for name in names for i in range(64) for salt in ('noise','parent')]
    assert len(values)==len(set(values))
    tests=dict(solver=D.P.verify_solver(),device=torch.cuda.get_device_name(),torch=torch.__version__,lam=LAM)
    if key=='retain_check':names=[names[0],names[10],names[20]]
    plan=[dict(id=name,draws=2 if key=='retain_check' else 64) for name in names]
    if key=='retain':
        assert read(RESULTS/'retain_check'/'manifest.json')['status']=='complete'
    campaign(key,[D.__file__,S.__file__,Path(__file__).resolve()],plan,tests,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
