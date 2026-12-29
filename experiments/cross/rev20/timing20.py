"""Same tolerance, same states as the previous fixed-count benchmark.
Timing excludes the independent Householder diagnostics and the PDE replay."""
from study import *
import sdtm_run as D,residual_omp as O,sdtm_omp as S
from sdtm_run import torch
from scipy.linalg import qr
from scipy.linalg.lapack import dormqr
SEEDS=[987745,902468,142378]
METHODS=['gpu','full','reduced']
def cpu(A,b,limit):
    a=np.asfortranarray(A)
    v=b.copy()
    m=a.shape[1]-1
    norms=np.sqrt(np.einsum('ij,ij->j',a,a))
    scale=1/norms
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
        if not length>np.finfo(float).eps*max(1.,norms[index]):raise FloatingPointError('dependent column')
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
    return order
def verify(X,b,ids,j0,offset):
    m=X.shape[1]-1
    assert len(ids)==len(set(ids)) and len(ids)>0 and min(ids)>=0 and max(ids)<m
    # One independent Householder QR yields the costs of all prefixes.
    (packed,tau),_=qr(X[:,[m]+ids],mode='raw',check_finite=False)
    v=b.reshape(-1,1)
    _,work,i=dormqr('L','T',packed,tau,v,lwork=-1)
    assert not i
    y,_,i=dormqr('L','T',packed,tau,v,lwork=int(work[0]))
    assert not i
    norms=np.sqrt((offset+np.r_[np.cumsum(y.ravel()[::-1]**2)[::-1],0][1:len(ids)+2])/j0)
    ix=np.flatnonzero(norms[1:]<=100)+1
    return dict(before=norms[-2],after=norms[-1],first=int(ix[0]) if len(ix) else None,passed=bool(len(ix) and ix[0]==len(ids)))
def install(tr,p,chosen,rows,reps):
    ev=tr.feature_evolver
    base=ev.omp_solver
    @torch.no_grad()
    def observe(dictionary,target,n_nonzero,**kw):
        ans=base(dictionary,target,n_nonzero,**kw)
        if tr.t not in chosen:return ans
        A,b=dictionary,target
        mode,Q,R=tr.linear_solver._factor
        m=p['width']
        assert mode=='qr' and kw['initial_support']==[m] and A is tr.linear_solver._augmented
        assert A.shape==(p['n']+m+1,m+1)
        y=Q.T@b
        j0=float((b-Q@y).square().sum())
        assert j0>0
        def gpu():
            z=ev.native(A,b,m+1,tol=100*math.sqrt(j0),normalize_columns=True,initial_support=[m])
            assert z.support[0]==m
            return z.support[1:]
        def full():return cpu(A.cpu().numpy(),b[:,0].cpu().numpy(),1.e4*j0)
        def reduced():
            rhs=Q.T@b
            return cpu(R.cpu().numpy(),rhs[:,0].cpu().numpy(),9999*j0)
        methods=dict(gpu=gpu,full=full,reduced=reduced)
        answers={k:methods[k]() for k in METHODS}
        assert answers['reduced']==ans.support[1:]
        samples={k:[] for k in METHODS}
        for i in range(reps):
            a=(len(rows)+i)%3
            for k in METHODS[a:]+METHODS[:a]:
                tic=tr.sync()
                ids=methods[k]()
                elapsed=tr.sync()-tic
                assert elapsed>0 and ids==answers[k]
                samples[k].append(elapsed*1.e3)
        row=dict(step=tr.t,j0=j0,source_p=len(ans.support)-1,
                 matrix_sha=stamp(A.cpu().numpy()),target_sha=stamp(b.cpu().numpy()))
        for k in METHODS:
            ids=answers[k]
            v=verify(R.cpu().numpy(),y[:,0].cpu().numpy(),ids,j0,j0)
            u=verify(A.cpu().numpy(),b[:,0].cpu().numpy(),ids,j0,0.)
            row[k]=dict(ids=ids,ms=samples[k],compressed_check=v,original_check=u)
        rows.append(row)
        print('matrix',tr.t,[(k,len(answers[k]),round(np.median(samples[k]),2),
              row[k]['compressed_check']['passed'],row[k]['original_check']['passed']) for k in METHODS],flush=True)
        return ans
    ev.omp_solver=observe
    return tr
def replay(p,raw,chosen,smoke=False):
    base=D.setup
    log=[];rows=[]
    def setup(*a,**kw):return install(O.enable(base(*a,**kw),p,log),p,chosen,rows,3 if smoke else 6)
    try:
        D.setup=setup
        r=D.run(raw,p,device='cuda',steps=6 if smoke else None,limit=2000.)
        assert {x['step'] for x in rows}==chosen
        if smoke:
            D.setup=lambda *a,**kw:O.enable(base(*a,**kw),p,[])
            _,v,_=D.run(raw,p,device='cuda',steps=6)
            for key in v:np.testing.assert_array_equal(v[key],r[1][key])
            assert all(e[k]['compressed_check']['passed'] for k in METHODS for e in rows)
        return r,rows
    finally:D.setup=base
def runner(t,raw):
    spec=read(CROSS/(t['study']+'.json'))
    item=next(e for e in spec['cases'] if e['id']==t['id'])
    p=D.parameters(t['id'],**item['config'])
    prev=read(CROSS/t['study']/(t['id']+'.json'))
    assert prev['config']==p and p['backend']=='relative9999'
    e=prev['events']
    chosen={e[i][0] for i in [0,len(e)//2,-1]}
    r,rows=replay(p,raw,chosen)
    assert r['status']=='completed' and r['raw_sha']==prev['raw_sha'] and r['events']==e
    return dict(status='ok',seconds=r['wall'],raw_sha=r['raw_sha'],matrices=rows,config=p,
                source_sha=digest(CROSS/t['study']/(t['id']+'.json')))
def main(mode):
    out,raw=folder(mode)
    p=D.parameters('smoke_time',n=513,width=110,K=110,tau=0.,gap=3,seed=75956,keep=1.,backend='relative9999',sigma=.08)
    tests=dict(solver=D.P.verify_solver(),device=torch.cuda.get_device_name(),smoke=replay(p,raw,{1,4},True)[1])
    if mode=='check':return
    assert mode=='timing'
    plan=[dict(id=f'{name}_{seed}_omp',study='main500' if name=='Bt500' else 'sizes')
          for seed in SEEDS for name in ['At250','Bt500','Bt1000']]
    campaign(mode,[D.__file__,O.__file__,S.__file__,Path(__file__).resolve()],plan,tests,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
