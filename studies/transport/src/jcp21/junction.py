"""Two-dimensional nonseparable viscous Hamilton--Jacobi problem.

Only solve() advances an approximation. The Cole--Hopf solution is a
separate quadrature used after the last predicted field has been saved.
"""
from study import *
import torch,platform,scipy
from types import SimpleNamespace as NS
sys.path.insert(0,str(CROSS/'geometry19'))
import flower as F
import junction_ref as J
from functools import lru_cache
torch.set_num_threads(1)
V=.015
PARAM=dict(width=500,train=64,test=96,tau=1.e-16,sigma=.4,ridge=1.e-20,kappa=100.)
DEV=[872401,872402]
SEEDS=[872411,872412,872413,872414,872415]
SCALES=[.15,.3,.5,.8,1.2,2.]
METHODS=['fixed','sfr']
def init(X):
    x,y=X.T
    return (np.cos(np.pi*x)+np.cos(np.pi*y)+.35*np.cos(np.pi*(x+y)))/(2*np.pi)
def draw(o):
    g=np.random.default_rng([o.seed,0])
    return np.column_stack((g.uniform(-o.r,o.r,(o.width,4)),g.normal(size=o.width)))
def gpu(a):return torch.as_tensor(a,dtype=torch.float64,device='cuda')
def now():
    torch.cuda.synchronize()
    return time.perf_counter()
@lru_cache(None)
def orders(n):return [(i,s-i) for s in range(n+1) for i in range(s+1)]
@lru_cache(None)
def parts(i,j):return [((a,b),(i-a,j-b)) for a in range(i+1) for b in range(j+1)]
def prod(a,b,k):return sum(a[l]*b[r] for l,r in parts(*k))
def modes(X,b):
    x,y=torch.pi*X[:,0:1],torch.pi*X[:,1:2]
    return (torch.sin(x)*b[:,0]+torch.cos(x)*b[:,1],torch.cos(x)*b[:,0]-torch.sin(x)*b[:,1],
            torch.sin(y)*b[:,2]+torch.cos(y)*b[:,3],torch.cos(y)*b[:,2]-torch.sin(y)*b[:,3])
def col(X,P,k):
    x,dx,y,dy=modes(X,P)
    H=torch.tanh(x+y+P[:,4])
    p=1.-H*H
    val=[H,p*dx*torch.pi,p*dy*torch.pi]
    if k==2:val.append(-torch.pi**2*p*(x+y+2*H*(dx**2+dy**2)))
    return torch.stack([torch.cat((u,torch.ones_like(u[:,:1]) if i==0 else torch.zeros_like(u[:,:1])),1)
                        for i,u in enumerate(val)])
def jet(X,P,c,n=8):
    x,dx,y,dy=modes(X,P)
    arg={(0,0):x+y+P[:,4]}
    for i in range(1,n+1):
        f=(-1)**(i//2)*torch.pi**i/math.factorial(i)
        arg[i,0]=f*(dx if i%2 else x)
        arg[0,i]=f*(dy if i%2 else y)
    H={(0,0):torch.tanh(arg[0,0])}
    slope={}
    for k in orders(n):
        if sum(k):
            H[k]=sum(sum(l)*arg[l]*slope[r] for l,r in parts(*k) if sum(l) and l in arg)/sum(k)
        if sum(k)<n:slope[k]=int(sum(k)==0)-prod(H,H,k)
    u={k:m@c[:-1] for k,m in H.items()}
    u[0,0]+=c[-1]
    return u
def rhs(u,n):
    dx={(i,j):(i+1)*u[i+1,j] for i,j in orders(n)}
    dy={(i,j):(j+1)*u[i,j+1] for i,j in orders(n)}
    return {(i,j):V*((i+1)*(i+2)*u[i+2,j]+(j+1)*(j+2)*u[i,j+2])-.5*(prod(dx,dx,(i,j))+prod(dy,dy,(i,j)))
            for i,j in orders(n)}
def rk4(u,h):
    add=lambda r,v:{k:u[k]+v*h*a for k,a in r.items()}
    a=rhs(u,6)
    b=rhs(add(a,.5),4)
    c=rhs(add(b,.5),2)
    d=rhs(add(c,1.),0)
    return u[0,0]+h/6*(a[0,0]+2*b[0,0]+2*c[0,0]+d[0,0])
def bdf(history,h):
    d,c,b,a=history
    _,gx,gy,lap=10*a-20*b+15*c-4*d
    f=V*lap-.5*(gx*gx+gy*gy)
    return (214*a[0]-234*b[0]+122*c[0]-25*d[0]+12*h*f)/77
class Basis:
    def __init__(self,X,Z,par,o):
        self.par=par
        self.params=gpu(par)
        self.train=col(X,self.params,2)
        self.test=col(Z,self.params,1)
        self.A=self.train[0]
        self.Q,self.R=torch.linalg.qr(torch.cat([self.A,math.sqrt(o.ridge)*torch.eye(o.width+1,dtype=torch.float64,device='cuda')]))
    def fit(self,target):
        y=self.Q[:len(target)].T@target
        c=torch.linalg.solve_triangular(self.R,y[:,None],upper=True)[:,0].contiguous()
        state=(self.train.reshape(-1,len(c))@c).reshape(4,-1)
        loss=float(torch.mean((state[0]-target)**2))
        return c,state,loss,y
    def select(self,target,y,o):
        e=torch.cat([target,torch.zeros_like(y)])-self.Q@y
        j0=float(e@e)
        ids,extra=F.prefix(self.R.cpu().numpy(),y.cpu().numpy(),(o.kappa**2-1)*j0)
        ratio=math.sqrt(1+extra/j0)
        assert ids and ratio<=o.kappa*(1.+1e-8)
        return ids,ratio
    def evaluate(self,c):
        return ((self.test.reshape(-1,len(c))@c).reshape(3,-1)).cpu().numpy()
def samples(o):
    # Use two disjoint midpoint grids. The 64-vertex grid would overlap the 96-center grid.
    x,z=J.grids(o.train,.5),J.grids(o.test,.5)
    assert np.intersect1d(x[:,0],z[:,0]).size==0
    return x,z
def solve(o,raw):
    X,Z=samples(o)
    n=o.N;h=1./n
    pred=[];loge=[];loss=[];norms=[];par=[];coeff=[]
    t0=now()
    train,test=gpu(X),gpu(Z)
    B=Basis(train,test,draw(o),o)
    history=[]
    last=-o.gap
    for k in range(n+1):
        if k%100==0:checkstop(raw)
        if k==0:g=gpu(init(X))
        elif k<4:g=torch.cat([rk4(jet(point,B.params,c),h) for point in train.split(512)])
        else:g=bdf(history,h)
        c,state,e,y=B.fit(g)
        if o.method=='sfr' and k>0 and e>o.tau and k-last>=o.gap:
            ids,ratio=B.select(g,y,o)
            new=F.renew(B.par,c.cpu().numpy(),ids,k,o)
            assert np.array_equal(new[:len(ids)],B.par[ids])
            B=Basis(train,test,new,o)
            prev=e
            c,state,e,y=B.fit(g)
            last=k
            loge.append(dict(step=k,p=len(ids),ratio=ratio,pre=prev,post=e))
        history=(history+[state])[-4:]
        loss.append(e)
        norms.append(float(torch.linalg.vector_norm(c)))
        bad=not np.isfinite(e) or not float(state[0].abs().max())<5
        if k%(n//100)==0:
            field=B.evaluate(c)
            bad=bad or not np.isfinite(field).all() or abs(field[0]).max()>5
            pred.append(field)
        if bad:return dict(status='failed',stopped=k,message='amplitude or finiteness test',updates=len(loge),seconds=now()-t0),None
        if k%(n//4)==0:
            par.append(B.par.copy());coeff.append(c.cpu().numpy().copy())
    sec=now()-t0
    assert len(loss)==n+1 and len(par)==5 and len(pred)==101
    arr=np.stack(pred)
    return dict(status='completed',updates=len(loge),events=loge,seconds=sec,initial_par=stamp(par[0]),
                initial_c=stamp(coeff[0]),initial_u=stamp(arr[0]),train_sha=stamp(X),test_sha=stamp(Z),
                max_cnorm=max(norms)),dict(par=np.stack(par),c=np.stack(coeff),u=arr,
                loss=np.array(loss),cnorm=np.array(norms))
def score(U,T):
    assert U.shape==T.shape
    W=np.ones(101);W[[0,100]]=.5
    sv=lambda x:np.sum(np.square(x).reshape(101,-1),axis=1)
    e,d=sv(U-T),sv(T)
    assert np.isfinite(e).all() and min(d)>0
    rel=np.sqrt(e/d)
    return dict(est=np.sqrt((W@e)/(W@d)),initial=rel[0],final=rel[-1],peak=rel.max(),err2=e,den2=d)
def check_grid(X):
    x,y=X.T
    h=np.cos(np.pi*x)+np.cos(np.pi*y)+.35*np.cos(np.pi*(x+y))
    np.testing.assert_allclose(h/(2*np.pi),J.initial(X)[0],rtol=1.e-13,atol=1.e-15)
def harmonic(X,t,n):
    """Analytic jet of -2 nu log(w) from a positive periodic heat solution."""
    x,y=X.T
    W={k:np.full(len(x),float(k==(0,0))) for k in orders(n)}
    for p,q,a,phase in [(1,1,.33,.1),(2,-1,.29,1.2),(2,3,.2,.5)]:
        arg=(np.pi*p)*x+(np.pi*q)*y+phase
        decay=a*math.exp(-V*t*np.pi**2*(p*p+q*q))
        for i,j in orders(n):
            W[i,j]+=decay*np.cos(arg+np.pi/2*(i+j))*(p*np.pi)**i*(q*np.pi)**j/(math.factorial(i)*math.factorial(j))
    assert W[0,0].min()>.17
    L={(0,0):np.log(W[0,0])}
    for k in orders(n)[1:]:
        # W * D(log W) = D W, with D the Euler derivative of an increment.
        L[k]=(W[k]-sum(sum(a)*L[a]*W[b] for a,b in parts(*k) if sum(a) and sum(b))/sum(k))/W[0,0]
    return {k:-2*V*v for k,v in L.items()}
def local_order(X):
    cases={}
    for t in [.14,.27,.49]:
        errors=[]
        target=harmonic(X,t,0)[0,0]
        for k in [50,100,200,400,800]:
            h=1/k
            start=rk4(harmonic(X,t-h,8),h)
            his=[]
            for lag in [4,3,2,1]:
                q=harmonic(X,t-lag*h,2)
                his.append(np.stack([q[0,0],q[1,0],q[0,1],2*(q[2,0]+q[0,2])]))
            end=bdf(his,h)
            errors.append([np.linalg.norm(start-target),np.linalg.norm(end-target)])
        rates=np.log2(np.asarray(errors[:-1])/np.asarray(errors[1:]))
        cases[str(t)]=dict(errors=errors,rates=rates)
        # Test the last two common intervals above numerical roundoff (100--400).
        # At t=.49 the RK defect at 800 is ~5e-17. Keep it in the record.
        assert np.max(abs(rates[1:3]-5))<.075,(t,rates,errors)
        assert all(e[0]<1.e-15 and e[1]<1.e-14 for e in errors[-1:])
    return cases
def eval_network(X,P,c):
    x,y=X[:,0:1]*np.pi,X[:,1:2]*np.pi
    a=np.column_stack([np.sin(x),np.cos(x),np.sin(y),np.cos(y)])@P[:,:4].T+P[:,4]
    return np.tanh(a)@c[:-1]+c[-1]
def cauchy(X,P,c):
    m=40;r=.105
    uv=np.exp(2j*np.pi*np.arange(m)/m)*r
    S=X[None,None,:,:]+np.stack(np.meshgrid(uv,uv,indexing='ij'),axis=-1)[:,:,None,:]
    g=eval_network(S.reshape(-1,2),P,c).reshape(m,m,-1)
    cf=np.fft.fft2(g,axes=(0,1))/(m*m)
    return {k:cf[k]/r**sum(k) for k in orders(8)}
def tests():
    assert V==J.V and J.G==.35
    o=NS(**PARAM,seed=DEV[0],r=.35)
    rng=np.random.default_rng(930123)
    X=rng.uniform(-1.,1.,(21,2))
    check_grid(X)
    a,b=samples(o)
    np.testing.assert_allclose(init(a),J.initial(a)[0],rtol=1.e-12,atol=1.e-15)
    par=draw(o)[:23].copy()
    c=rng.normal(size=len(par)+1)
    P=gpu(par)
    jet0=jet(gpu(X),P,gpu(c))
    oracle=cauchy(X,par,c)
    gaps=[np.linalg.norm(oracle[k]-jet0[k].cpu().numpy())/max(1.,np.linalg.norm(oracle[k])) for k in orders(8)]
    assert max(gaps)<1e-7,max(gaps)
    state=(col(gpu(X),P,2)@gpu(c)).cpu().numpy()
    ref=np.stack([oracle[0,0],oracle[1,0],oracle[0,1],2*(oracle[2,0]+oracle[0,2])])
    np.testing.assert_allclose(state,ref,atol=1.e-11,rtol=1.e-12)
    np.testing.assert_allclose(state,(col(gpu(X+np.array([2.,-2.])),P,2)@gpu(c)).cpu().numpy(),rtol=2.e-12,atol=1.e-12)
    # Independent complex-step gradient; derivative and all Taylor coefficients
    # checked before comparing full RK stages on the analytic heat solution.
    for k in (0,1):
        diff=eval_network(X+1.e-19j*np.eye(2)[k],par,c).imag/1.e-19
        np.testing.assert_allclose(state[k+1],diff,rtol=5.e-13,atol=1.e-13)
    out=local_order(X)
    grid=gpu(a[:192])
    B=Basis(grid,gpu(b[:100]),par,NS(width=len(par),ridge=o.ridge))
    g=gpu(init(a[:192]))
    c,U,loss,y=B.fit(g)
    cc=np.linalg.lstsq(np.vstack([B.A.cpu().numpy(),1.e-10*np.eye(24)]),np.r_[g.cpu().numpy(),np.zeros(24)],rcond=0.)[0]
    np.testing.assert_allclose(U[0].cpu().numpy(),B.A.cpu().numpy()@cc,atol=1.e-10)
    return dict(local=out,taylor=max(gaps),omp=precheck(F.prefix),options=PARAM,torch=torch.__version__,
                device=torch.cuda.get_device_name(),numpy=np.__version__,cpu=platform.processor())
def task(s,n,r,m):
    return dict(id=f'{m}_{s}_{r}_{n}',method=m,seed=s,r=r,N=n,gap=n//50)
def runner(t,raw):
    q,data=solve(NS(**t,**PARAM),raw)
    if data is None:return q
    # Metrics only after solve() completes. Reference values never enter the recurrence.
    a,b=score(data['u'][:,0],truth[:,0]),score(data['u'][:,1:],truth[:,1:])
    q.update(**a,grad=b)
    f=raw/(t['id']+'.npz')
    np.savez(f,**data)
    s=RESULTS/raw.name/(t['id']+'_snap.npz')
    np.savez(s,u=data.pop('u')[::25],**data)
    q.update(raw_sha=digest(f),snap_sha=digest(s))
    return q
def previous(batch):
    d=RESULTS/batch
    mf=read(d/'manifest.json')
    assert mf['status']=='complete' and mf['source']['cross/jcp21/junction.py']==digest(__file__)
    rows=[]
    for m in mf['runs']:
        f=d/(m['id']+'.json')
        assert m['sha']==digest(f)
        rows.append(read(f))
    return rows
def select():
    rows=previous('junction_scale')
    def cost(r):
        a=[z for z in rows if z['task']['r']==r]
        if len(a)!=2 or any(t['status']!='completed' for t in a):return math.inf
        return math.sqrt(a[0]['est']*a[1]['est'])
    best=min(SCALES,key=cost)
    assert math.isfinite(cost(best))
    return best
def resolution(r):
    rows=previous('junction_scale')+previous('junction_mesh')
    def mean(n,m):
        q=[v for v in rows if v['task']['N']==n and v['task']['method']==m and v['task']['r']==r]
        assert len(q)==2 and all(v['status']=='completed' for v in q)
        return math.sqrt(q[0]['est']*q[1]['est'])
    change=[mean(2000,m)/mean(1000,m)-1 for m in METHODS]
    print('relative changes',change,flush=True)
    return 1000 if max(map(abs,change))<.10 else 2000
@torch.no_grad()
def main(key):
    global truth
    result=tests()
    truth,result['reference']=J.checked(PARAM['test'])
    print('checks',result['taylor'],result['reference'],[v['rates'][2] for v in result['local'].values()],flush=True)
    if key=='check':return
    if key=='junction_scale':
        ts=[task(s,1000,r,'fixed') for s in DEV for r in SCALES]
    elif key=='junction_mesh':
        r=select();ts=[task(s,n,r,m) for s in DEV for n,m in [(1000,'sfr'),(2000,'fixed'),(2000,'sfr')]]
    elif key=='junction_confirm':
        r=select();n=resolution(r)
        ts=[task(s,n,r,m) for i,s in enumerate(SEEDS) for m in (METHODS if i%2==0 else METHODS[::-1])]
        d,_=folder(key)
        ref=d/'truth.npz'
        np.savez(ref,ref=truth[::25],X=J.grids(PARAM['train'],.5),Z=J.grids(PARAM['test'],.5))
        result['ref_snap_sha']=digest(ref)
    else:raise ValueError(key)
    campaign(key,[__file__,J.__file__,F.__file__],ts,result,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
