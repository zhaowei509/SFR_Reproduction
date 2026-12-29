"""One new 3-D problem. A sheared reaction front in a ball, exact solution.

Run the development scales only on Fixed, then test resolution for both,
then run paired confirmation with new seeds, with no retuning. Reuse the
curved-domain QR, pursuit, feature sampling and time-step formulas.
"""
from study import *
from types import SimpleNamespace as NS
import platform,scipy
from scipy.stats.qmc import Sobol
sys.path.insert(0,str(CROSS/'geometry19'))
import flower as F
from scipy.linalg import qr,solve_triangular
DEV=[872301,872302]
SEEDS=[872311,872312,872313,872314,872315]
SCALES=[1,2,3,4,6]
METHODS=['fixed','sfr']
PARAM=dict(width=360,n=4096,test=8192,ridge=1.e-20,kappa=100.,tau=1.e-10,sigma=.65,rate=1.7)
def omega(z):return (np.pi/2)*(1+z)
def boundary(X):return 1.-np.sum(X**2,axis=1)
def initial(X):return 2*boundary(X)*X[:,0]
def exact(X,t,grad=False):
    x,y,z=X.T
    phase=t*omega(z)
    C,S=np.cos(phase),np.sin(phase)
    w=x*C+y*S
    d=boundary(X)
    a=2*d*w
    e=np.exp(-2*PARAM['rate']*t)
    den=e+(1-e)*a*a
    u=a/np.sqrt(den)
    if not grad:return u
    dw=np.column_stack((C,S,(np.pi*t/2)*(y*C-x*S)))
    return u,(e*den**(-1.5))[:,None]*(2*d[:,None]*dw-4*w[:,None]*X)
def orbit(X,h):
    x,y,z=X.T
    q=omega(z)*h
    C,S=np.cos(q),np.sin(q)
    return np.stack((C*x-S*y,S*x+C*y,z),axis=1)
def draw(o):
    g=np.random.default_rng([o.seed,0])
    return np.column_stack((g.uniform(-o.r,o.r,(o.width,3)),g.normal(size=o.width)))
def points(n,seed):
    q=2*Sobol(3,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n*4))))-1.
    x=q[boundary(q)>0][:n].copy()
    assert x.shape==(n,3)
    return x
def jet(X,par,k):
    # Taylor coefficients of phi(exp(sD) X); z and the boundary factor are invariant.
    assert k in (0,1,4)
    d=boundary(X)[:,None]
    W=par[:,:3].T
    h=[X@W+par[:,3]]
    if k:
        x,y,z=X.T
        w=omega(z)[:,None]
        v=np.column_stack((-y,x))@W[:2]
        h.append(v*w)
        if k==4:
            p=X[:,:2]@W[:2]
            h.extend([-p*w*w/2,-v*w**3/6,p*w**4/24])
    b=[np.tanh(h[0])]
    for m in range(1,k+1):
        b.append(sum((i*h[i])*((1. if m==i else 0.)-sum(b[j]*b[m-i-j] for j in range(m-i+1)))
                     for i in range(1,m+1))/m)
    return [np.column_stack((d*v,d if i==0 else np.zeros_like(d))) for i,v in enumerate(b)]
def eval_jet(X,par,c):
    return np.concatenate([np.stack([A@c for A in jet(X[k:k+512],par,4)]) for k in range(0,len(X),512)],axis=1)
def values(X,par,c):
    return boundary(X)*(np.tanh(X@par[:,:3].T+par[:,3])@c[:-1]+c[-1])
def grad(X,par,c):
    H=np.tanh(X@par[:,:3].T+par[:,3])
    return ((1-H**2)*c[:-1])@par[:,:3]*boundary(X)[:,None]-2*X*(H@c[:-1]+c[-1])[:,None]
def spectral_jet(fn,X,k):
    # Independent contour integral for the coefficients of fn along the flow.
    radius=.047
    a=np.array([fn(orbit(X,radius*np.exp(2j*np.pi*j/64))) for j in range(64)])
    return np.real(np.fft.fft(a,axis=0)[:k+1]/64.)/(radius**np.arange(k+1)[:,None])
def tests():
    o=NS(**PARAM,seed=DEV[0],r=2.)
    X=points(87,67132)
    x,y,z=X.T
    eps=1.e-20
    defects=[]
    unit=X/np.linalg.norm(X,axis=1)[:,None]
    for t in [0.,.237,.526,.767,1.]:
        u,g=exact(X,t,True)
        u0=initial(orbit(X,-t))
        u1=np.exp(o.rate*t)*u0/np.sqrt(1.+np.expm1(2*o.rate*t)*u0**2)
        ut=exact(X,t+eps*1j).imag/eps
        grad_fd=np.array([exact(X+eps*1j*e,t).imag/eps for e in np.eye(3)]).T
        a=ut+omega(z)*(-y*g[:,0]+x*g[:,1])-o.rate*u*(1-u*u)
        w=omega(z)*t
        sheet=np.column_stack((-y*np.sin(w),y*np.cos(w),z))
        defects.append(max(np.max(abs(m)) for m in (u-u1,g-grad_fd,a,exact(unit,t),exact(sheet,t))))
    assert max(defects)<2e-13,defects
    par=draw(o)
    c=np.random.default_rng(35143).normal(size=o.width+1)
    jj=eval_jet(X,par,c)
    gr=grad(X,par,c)
    ge=np.stack([values(X+eps*1j*e,par,c).imag/eps for e in np.eye(3)],axis=1)
    np.testing.assert_allclose(gr,ge,rtol=1.e-12,atol=2.e-12)
    np.testing.assert_allclose(jj[1],omega(z)*(-y*gr[:,0]+x*gr[:,1]),rtol=2.e-12,atol=2.e-12)
    check=spectral_jet(lambda a:values(a,par,c),X,4)
    jet_gap=max(np.linalg.norm(p-q)/max(1.,np.linalg.norm(q)) for p,q in zip(jj,check))
    assert jet_gap<1.e-8,jet_gap
    local={}
    for t in [.19,.46,.79]:
        diff=[]
        # At t=.79 the leading asymptotic term is only dominant on the finer
        # grids. Retain the coarse errors, and stop before RK4 reaches roundoff.
        for n in [40,80,160,320,640,1280]:
            h=1./n
            target=exact(X,t)
            # Two independent sources for the RK jet and BDF history.
            st=spectral_jet(lambda a:exact(a,t-h),X,4)
            r=F.rk4(st,h,o)
            hist=[]
            for off in [4,3,2,1]:
                u,g=exact(X,t-off*h,True)
                hist.append(np.stack((u,omega(z)*(x*g[:,1]-y*g[:,0]))))
            b=F.bdf(hist,h,o)
            diff.append([np.linalg.norm(r-target),np.linalg.norm(b-target)])
        rates=np.log2(np.asarray(diff[:-1])/np.asarray(diff[1:]))
        assert np.min(rates[-1])>4.88 and np.max(rates[-1])<5.12,(t,diff,rates)
        local[str(t)]=dict(errors=diff,order=rates)
    return dict(pde_and_derivatives=defects,taylor=jet_gap,local=local,prefix=precheck(F.prefix),options=PARAM,
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,cpu=platform.processor())
class Basis(F.Basis):
    def __init__(self,X,Z,par,o):
        self.par=par
        self.A,self.V=jet(X,par,1)
        self.Q,self.R=qr(np.vstack([self.A,np.eye(o.width+1)*math.sqrt(o.ridge)]),mode='economic')
        self.test=jet(Z,par,0)[0]
def run(o,raw):
    X,Z=points(o.n,123513),points(o.test,834023)
    assert len(np.unique(np.vstack((X,Z)),axis=0))==o.n+o.test
    N=o.N;h=1./N
    history=[];loss=[];events=[];pp=[];weights=[];norms=[];U=[]
    start=time.perf_counter()
    B=Basis(X,Z,draw(o),o)
    last=-o.gap
    for step in range(N+1):
        if step%25==0:checkstop(raw)
        if step==0:target=initial(X)
        elif step<=3:target=F.rk4(eval_jet(X,B.par,c),h,o)
        else:target=F.bdf(history,h,o)
        c,u,mse,y=B.fit(target)
        if o.method=='sfr' and step and mse>o.tau and step-last>=o.gap:
            ids,ratio=B.select(target,y,o)
            assert len(ids) and ratio<=o.kappa*(1+1.e-9)
            after=F.renew(B.par,c,ids,step,o)
            assert np.array_equal(after[:len(ids)],B.par[ids]) and after.shape==(o.width,4)
            B=Basis(X,Z,after,o)
            prev=mse
            c,u,mse,y=B.fit(target)
            last=step
            events.append(dict(step=step,p=len(ids),ratio=ratio,pre=prev,post=mse))
        history=(history+[np.stack([u,B.V@c])])[-4:]
        loss.append(mse)
        norms.append(np.linalg.norm(c))
        fail=not np.isfinite(u).all() or np.max(abs(u))>5
        if step%(N//100)==0:
            a=B.test@c
            fail=fail or not np.isfinite(a).all() or np.max(abs(a))>5
            U.append(a)
        if fail:
            return dict(status='failed',message='amplitude or finiteness test',stopped=step,updates=len(events),
                        seconds=time.perf_counter()-start),None
        if step%(N//6)==0:
            pp.append(B.par.copy());weights.append(c.copy())
    sec=time.perf_counter()-start
    G=np.stack(U)
    assert len(G)==101 and G.shape[1]==o.test and len(pp)==len(weights)==7
    true=np.stack([exact(Z,k/100.) for k in range(101)])
    error=F.metrics(G,true)
    de,dt=np.sum((G-true)**2,axis=1),np.sum(true**2,axis=1)
    w=np.r_[.5,np.ones(99),.5]
    assert abs(error['est']-math.sqrt(w@de/(w@dt)))<1.e-13
    g=grad(Z,pp[-1],weights[-1])
    gx=exact(Z,1.,True)[1]
    grad_rel=np.linalg.norm(g-gx)/np.linalg.norm(gx)
    repeat=[]
    for j in [0,3,6]:
        idx=50*(j//3)
        H=jet(Z,pp[j],0)[0]
        # Exact replay is required when products are evaluated in identical order.
        np.testing.assert_array_equal(G[idx],H@weights[j])
        # Pulling d out of the dot product changes the rounding when coefficients
        # cancel. Check against an independent compensated sum, at the location
        # of the largest discrepancy, and against the forward dot-product bound.
        alt=values(Z,pp[j],weights[j])
        gap=abs(alt-G[idx])
        l=int(gap.argmax())
        accurate=math.fsum(H[l]*weights[j])
        amount=abs(H)@abs(weights[j])
        bound=(2*o.width+8)*np.finfo(float).eps*(1+amount)
        assert np.all(gap<bound) and abs(accurate-G[idx,l])<bound[l]
        rel=np.linalg.norm(gap)/np.linalg.norm(true[idx])
        assert rel<1.e-6 and rel<1.e-4*error['est']
        repeat.append([idx,gap[l],rel,np.linalg.norm(weights[j]),accurate-G[idx,l],bound[l]])
    return dict(**error,reorder=repeat,gradient=grad_rel,wrong_sign=np.mean((G[-1]>0)!=(true[-1]>0)),seconds=sec,
                updates=len(events),events=events,err2=de,den2=dt,status='completed',initial_par=stamp(pp[0]),
                initial_c=stamp(weights[0]),initial_u=stamp(G[0]),train_sha=stamp(X),test_sha=stamp(Z),
                max_cnorm=max(norms)),dict(X=X,Z=Z,par=np.stack(pp),c=np.stack(weights),U=G,
                             loss=np.array(loss),grad=g,cnorm=np.array(norms))
def task(s,n,r,m):
    return dict(id=f'{m}_{s}_{r}_{n}',method=m,seed=s,r=r,N=n,gap=n//25)
def runner(t,raw):
    q,arr=run(NS(**t,**PARAM),raw)
    if arr is not None:
        dest=raw/(t['id']+'.npz')
        np.savez(dest,**arr)
        snap=RESULTS/raw.name/(t['id']+'_snap.npz')
        # Include the complete prediction history for the confirmatory comparisons.
        if raw.name!='helix_confirm':arr['U']=arr['U'][::50]
        np.savez(snap,**arr)
        q.update(raw_sha=digest(dest),snap_sha=digest(snap))
    return q
def previous(batch):
    d=RESULTS/batch
    mf=read(d/'manifest.json')
    assert mf['status']=='complete' and mf['source']['cross/jcp21/helix.py']==digest(__file__)
    rows=[]
    for m in mf['runs']:
        f=d/(m['id']+'.json')
        assert m['sha']==digest(f)
        rows.append(read(f))
    return rows
def select():
    rows=previous('helix_scales')
    def cost(r):
        q=[d for d in rows if d['task']['r']==r]
        if len(q)!=2 or any(t['status']!='completed' for t in q):return math.inf
        return math.sqrt(q[0]['est']*q[1]['est'])
    r=min(SCALES,key=cost)
    assert math.isfinite(cost(r))
    return r
def resolution(r):
    rows=previous('helix_scales')+previous('helix_mesh')
    def mean(n,m):
        u=[v for v in rows if v['task']['N']==n and v['task']['method']==m and v['task']['r']==r]
        assert len(u)==2 and all(v['status']=='completed' for v in u)
        return math.sqrt(u[0]['est']*u[1]['est'])
    change=[mean(600,m)/mean(300,m)-1 for m in METHODS]
    print('change',change,flush=True)
    return 300 if max(map(abs,change))<.10 else 600
def main(key):
    result=tests()
    print('preflight',result['pde_and_derivatives'],result['taylor'],[v['order'][-1]for v in result['local'].values()],flush=True)
    if key=='check':return
    if key=='helix_scales':
        ts=[task(s,300,r,'fixed') for s in DEV for r in SCALES]
    elif key=='helix_mesh':
        r=select()
        ts=[task(s,n,r,m) for s in DEV for n,m in [(300,'sfr'),(600,'fixed'),(600,'sfr')]]
    elif key=='helix_confirm':
        r=select();n=resolution(r)
        ts=[task(s,n,r,m) for i,s in enumerate(SEEDS) for m in (METHODS if i%2==0 else METHODS[::-1])]
    else:raise ValueError(key)
    campaign(key,[__file__,F.__file__],ts,result,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
