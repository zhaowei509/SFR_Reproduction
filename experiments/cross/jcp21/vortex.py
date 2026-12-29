"""Reversible differential rotation. Uses the vetted curved-domain SFR routines.

Runs: vortex_scale (two discarded seeds), vortex_mesh (again on the two
development seeds), vortex_confirm (five new paired seeds). The latter two
read the preceding results. The display grid is entirely offline.
"""
from study import *
from types import SimpleNamespace as NS
import scipy,platform
sys.path.insert(0,str(CROSS/'geometry19'))
import flower as F
PARAM=dict(alpha=0.,ridge=1.e-20,net='tanh',width=180,n=1600,test=4096,map='physical',
           kappa=100.,tau=1.e-10,sigma=.65)
DEV=[671100,671101]
FINAL=[671111,671112,671113,671114,671115]
METHODS=['fixed','sfr']
def angle(t):return 4*np.pi*np.sin(np.pi*t)
def speed(t):return 4*np.pi**2*np.cos(np.pi*t)
def field(x,y,t,grad=False):
    d=1-x*x-y*y
    phase=d*angle(t)
    C,S=np.cos(phase),np.sin(phase)
    p=x*C+y*S
    u=2*d*p
    if not grad:return u
    q=p+phase*(-x*S+y*C)
    return u,2*d*C-4*x*q,2*d*S-4*y*q
def exact(z,t,grad=False):return field(z.real,z.imag,t,grad)
def orbit(z,o,k):
    # The radius, hence d, is constant along D. Coefficients of exp(i d s).
    assert o.alpha==0 and o.map=='physical'
    return [z*(1j*(1-abs(z)**2))**j/math.factorial(j) for j in range(k+1)]
F.orbit=orbit
def rhs(U,t):
    return np.stack([-speed(t)*(j+1)*U[j+1] for j in range(len(U)-1)])
def rk4(U,t,h):
    k1=rhs(U,t)
    k2=rhs(U[:4]+.5*h*k1,t+.5*h)
    k3=rhs(U[:3]+.5*h*k2,t+.5*h)
    k4=rhs(U[:2]+h*k3,t+h)
    return U[0]+h*(k1[0]+2*k2[0]+2*k3[0]+k4[0])/6
def bdf(H,t,h):
    # t is the output time t_n. v^n represents an extrapolation to t_{n+1}.
    d,c,b,a=H[-4:]
    deriv=10*a[1]-20*b[1]+15*c[1]-4*d[1]
    return (214*a[0]-234*b[0]+122*c[0]-25*d[0]-12*h*speed(t+h)*deriv)/77
def exact_jet(z,t,k):
    d=1-abs(z)**2
    p=z*np.exp(-1j*angle(t)*d)
    return np.stack([(2*d/math.factorial(j))*(p*(1j*d)**j).real for j in range(k+1)])
def value(x,y,params,c):
    A=np.tanh(x[:,None]*params[:,0]+y[:,None]*params[:,1]+params[:,2])
    return (1-x*x-y*y)*(A@c[:-1]+c[-1])
def gradient(z,par,c):
    x,y=z.real,z.imag
    d=1-x*x-y*y
    a=np.tanh(x[:,None]*par[:,0]+y[:,None]*par[:,1]+par[:,2])
    w=a@c[:-1]+c[-1]
    s=(1-a*a)*c[:-1]
    return np.stack([d*(s@par[:,0])-2*x*w,d*(s@par[:,1])-2*y*w])
def tests():
    from numpy.polynomial.legendre import leggauss
    o=NS(**PARAM,seed=DEV[0],r=3.)
    z=F.points(77,8022,o)
    x,y=z.real,z.imag
    dz=1.e-18
    errs=[]
    for t in (0,.236,.5,.811,1.):
        u,ux,uy=exact(z,t,True)
        ut=exact(z,t+dz*1j).imag/dz
        defects=[field(x+1j*dz,y,t).imag/dz-ux,field(x,y+1j*dz,t).imag/dz-uy,
                 ut+speed(t)*(1-abs(z)**2)*(x*uy-y*ux),
                 u-exact(z,1-t),u-exact_jet(z,t,0)[0],exact(np.exp(1j*np.arange(30)),t)]
        errs.append(max(np.max(np.abs(a)) for a in defects))
    assert max(errs)<5.e-12
    q,w=leggauss(64)
    Z=np.sqrt(.5*(q[:,None]+1))*np.exp(2j*np.pi*np.arange(32)/32.)
    for t in [0.,.25,.5,1.]:
        u,ux,uy=exact(Z,t,True)
        integrate=lambda f:np.pi/2*(w@np.mean(f,axis=1))
        np.testing.assert_allclose([integrate(u*u),integrate(ux*ux+uy*uy)],
                                   [np.pi/6,8*np.pi/3+4*np.pi*angle(t)**2/15],rtol=3.e-14)
    par=F.draw(o)
    c=np.random.default_rng(990).normal(size=o.width+1)
    ux,uy=gradient(z,par,c)
    np.testing.assert_allclose(ux,value(x+1j*dz,y,par,c).imag/dz,atol=7.e-13)
    np.testing.assert_allclose(uy,value(x,y+1j*dz,par,c).imag/dz,atol=7.e-13)
    jets=np.stack([a@c for a in F.basis(z,par,o,4)])
    np.testing.assert_allclose(jets[1],(1-abs(z)**2)*(-y*ux+x*uy),atol=5.e-13)
    # Independent Cauchy integral for Taylor coefficients along the exact orbit.
    theta=np.exp(1j*np.arange(48)*(2*np.pi/48))
    evaluate=[]
    for phase in .08*theta:
        dc=phase*(1-abs(z)**2)
        X=x*np.cos(dc)-y*np.sin(dc)
        Y=y*np.cos(dc)+x*np.sin(dc)
        evaluate.append(value(X,Y,par,c))
    check=(np.fft.fft(evaluate,axis=0)[:5]/48)/(.08**np.arange(5)[:,None])
    jet_error=float(np.max(abs(jets-check)))
    assert jet_error<3.e-8
    local={}
    for t in [.113,.352,.719]:
        e=[]
        for N in [256,512,1024,2048]:
            h=1./N
            g0=rk4(exact_jet(z,t-h,4),t-h,h)
            g1=bdf([exact_jet(z,t-a*h,1) for a in [4,3,2,1]],t,h)
            target=exact(z,t)
            e.append([np.linalg.norm(g0-target),np.linalg.norm(g1-target)])
        rates=np.log2(np.array(e[:-1])/np.array(e[1:]))
        assert np.min(rates[-2:])>4.72 and np.max(rates[-2:])<5.28,(t,e,rates)
        local[str(t)]=dict(errors=e,rates=rates)
    return dict(field=errs,jet_error=jet_error,local=local,omp=precheck(F.prefix),options=PARAM,
                numpy=np.__version__,scipy=scipy.__version__,cpu=platform.processor())
def grids(o):
    z,test=F.points(o.n,80957,o),F.points(o.test,4514,o)
    assert not np.intersect1d(z,test).size
    return z,test
def solve(o,raw):
    z,test=grids(o)
    h=1./o.N
    start=time.perf_counter()
    par=F.draw(o)
    B=F.Basis(z,test,par,o)
    history=[];events=[];snap=[];pred=[];losses=[];cnorm=[]
    last=-o.gap
    for n in range(o.N+1):
        if n%100==0:checkstop(raw)
        if n==0:g=F.initial(z,o)
        elif n<=3:g=rk4(np.stack([A@c for A in F.basis(z,B.par,o,4)]),(n-1)*h,h)
        else:g=bdf(history,n*h,h)
        c,u,mse,y=B.fit(g)
        if o.method=='sfr' and n>0 and mse>o.tau and n-last>=o.gap:
            ids,ratio=B.select(g,y,o)
            prev=mse
            new=F.renew(B.par,c,ids,n,o)
            assert len(ids) and np.array_equal(new[:len(ids)],B.par[ids])
            B=F.Basis(z,test,new,o)
            c,u,mse,y=B.fit(g)
            last=n
            events.append(dict(step=n,p=len(ids),ratio=ratio,pre=prev,post=mse))
        history=(history+[np.stack((u,B.V@c))])[-4:]
        losses.append(mse)
        cnorm.append(np.linalg.norm(c))
        invalid=not np.isfinite(u).all() or np.max(abs(u))>5
        if n%(o.N//100)==0:
            a=B.test@c
            pred.append(a)
            invalid=invalid or not np.isfinite(a).all() or np.max(abs(a))>5
        if invalid:
            return dict(status='failed',message='nonfinite field or amplitude >5',stopped=n,
                        updates=len(events),seconds=time.perf_counter()-start),None
        if n%(o.N//4)==0:snap.append((B.par.copy(),c.copy()))
    elapsed=time.perf_counter()-start
    assert len(pred)==101 and len(snap)==5
    G=np.stack(pred)
    y=exact(test,np.arange(101)[:,None]/100)
    met=F.metrics(G,y)
    e2=((G-y)**2).sum(1)
    d2=(y*y).sum(1)
    np.testing.assert_allclose(met['est'],np.sqrt(np.trapz(e2)/np.trapz(d2)),rtol=1.e-12)
    g=gradient(test,*snap[2])
    gtrue=np.stack(exact(test,.5,True)[1:])
    grad_err=np.linalg.norm(g-gtrue)/np.linalg.norm(gtrue)
    return_err=np.linalg.norm(G[-1]-G[0])/np.linalg.norm(y[0])
    # Same target, now projected onto the outbound and inbound dictionaries offline.
    v=exact(z,.25)
    distances=[]
    for idx in [1,3]:
        B=F.Basis(z,test,snap[idx][0],o)
        coef,values,mse,h1=B.fit(v)
        dist=math.sqrt(np.linalg.norm(values-v)**2+o.ridge*np.linalg.norm(coef)**2)
        distances.append(dist)
    if o.method=='fixed':assert distances[0]==distances[1] and not events
    for n,(pa,cc) in enumerate(snap):
        np.testing.assert_allclose(G[n*25],F.basis(test,pa,o)[0]@cc,rtol=0,atol=2.e-13)
    record=dict(**met,status='completed',seconds=elapsed,events=events,updates=len(events),return_error=return_err,
            d=distances,ratio=distances[1]/distances[0],gradient=grad_err,mid=np.sqrt(e2[50]/d2[50]),
            err2=e2,den2=d2,initial_sha=stamp(G[0]),train_sha=stamp(z),test_sha=stamp(test),initial_par=stamp(par),
            max_cnorm=max(cnorm),neval=len(G))
    return record,dict(t=np.arange(101)/100.,u=G,loss=np.array(losses),cnorm=np.array(cnorm),z=z,test=test,
               par=np.stack([p[0] for p in snap]),coeff=np.stack([p[1] for p in snap]),midgrad=g)
def task(s,n,r,method):
    return dict(id=f'{method}_{s}_{r}_{n}',seed=s,r=r,N=n,method=method,gap=n//25)
def select_scale():
    d=RESULTS/'vortex_scale'
    a=read(d/'manifest.json')
    assert a['status']=='complete'
    def gm(r):
        rows=[read(d/(task(s,1200,r,'fixed')['id']+'.json')) for s in DEV]
        if any(q['status']!='completed' for q in rows):return math.inf
        return math.sqrt(rows[0]['est']*rows[1]['est'])
    r=min((1,3,6),key=gm)
    if not math.isfinite(gm(r)):raise RuntimeError('All coarse initial scales failed. Check time resolution.')
    return r
def resolution(r):
    rows=[]
    for p in ['vortex_scale','vortex_mesh']:
        man=read(RESULTS/p/'manifest.json')
        assert man['status']=='complete'
        for a in man['runs']:
            q=read(RESULTS/p/(a['id']+'.json'))
            if q['task']['r']==r:rows.append(q)
    def gm(method,n):
        a=[v for v in rows if v['task']['method']==method and v['task']['N']==n]
        assert len(a)==2 and all(x['status']=='completed' for x in a)
        return math.sqrt(a[0]['est']*a[1]['est'])
    gaps=[gm(method,2400)/gm(method,1200)-1 for method in METHODS]
    print('relative change',gaps,flush=True)
    return 1200 if max(map(abs,gaps))<.1 else 2400
def runner(t,raw):
    o=NS(**PARAM,**t)
    row,mats=solve(o,raw)
    if mats:
        file=raw/(o.id+'.npz')
        np.savez(file,**mats)
        row.update(raw_sha=digest(file))
        # A local copy of the actual saved states suffices for figure regeneration.
        snippet=RESULTS/raw.name/(o.id+'_snap.npz')
        np.savez(snippet,par=mats['par'],c=mats['coeff'],test=mats['test'],u=mats['u'][::25],grad=mats['midgrad'],z=mats['z'])
        row.update(snap_sha=digest(snippet))
    return row
def main(key):
    report=tests()
    print('tested',report['jet_error'],report['field'],flush=True)
    if key=='vortex_scale':
        ts=[task(s,1200,r,'fixed') for s in DEV for r in (1,3,6)]
    elif key=='vortex_mesh':
        r=select_scale()
        ts=[task(s,n,r,m) for s in DEV for n,m in [(1200,'sfr'),(2400,'fixed'),(2400,'sfr')]]
    elif key=='vortex_confirm':
        r=select_scale()
        n=resolution(r)
        ts=[task(s,n,r,m) for j,s in enumerate(FINAL) for m in (METHODS if j%2==0 else METHODS[::-1])]
    else:raise ValueError(key)
    campaign(key,[__file__,F.__file__],ts,report,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
