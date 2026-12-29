"""Alternating shears on a periodic square with physical sine/cosine inputs.
Coherent RK4 stage times followed by shifted BDF4-2 at t_(n+1)."""
from pathlib import Path
import sys,time,math,functools
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'domain19')]
import flow_ref as F
import phase as P
from phase import np,deep,f,qr,indices,parts,prod
def params(seed,net,**kw):
    o=dict(seed=seed,net=net,width=256,n=48,steps=600,gap=24,r=.2,ridge=1e-20,kappa=100.,tau=1e-11,sigma=.4)
    o.update(kw)
    return SimpleNamespace(**o)
def draw(seed,width,dim,r,stream):
    rng=np.random.default_rng([seed,stream])
    return np.column_stack((rng.uniform(-r,r,(width,dim)),rng.normal(size=width)))
def layers(par,o):
    if o.net=='ms':
        a=np.repeat(np.arange(1,5),4).astype(float)
        yield draw(o.seed,16,4,.25,7),a,'tanh'
    yield par,1.,'gaussian' if o.net=='gaussian' else 'tanh'
def columns(z,par,o,n=2):
    x,y=np.pi*z.real,np.pi*z.imag
    sx,cx,sy,cy=np.sin(x),np.cos(x),np.sin(y),np.cos(y);zero=np.zeros_like(x)
    values=np.column_stack((sx,cx,sy,cy))
    A=[values]
    if n:A.extend((np.pi*np.column_stack((cx,-sx,zero,zero)),np.pi*np.column_stack((zero,zero,cy,-sy))))
    if n>1:A.append(-(np.pi**2)*values)
    for p,a,kind in layers(par,o):
        V=[(arr@p[:,:-1].T)*a for arr in A]
        U=V[0]+p[:,-1]
        if kind=='gaussian':
            y=np.exp(-.5*U*U)
            d=-U*y
            e=(U*U-1)*y
        else:
            y=np.tanh(U);d=1-y*y;e=-2*y*d
        A=[y/a]
        if n:A.extend((d*V[1]/a,d*V[2]/a))
        if n>1:A.append((d*V[3]+e*(V[1]**2+V[2]**2))/a)
    return [np.column_stack([x,np.ones(len(z)) if j==0 else zero]) for j,x in enumerate(A)]
def fourier(z,k):
    x,y=np.pi*z.real,np.pi*z.imag
    a,b,c,d=np.sin(x),np.cos(x),np.sin(y),np.cos(y)
    zero=np.zeros(len(x))
    v={(0,0):np.column_stack([a,b,c,d])}
    for i in range(1,k+1):
        scale=np.pi**i*(-1.)**(i//2)/math.factorial(i)
        v[i,0]=scale*np.column_stack([a if i%2==0 else b,b if i%2==0 else -a,zero,zero])
        v[0,i]=scale*np.column_stack([zero,zero,c if i%2==0 else d,d if i%2==0 else -c])
    return v
def jets(z,par,o,k=8):
    v=fourier(z,k)
    for p,a,kind in layers(par,o):
        w={ij:(A@p[:,:-1].T)*a for ij,A in v.items()}
        w[0,0]+=p[:,-1]
        val=w[0,0]
        h={(0,0):np.tanh(val) if kind=='tanh' else np.exp(-.5*val*val)}
        d={}
        for ij in indices(k):
            if sum(ij):
                h[ij]=sum(sum(l)*w[l]*d[r] for l,r in parts(*ij) if sum(l) and l in w)/sum(ij)
            if sum(ij)<k:
                d[ij]=(float(sum(ij)==0)-prod(h,h,ij)) if kind=='tanh' else -prod(w,h,ij)
        v={ij:t/a for ij,t in h.items()}
    return v
def rhs(u,x,y,t,m):
    a,b=F.coef(t)
    res={}
    for i,j in indices(m):
        lap=(i+2)*(i+1)*u[i+2,j]+(j+2)*(j+1)*u[i,j+2]
        dx=sum(y[r]*(i+1)*u[i+1,j-r] for r in range(j+1))
        dy=sum(x[r]*(j+1)*u[i-r,j+1] for r in range(i+1))
        res[i,j]=F.NU*lap-a*dx-b*dy
    return res
def rk4(u,z,t,h):
    inp=fourier(z,6)
    x=[inp[j,0][:,0] for j in range(7)]
    y=[inp[0,j][:,2] for j in range(7)]
    def combine(v,h):return {key:u[key]+h*val for key,val in v.items()}
    a=rhs(u,x,y,t,6)
    b=rhs(combine(a,.5*h),x,y,t+.5*h,4)
    c=rhs(combine(b,.5*h),x,y,t+.5*h,2)
    d=rhs(combine(c,h),x,y,t+h,0)
    return u[0,0]+h*(a[0,0]+2*b[0,0]+2*c[0,0]+d[0,0])/6
def startup(z,par,c,o,t,h,cache):
    if not cache:
        for arr in np.array_split(z,math.ceil(len(z)/256)):
            cache.append((arr,jets(arr,par,o)))
    out=[]
    for arr,v in cache:
        q={key:w@c[:-1] for key,w in v.items()}
        q[0,0]+=c[-1]
        out.append(rk4(q,arr,t,h))
    return np.concatenate(out)
class Basis(f.Basis):
    def __init__(self,z,par,o):
        self.par=par
        self.A,self.dx,self.dy,self.lap=columns(z,par,o,2)
        self.Q,self.R=qr(np.vstack((self.A,np.sqrt(o.ridge)*np.eye(len(par)+1))),mode='economic',check_finite=False)
        self.eval=None
def bdf(hist,x,y,t,h):
    d,c,b,a=hist[-4:]
    v=10*a-20*b+15*c-4*d
    ux,uy=F.coef(t+h)
    rhs=F.NU*v[3]-ux*y*v[1]-uy*x*v[2]
    return (214*a[0]-234*b[0]+122*c[0]-25*d[0]+12*h*rhs)/77
def solve(o,method,test):
    tic=time.perf_counter()
    assert o.steps%300==0 and o.width<o.n**2
    train=F.mesh(o.n,0.)
    assert np.intersect1d(train,test).size==0
    x,y=np.sin(np.pi*train.real),np.sin(np.pi*train.imag)
    p=draw(o.seed,o.width,16 if o.net=='ms' else 4,o.r,0)
    B=Basis(train,p,o)
    last=-o.gap;events=[];hist=[];snaps=[];pred=[];loss=[];cache=[]
    h=1/o.steps
    for step in range(o.steps+1):
        if step==0:g=F.initial(train)
        elif step<=3:g=startup(train,B.par,c,o,(step-1)*h,h,cache)
        else:g=bdf(hist,x,y,step*h,h)
        if step==3:cache.clear()
        c,v,mse,target=B.fit(g)
        if method=='sfr' and step and step-last>=o.gap and mse>o.tau:
            ids,ratio=B.select(g,target,o)
            p=f.renew(B.par,c,ids,step,o)
            assert np.array_equal(p[:len(ids)],B.par[ids])
            B=Basis(train,p,o)
            cache.clear()
            pre=mse
            c,v,mse,target=B.fit(g)
            events.append(dict(step=step,p=len(ids),pre=float(pre),post=float(mse),ratio=ratio))
            last=step
        if not np.isfinite(v).all() or abs(v).max()>5:raise FloatingPointError('diverged at '+str(step))
        loss.append(mse)
        hist.append(np.stack([v,B.dx@c,B.dy@c,B.lap@c]));hist=hist[-4:]
        if step%(o.steps//100)==0:
            if B.eval is None:B.eval=columns(test,B.par,o,0)[0]
            pred.append(B.eval@c)
            if not np.isfinite(pred[-1]).all() or abs(pred[-1]).max()>5:raise FloatingPointError('diverged at test')
        if step%(o.steps//3)==0:snaps.append((B.par.copy(),c.copy()))
    return dict(pred=np.stack(pred),events=events,loss=np.array(loss),saved=snaps,seconds=time.perf_counter()-tic)
def direct(z,p,o):
    x=np.pi*z.real;y=np.pi*z.imag
    u=np.column_stack([np.sin(x),np.cos(x),np.sin(y),np.cos(y)])
    for w,a,k in layers(p,o):
        r=u@(w[:,:-1].T*a)+w[:,-1]
        u=(np.tanh(r) if k=='tanh' else np.exp(-.5*r*r))/a
    return np.column_stack((u,np.ones(len(z))))
def validate(o):
    m=12;n=128
    rng=np.random.default_rng(735450)
    p=draw(o.seed,m,16 if o.net=='ms' else 4,.24,0)
    c=rng.normal(size=m+1)*.1
    z=F.mesh(n,0.)
    idx=rng.choice(len(z),size=24,replace=False)
    X=z[idx]
    a=direct(z,p,o)@c
    k=1j*np.pi*np.fft.fftfreq(n,d=1/n)
    def derivatives(v):
        fft=np.fft.fft2(v.reshape(n,n))
        return [np.fft.ifft2(fft*w).real.ravel() for w in [k[None,:],k[:,None],k[None,:]**2+k[:,None]**2]]
    def fun(v,t):
        dx,dy,lap=derivatives(v)
        ax,ay=F.coef(t)
        return F.NU*lap-ax*np.sin(np.pi*z.imag)*dx-ay*np.sin(np.pi*z.real)*dy
    deriv=[a]+derivatives(a)
    err={name:float(abs(arr@c-ref[idx]).max()) for name,arr,ref in zip(('value','dx','dy','lap'),columns(X,p,o),deriv)}
    t=.347;dt=.002
    k1=fun(a,t);k2=fun(a+.5*dt*k1,t+.5*dt);k3=fun(a+.5*dt*k2,t+.5*dt);k4=fun(a+dt*k3,t+dt)
    q=a+dt/6*(k1+2*k2+2*k3+k4)
    err['rk4']=float(abs(startup(X,p,c,o,t,dt,[])-q[idx]).max())
    # Independent shifted interpolation and derivative weights from moments.
    old=rng.normal(size=(4,4,len(X)))
    r=np.arange(-4.,1.)
    weights=np.linalg.solve(r[None,:]**np.arange(5)[:,None],np.arange(5))
    extrap=np.linalg.solve(r[None,:4]**np.arange(4)[:,None],np.ones(4))
    val,dx,dy,lap=np.tensordot(extrap,old,axes=1)
    x,y=np.sin(np.pi*X.real),np.sin(np.pi*X.imag)
    ax,ay=F.coef(t+dt)
    val=(dt*(F.NU*lap-ax*y*dx-ay*x*dy)-weights[:4]@old[:,0])/weights[4]
    err['bdf']=float(abs(val-bdf(old,x,y,t,dt)).max())
    if err['rk4']>1e-10 or max(err.values())>2e-6:raise AssertionError(err)
    return err
if __name__=='__main__':
    for n in ['tanh','gaussian','ms']:
        print(n,validate(params(20261219,n)))
