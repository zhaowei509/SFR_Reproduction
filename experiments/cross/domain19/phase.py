"""Allen-Cahn solver on nonperiodic domains, matched to SDTM's shifted BDF.
No reference arrays enter the evolution. Use verify.py in this directory via
the campaign's preflight to test boundary derivatives and RK4 targets.
"""
import sys,math,hashlib,json,time
from types import SimpleNamespace
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import deep,fem
from deep import np,f
from scipy.linalg import qr,solve_triangular
from functools import lru_cache
from fem import EPS,T
from batch import dump,digest

def indices(n):return [(i,k-i) for k in range(n+1) for i in range(k+1)]
@lru_cache(None)
def parts(i,j):
    return [((a,b),(i-a,j-b)) for a in range(i+1) for b in range(j+1)]
def prod(a,b,k):
    return sum(a[l]*b[r] for l,r in parts(*k) if l in a and r in b)
def bjet(z,alpha,n):
    # d=1-(x²+y²)*P^(-2/5); Taylor recurrence uses P D(P^a)=a P^a D(P)
    # where D is the Euler operator in the spatial increments.
    P={}
    for i,j in indices(min(n,5)):
        P[i,j]=alpha*math.comb(5,i+j)*math.comb(i+j,i)*((1j**j)*z**(5-i-j)).real
    P[0,0]=P[0,0]+1
    if P[0,0].min()<=0:raise ValueError('outside boundary chart')
    a=-.4
    H={(0,0):P[0,0]**a}
    for k in indices(n)[1:]:
        H[k]=sum((a*sum(l)-sum(r))*P[l]*H[r] for l,r in parts(*k) if sum(l) and l in P)/(sum(k)*P[0,0])
    R={(0,0):abs(z)**2,(1,0):2*z.real,(0,1):2*z.imag,(2,0):1.,(0,2):1.}
    return {k:float(sum(k)==0)-prod(H,R,k) for k in indices(n)}
def affine_jet(z,P,net,n):
    u=z.real[:,None]*P[:,0]+z.imag[:,None]*P[:,1]+P[:,2]
    # Taylor derivatives of the scalar activation at the affine argument.
    vals=[np.tanh(u) if net=='tanh' else np.exp(-.5*u**2)]
    for k in range(1,n+1):
        if net=='tanh':
            vals.append((float(k==1)-sum(vals[j]*vals[k-1-j] for j in range(k)))/k)
        else:
            vals.append((-u*vals[k-1]-(vals[k-2] if k>1 else 0))/k)
    return {(i,j):vals[i+j]*(math.comb(i+j,i)*P[:,0]**i*P[:,1]**j) for i,j in indices(n)}
def hidden(z,P,o,n):
    if o.net!='ms':return affine_jet(z,P,o.net,n)
    w,b,a=deep.first(o.seed)
    H=affine_jet(z,np.column_stack([w*a[:,None],b]),'tanh',n)
    v={k:(h/a)@P[:,:-1].T for k,h in H.items()}
    v[0,0]+=P[:,-1]
    out={(0,0):np.tanh(v[0,0])}
    slope={}
    for k in indices(n):
        if sum(k):
            out[k]=sum(sum(l)*v[l]*slope[r] for l,r in parts(*k) if sum(l))/sum(k)
        if sum(k)<n:slope[k]=float(sum(k)==0)-prod(out,out,k)
    return out
def fitted_jet(z,P,c,o,n=8):
    H=hidden(z,P,o,n)
    h={k:v@c[:-1] for k,v in H.items()}
    h[0,0]+=c[-1]
    d=bjet(z,o.alpha,n)
    return {k:prod(d,h,k) for k in h}
def columns(z,P,o,n):
    h=hidden(z,P,o,n)
    d={k:r[:,None] for k,r in bjet(z,o.alpha,n).items()}
    def column(k):return np.column_stack([prod(d,h,k),d[k]])
    U=column((0,0))
    if n==0:return U
    if n==1:return U,column((1,0)),column((0,1))
    return U,2*(column((2,0))+column((0,2)))
def rhs(u,n):
    sq={k:prod(u,u,k) for k in indices(n)}
    out={}
    for i,j in indices(n):
        lap=(i+1)*(i+2)*u[i+2,j]+(j+1)*(j+2)*u[i,j+2]
        out[i,j]=EPS**2*lap+u[i,j]-prod(u,sq,(i,j))
    return out
def rk4(u,h):
    add=lambda v,b:{k:u[k]+b*h*x for k,x in v.items()}
    a=rhs(u,6)
    b=rhs(add(a,.5),4)
    c=rhs(add(b,.5),2)
    e=rhs(add(c,1.),0)
    return u[0,0]+h*(a[0,0]+2*b[0,0]+2*c[0,0]+e[0,0])/6
def bdf(hist,h):
    d,c,b,a=hist[-4:]
    v,lap=10*a-20*b+15*c-4*d
    return (214*a[0]-234*b[0]+122*c[0]-25*d[0]+12*h*(EPS**2*lap+v-v**3))/77
def draw(o,r=None):
    return deep.draw(o,r) if o.net=='ms' else f.draw(o,r)
class Basis(f.Basis):
    def __init__(self,z,test,par,o,diagnose):
        self.par=par
        self.A,self.V=columns(z,par,o,2)
        self.Q,self.R=qr(np.vstack((self.A,np.sqrt(o.ridge)*np.eye(len(par)+1))),mode='economic',check_finite=False)
        self.test=None
        self.diagnose=diagnose
    def evaluation(self,test,o,c):
        if self.test is None:
            self.test=columns(test,self.par,o,1) if self.diagnose else (columns(test,self.par,o,0),)
        return [A@c for A in self.test]

def startup(z,P,c,o,h):
    return np.concatenate([rk4(fitted_jet(q,P,c,o),h) for q in np.array_split(z,max(1,math.ceil(len(z)/256)))])
def solve(o,method,z,test,diag=True,trial='sfr',K=None):
    tic=time.perf_counter()
    h=T/o.steps
    B=Basis(z,test,draw(o,o.tuned_r if method=='tuned' else o.r),o,diag)
    hist=[];last=-o.gap
    events=[];save=[];pred=[];energy=[];loss=[];norm=[];ret=None
    for k in range(o.steps+1):
        if k==0:g=fem.initial(z)
        elif k<=3:g=startup(z,B.par,c,o,h)
        else:g=bdf(hist,h)
        c,u,mse,y=B.fit(g)
        if method=='sfr' and k and mse>o.tau and k-last>=o.gap:
            if trial=='sfr':
                ids,ratio=B.select(g,y,o)
            else:
                assert K and 1<=K<=o.width
                ids=ordered(B,c,y,o,k,trial,K)
                ratio=None
            p=B.par[ids].copy()
            new=f.renew(B.par,c,ids,k,o)
            assert np.array_equal(new[:len(ids)],p)
            B=Basis(z,test,new,o,diag)
            prev=mse;c,u,mse,y=B.fit(g)
            events.append(dict(step=k,p=len(ids),pre=float(prev),post=float(mse),ratio=ratio))
            last=k
        if not np.isfinite(u).all() or max(abs(u))>5:
            raise FloatingPointError('divergence at step %d'%k)
        hist.append(np.stack((u,B.V@c)));hist=hist[-4:]
        loss.append(float(mse));norm.append(float(np.linalg.norm(c)))
        if k%(o.steps//100)==0:
            val=B.evaluation(test,o,c)
            if not np.isfinite(val[0]).all() or max(abs(val[0]))>5:raise FloatingPointError('test range at %d'%k)
            pred.append(val[0])
            if diag:energy.append(float(np.mean(.5*EPS**2*(val[1]**2+val[2]**2)+.25*(1-val[0]**2)**2)))
        if k%(o.steps//3)==0:save.append((B.par.copy(),c.copy()))
    return dict(pred=np.stack(pred),saved=save,energy=energy,events=events,loss=loss,norms=norm,seconds=time.perf_counter()-tic)
def ordered(B,c,y,o,step,trial,K):
    if trial=='coef':return np.argsort(-abs(c[:-1]),kind='stable')[:K].tolist()
    if trial=='random':return np.random.default_rng([o.seed,19,step]).choice(o.width,K,replace=False).tolist()
    if trial!='omp':raise ValueError(trial)
    # Same normalised reorthogonalised pursuit, with a fixed budget.
    A=B.R;v=y.copy();Q=np.empty((len(y),K+1),order='F')
    norms=np.linalg.norm(A,axis=0);ids=[];j=len(y)-1
    for i in range(K):
        x=A[:,j].copy()
        prev=Q[:,:i]
        if i:
            x-=prev@(prev.T@x)
            x-=prev@(prev.T@x)
        x/=np.linalg.norm(x)
        Q[:,i]=x
        v-=x*(x@v)
        score=abs(A.T@v)/norms
        score[ids+[-1]]=-1
        j=int(np.argmax(score));ids.append(j)
    return ids
def fields(result,o,z):
    return np.stack([np.concatenate([columns(q,p,o,0)@c for q in np.array_split(z,max(1,math.ceil(len(z)/1024)))]) for p,c in result['saved']])
def preflight(o):
    # Compare against independently differentiated Chebyshev tensor grids at interior points.
    rng=np.random.default_rng(503)
    P=draw(o)[:12]*.4
    c=rng.normal(size=len(P)+1)*.12
    def direct(z):
        xy=np.column_stack([z.real,z.imag])
        if o.net=='ms':
            w,b,a=deep.first(o.seed)
            xy=np.tanh(xy@w.T*a+b)/a
        q=xy@P[:,:-1].T+P[:,-1]
        h=np.exp(-q*q/2) if o.net=='gaussian' else np.tanh(q)
        d=1-abs(z)**2*(1+o.alpha*abs(z)**5*np.cos(5*np.angle(z)))**(-.4)
        return d*(h@c[:-1]+c[-1])
    z0=fem.testpoints(13,o.alpha,153)*.46
    n=20
    x=np.cos(np.arange(n+1)*np.pi/n)
    a=(-1.)**np.arange(n+1);a[[0,-1]]*=2.
    D=a[:,None]/a[None,:]/(x[:,None]-x[None,:]+np.eye(n+1))
    D-=np.diag(D.sum(1));D/=.18;D2=D@D
    grid=z0[:,None,None]+.18*(x[None,:,None]+1j*x[None,None,:])
    u=direct(grid.ravel()).reshape(grid.shape)
    def lap(v):return D2@v+v@D2.T
    def F(v):return EPS**2*lap(v)+v-v**3
    def center(v):return v[:,n//2,n//2]
    h=.009
    k1=F(u);k2=F(u+h*k1/2);k3=F(u+h*k2/2);k4=F(u+h*k3)
    expected=center(u+h/6*(k1+2*k2+2*k3+k4))
    J=fitted_jet(z0,P,c,o)
    A,V=columns(z0,P,o,2)
    X,Xx,Xy=columns(z0,P,o,1)
    err=dict(value=max(abs(center(u)-A@c)),dx=max(abs(center(D@u)-Xx@c)),dy=max(abs(center(u@D.T)-Xy@c)),
             lap=max(abs(center(lap(u))-V@c)),rk4=max(abs(expected-rk4(J,h))),boundary=max(abs(columns(fem.boundary(o.alpha),P,o,0)@c)))
    t=np.arange(-4.,1.)
    derivative=np.linalg.solve(t[None,:]**np.arange(5)[:,None],np.arange(5))
    ext=np.linalg.solve(t[None,:4]**np.arange(4)[:,None],np.ones(4))
    H=rng.normal(size=(4,2,len(z0)))
    v,lapv=np.tensordot(ext,H,axes=1)
    target=(h*(EPS**2*lapv+v-v**3)-derivative[:4]@H[:,0])/derivative[4]
    err['bdf']=max(abs(target-bdf(H,h)))
    if max(err.values())>2e-7 or err['rk4']>5e-10:raise AssertionError(err)
    return {k:float(v) for k,v in err.items()}
def options(seed,alpha,net,**kw):
    p=dict(seed=seed,net=net,alpha=alpha,r=1.,test=4096,tuned_r=3.,width=180,n=1600,
           steps=1200,gap=48,ridge=1e-20,tau=1e-10,sigma=.4,kappa=100.,map='physical')
    p.update(kw)
    return SimpleNamespace(**p)
if __name__=='__main__':
    deep.validate_source()
    with f.threadpool_limits(limits=1):
        for a in [0.,.55]:
            for net in ['tanh','gaussian','ms']:
                print(a,net,preflight(options(20261219,a,net)))
