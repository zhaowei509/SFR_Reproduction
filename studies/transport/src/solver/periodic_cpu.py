"""Periodic shear with reaction or periodic compression. Only initial data, velocity and rate enter the solve.
Analytic solutions, independent spatial and temporal tests, and postprocessing are in periodic_ref.py.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import study as st
from study import stamp
import junction as h
import sys
import numpy as np
import torch
import periodic_ref as ref
from scipy.stats.qmc import Sobol
from math import pi,factorial
F=h.F
import time
torch.set_num_threads(1)
h.now=time.perf_counter
def gpu(a):return torch.as_tensor(a,dtype=torch.float64,device="cpu")

def points(t):
    if t.dim==2:
        a=h.J.grids(t.train,.5); b=h.J.grids(t.test,.5)
        assert np.intersect1d(a[:,0],b[:,0]).size==0
    else:
        a,b=[2*Sobol(3,scramble=True,seed=rnd).random_base2(int(np.log2(n)))-1. for n,rnd in [(t.train,t.point_seed),(t.test,t.point_seed+1)]]
        assert len(a)==t.train and len(b)==t.test
        assert len(np.unique(np.vstack([a,b]),axis=0))==len(a)+len(b)
    return a,b

def draw(t):
    gen=np.random.default_rng([t.seed,0])
    return np.column_stack((gen.uniform(-t.r,t.r,(t.width,2*t.dim)),gen.normal(size=t.width)))

def init(X,t):
    return np.sin(pi*X[:,0])

def periodic_pair(z):
    return torch.stack([torch.sin(z),torch.cos(z)],dim=2).flatten(1)

def velocity(X,t):
    y=pi*X[:,1]
    a=t.adv+t.shear*torch.sin(y)*(torch.cos(pi*X[:,2]) if t.dim==3 else 1.)
    if t.case=='compress':a=a*torch.sin(pi*X[:,0])
    v=[a,X[:,1]*0.+t.cy]
    if t.dim==3:v.append(X[:,2]*0.+t.cz)
    return torch.stack(v,dim=1)

def cols(X,p,t,train=True):
    z=periodic_pair(pi*X); w=p[:,:-1].T
    b=torch.tanh(z@w+p[:,-1])
    v=velocity(X,t) if train else None
    deriv=(torch.stack([z[:,1::2],-z[:,::2]],2)*pi)
    A=torch.cat([b,torch.ones_like(b[:,:1])],1)
    if train:
        D=(1.-b*b)*((deriv*v.unsqueeze(-1)).flatten(1)@w)
        return torch.stack([A,torch.cat([D,torch.zeros_like(b[:,:1])],1)])
    return A

def derivatives(X,p,c,t):
    z=periodic_pair(pi*X)
    b=torch.tanh(z@p[:,:-1].T+p[:,-1])
    d=torch.stack([z[:,1::2],-z[:,::2]],2)*pi
    grad=(((1-b*b)*c[:-1])@p[:,:-1]).reshape(len(X),t.dim,2)
    return torch.sum(grad*d,dim=2)

def orbit_jet(X,t):
    """Taylor coefficients of the input map along the autonomous flow."""
    s=[torch.sin(pi*X)]; c=[torch.cos(pi*X)]
    v=[]
    for n in range(4):
        # Compute the nth velocity coefficient directly from the polynomial in s and c.
        prod=lambda j:(s[j][:,1] if t.dim==2 else sum(s[i][:,1]*c[j-i][:,2] for i in range(j+1)))
        a=lambda j:(t.adv if j==0 else 0.)+t.shear*prod(j)
        dx=a(n) if t.case=='shear' else sum(a(i)*s[n-i][:,0] for i in range(n+1))
        flow=[dx,torch.full_like(dx,t.cy if n==0 else 0.)]
        if t.dim==3:flow.append(torch.full_like(dx,t.cz if n==0 else 0.))
        v.append(torch.stack(flow,dim=1))
        s.append((pi/(n+1))*sum(v[j]*c[n-j] for j in range(n+1)))
        c.append((-pi/(n+1))*sum(v[j]*s[n-j] for j in range(n+1)))
    return [torch.stack([i,j],dim=2).flatten(1) for i,j in zip(s,c)]

def jet(X,p,c,t):
    v=[z@p[:,:-1].T for z in orbit_jet(X,t)]
    v[0]+=p[:,-1]
    b=[torch.tanh(v[0])]
    for n in range(1,5):
        b.append(sum(i*v[i]*(int(n==i)-sum(b[j]*b[n-i-j] for j in range(n-i+1))) for i in range(1,n+1))/n)
    u=torch.stack([a@c[:-1] for a in b])
    u[0]+=c[-1]
    return u

def rhs(U,t):
    n=len(U)-1
    sq=[sum(U[j]*U[i-j] for j in range(i+1)) for i in range(n)]
    return torch.stack([-(i+1)*U[i+1]+t.rate*(U[i]-sum(U[j]*sq[i-j] for j in range(i+1))) for i in range(n)])

def rk4(U,h,t):
    a=rhs(U,t);b=rhs(U[:4]+.5*h*a,t)
    c=rhs(U[:3]+.5*h*b,t);d=rhs(U[:2]+h*c,t)
    return U[0]+(h/6)*(a[0]+2*b[0]+2*c[0]+d[0])

def bdf(history,step,t):
    d,c,b,a=history
    u,du=10*a-20*b+15*c-4*d
    f=t.rate*u*(1-u*u)-du
    return (214*a[0]-234*b[0]+122*c[0]-25*d[0]+12*step*f)/77

class Basis(h.Basis):
    # Use exactly the same regularized QR and OMP implementation as in the archived 2D code.
    def __init__(self,X,Z,par,t):
        self.par=par;self.params=gpu(par)
        self.train=cols(X,self.params,t)
        self.test=cols(Z,self.params,t,False)
        self.A=self.train[0]
        self.Q,self.R=torch.linalg.qr(torch.cat([self.A,t.ridge**.5*torch.eye(t.width+1,dtype=X.dtype,device=X.device)]))
    def fit(self,target):
        y=self.Q[:len(target)].T@target
        c=torch.linalg.solve_triangular(self.R,y[:,None],upper=True)[:,0].contiguous()
        state=(self.train.reshape(-1,len(c))@c).reshape(2,-1)
        loss=float(torch.mean((state[0]-target)**2))
        return c,state,loss,y
    def evaluate(self,c):
        return self.test@c

def check(cfg):
    global truth,gradient
    opt=cfg['tasks']
    keys=['case','dim','adv','shear','cy','cz','rate','point_seed','test']
    for t in opt:
        assert all(t[k]==opt[0][k] for k in keys)
        assert t['case'] in ('compress','shear') and t['dim'] in (2,3) and t['N']%100==0
        assert t['case']!='compress' or t['rate']==0.
        assert t['dim']==3 or t['cz']==0.
    q=NS(**opt[0])
    X,Z=points(q)
    with torch.no_grad():
        code=sys.modules[__name__]
        tests=ref.preflight(code,q,X,Z)
    truth=np.stack([ref.exact(Z,j/100.,q) for j in range(101)])
    gradient=ref.gradient(Z,1.,q)
    tests.update(reference=stamp(truth),grad=stamp(gradient),device="CPU single thread",torch=torch.__version__)
    return tests,[h.__file__,h.J.__file__,F.__file__,ref.__file__]

@torch.no_grad()
def integrate(t,raw):
    X,Z=points(t)
    assert len(X)>t.width
    n=t.N;step=1./n
    history=[];fields=[];events=[];loss=[];pn=[];cn=[];norms=[]
    start=h.now()
    train,test=gpu(X),gpu(Z)
    b=Basis(train,test,draw(t),t)
    last=-t.gap
    for j in range(n+1):
        if j%50==0:st.checkstop(raw)
        if j==0:g=gpu(init(X,t))
        elif j<=3:g=torch.cat([rk4(jet(pts,b.params,c,t),step,t) for pts in train.split(1024)])
        else:g=bdf(history,step,t)
        c,state,e,y=b.fit(g)
        if t.method=='sfr' and j>0 and e>t.tau and j-last>=t.gap:
            ids,ratio=b.select(g,y,t)
            new=F.renew(b.par,c.cpu().numpy(),ids,j,t)
            assert np.array_equal(new[:len(ids)],b.par[ids])
            b=Basis(train,test,new,t)
            before=e
            c,state,e,y=b.fit(g)
            last=j
            events.append(dict(step=j,p=len(ids),ratio=ratio,pre=before,post=e))
        history=(history+[state])[-4:]
        loss.append(e)
        norms.append(float(torch.linalg.vector_norm(c)))
        if j%(n//4)==0:
            pn.append(b.par.copy());cn.append(c.cpu().numpy().copy())
        bad=not np.isfinite(e) or not float(state[0].abs().max())<5.
        if j%(n//100)==0:
            field=b.evaluate(c).cpu().numpy()
            fields.append(field)
            bad=bad or not np.isfinite(field).all() or abs(field).max()>5.
        if bad:
            return dict(status='failed',message='amplitude or finiteness test',stopped=j,seconds=h.now()-start,updates=len(events)),None
    sec=h.now()-start
    assert len(fields)==101 and len(pn)==5
    G=derivatives(test,b.params,c,t).cpu().numpy()
    return dict(status='completed',updates=len(events),events=events,seconds=sec,initial_par=stamp(pn[0]),
                initial_c=stamp(cn[0]),initial_u=stamp(fields[0]),train_sha=stamp(X),test_sha=stamp(Z),
                max_cnorm=max(norms)),dict(X=X,Z=Z,par=np.stack(pn),c=np.stack(cn),U=np.stack(fields),
                loss=np.array(loss),grad=G,cnorm=np.array(norms))

def solve(t,raw):
    q,a=integrate(NS(**t),raw)
    if a is not None:
        q.update(**h.score(a['U'],truth),gradient=np.linalg.norm(a['grad']-gradient)/np.linalg.norm(gradient))
        # Independent CPU replay of terminal solution on test grid.
        v=ref.network(a['Z'],a['par'][-1],a['c'][-1])
        q['terminal_gap']=float(np.linalg.norm(a['U'][-1]-v)/np.linalg.norm(truth[-1]))
        assert q['terminal_gap']<max(1e-11,1e-3*q['final'])
    return q,a
