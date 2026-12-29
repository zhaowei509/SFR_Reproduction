"""Independent DDAD-DT implementation for the 1D problem (Yang & Wang, arXiv:2604.23999v1).

All tensors in double precision. Distribution training uses augmented QR on GPU.
The unregularized final solve uses a cached rank-revealing QR on the CPU.
No reference data enter this file. Non-specified choices are in OPTIONS.
"""
from study import *
import scipy.linalg as la
import torch
nu=.01/math.pi
OPTIONS=dict(m=700,n=1500,r0=4.,lo=.25,hi=150.,boundary=100.,lr=.5,adam_steps=15,
             ridge=1.e-7,adam_eps=1.e-8,tauk=.5,taul=.5,eps=2.e-14,
             start='IMEX Euler',scheme='IMEX BDF2 explicit nonlinear extrapolation',
             nodes='uniform interior',rank='eps*max(shape)*abs(R11)',device='cuda+single-thread CPU')
def now():
    torch.cuda.synchronize()
    return time.perf_counter()
def uniform(n):
    return np.linspace(-1,1,n+2,dtype=np.float64)[1:-1]
def draw(seed,m):
    rng=np.random.default_rng(seed)
    return tuple(rng.uniform(-1.,1.,m) for i in range(2))
def matrix(x,wb,r,deriv=False):
    w,b=wb
    z=(x[:,None]-b)*(r*w)
    a=np.exp(-z*z)
    if not deriv:return a
    return a,-2*(r*w)*z*a,2*(r*w)**2*(2*z*z-1)*a
class QR:
    """Basic unregularized solution on the numerical column space (as in QR with pivoting)."""
    def __init__(self,A):
        q,R,p=la.qr(A,mode='economic',pivoting=True,check_finite=True)
        diag=abs(np.diag(R))
        k=int(np.sum(diag>diag[0]*max(A.shape)*np.finfo(float).eps))
        assert k>0 and min(diag[:k])>0
        self.k=k
        self.cols=p[:k]
        self.r=np.asfortranarray(R[:k,:k])
        self.qt=np.ascontiguousarray(q[:,:k].T)
    def __call__(self,b):
        return la.solve_triangular(self.r,self.qt@b,check_finite=False)
def eq(x,params,r,h,alpha,cfg):
    A,Ax,Axx=matrix(x,params,r,True)
    B=matrix(np.array([-1.,1.]),params,r)
    op=alpha*A-h*nu*Axx
    qr=QR(np.vstack([op,cfg['boundary']*B]))
    return qr,tuple(np.asfortranarray(M[:,qr.cols]) for M in (A,Ax,op,B))
def gradient(U,y,reg,r):
    z=r*U
    A=torch.exp(-z.square())
    C=torch.cat((A,reg),0)
    b=torch.cat((y,reg.new_zeros(reg.shape[0])))
    w=torch.linalg.lstsq(C,b[:,None],driver='gels').solution[:,0]
    residual=A@w-y
    grad=residual@((-2*U*z*A)@w)
    obj=(residual@residual+(reg[0,0]**2)*(w@w))*.5
    return torch.stack((obj,grad))
def learn(r,U,data,reg,cfg):
    y=U.new_tensor(data)
    a=b=0.
    r0=r
    for it in range(1,cfg['adam_steps']+1):
        f,g=gradient(U,y,reg,r).tolist()
        if it==1:f0=f
        if not math.isfinite(f+g):raise FloatingPointError('Adam nonfinite')
        a=.9*a+.1*g
        b=.999*b+.001*g*g
        r-=cfg['lr']*(a/(1-.9**it))/(math.sqrt(b/(1-.999**it))+cfg['adam_eps'])
        r=max(cfg['lo'],min(cfg['hi'],r))
    return r,(r0,r,f0,f)
def target(u,ux,old,oldx,h):
    if old is None:return 1.,u-h*(u*ux)
    return 1.5,2*u-.5*old-h*(2*u*ux-old*oldx)
def delta(e,el,cfg):
    return max(e-el,0.)/max(el,cfg['eps']),abs(e-el)/max(min(e,el),cfg['eps'])
def run(t,raw,cfg=OPTIONS):
    n,m,N=cfg['n'],cfg['m'],t['N']
    assert N%100==0
    h=1./N
    times=dict(init=0.,learn=0.,build=0.,solve=0.,test=0.,resolves=0.)
    tic=now()
    x=uniform(n)
    xt=-1+(np.arange(4096)+.5)/2048.
    wb=draw(t['seed'],m)
    r=cfg['r0']
    U=torch.tensor((x[:,None]-wb[1])*wb[0],device='cuda',dtype=torch.float64)
    reg=math.sqrt(cfg['ridge'])*torch.eye(m,device='cuda',dtype=torch.float64)
    # Algorithm 3 takes the prescribed initial function as the starting state.
    u=-np.sin(np.pi*x)
    ux=-np.pi*np.cos(np.pi*x)
    old=oldx=None
    tests=[-np.sin(np.pi*xt)]
    key=None
    reference=None
    history=[];events=[]
    times['init']=now()-tic
    for step in range(1,N+1):
        if step%20==0:
            checkstop(raw)
            if now()-tic>1200:raise TimeoutError(step)
        alpha,v=target(u,ux,old,oldx,h)
        b=np.r_[v,0.,0.]
        for rep in (0,1):
            start=time.perf_counter()
            if key!=(alpha,r):
                qr,(A,Ax,op,B)=eq(x,wb,r,h,alpha,cfg)
                key=(alpha,r)
                times['build']+=time.perf_counter()-start
            t1=time.perf_counter()
            w=qr(b)
            y=A@w
            err=op@w-v
            e=float(np.linalg.norm(err)/math.sqrt(n))
            if not math.isfinite(e) or np.max(abs(y))>5:
                raise FloatingPointError(('unstable',step,e,r))
            if reference is None:reference=e
            pos,change=delta(e,reference,cfg)
            history.append((step,rep,e,reference,pos,change,r,qr.k,np.max(abs(B@w))))
            # Alg. 3 lines 13-15 apply also on the re-solve branch.
            if change>cfg['taul']:reference=e
            times['solve']+=time.perf_counter()-t1
            if rep:times['resolves']+=time.perf_counter()-start
            if rep or pos<cfg['tauk']:break
            tl=now()
            r,learn_info=learn(r,U,y,reg,cfg)
            times['learn']+=now()-tl
            events.append([step,*learn_info])
        old,oldx,u,ux=u,ux,y,Ax@w
        if step%(N//100)==0:
            t1=time.perf_counter()
            val=matrix(xt,(wb[0][qr.cols],wb[1][qr.cols]),r)@w
            tests.append(val)
            times['test']+=time.perf_counter()-t1
    sec=now()-tic
    a=np.array(tests)
    path=np.asarray(history)
    assert len(path)==N+len(events) and np.array_equal(path[path[:,1]==1,0],[e[0] for e in events])
    assert np.array_equal(path[path[:,1]==0,0],np.arange(1,N+1))
    assert a.shape==(101,4096) and np.isfinite(a).all()
    return dict(status='completed',seconds=sec,updates=len(events),timings=times,
                final_r=r,first_r=cfg['r0'],max_boundary=max(path[:,8]),events=events,
                rank=[int(min(path[:,7])),int(max(path[:,7]))],draw_sha=stamp(wb)),a,path
def check():
    x=uniform(89)
    wb=draw(45539,29)
    h=1/500.
    r=8.
    A,Ax,Axx=matrix(x,wb,r,True)
    dz=1.e-19
    np.testing.assert_allclose(Ax,matrix(x+1j*dz,wb,r).imag/dz,rtol=1.e-12,atol=4.e-15)
    np.testing.assert_allclose(Axx,matrix(x+1j*dz,wb,r,True)[1].imag/dz,rtol=1.e-12,atol=5.e-14)
    y=np.sin(9*x)+.3*np.sin(33*x)
    lam=1.e-4
    U=torch.tensor((x[:,None]-wb[1])*wb[0],device='cuda',dtype=torch.float64)
    reg=math.sqrt(lam)*torch.eye(len(wb[0]),device='cuda',dtype=U.dtype)
    f,g=gradient(U,U.new_tensor(y),reg,r).tolist()
    def obj(s):
        C=np.vstack((matrix(x,wb,s),reg.cpu().numpy()))
        b=np.r_[y,np.zeros(len(wb[0]))]
        return float(np.linalg.norm(C@np.linalg.lstsq(C,b,rcond=None)[0]-b)**2/2)
    grad=(obj(r+1.e-4)-obj(r-1.e-4))/2.e-4
    assert abs(f-obj(r))<1.e-10 and abs(grad-g)<2.e-8*max(1.e-6,abs(g))
    # Full-rank tall QR and manufactured unsteady forced Burgers.
    C=np.random.default_rng(315).standard_normal((89,35));q=QR(C)
    np.testing.assert_allclose(C[:,q.cols]@q(y),C@np.linalg.lstsq(C,y,rcond=None)[0],atol=8.e-14)
    def sample(t):return np.exp(t)*np.sin(np.pi*x),np.exp(t)*np.pi*np.cos(np.pi*x)
    u,ux=sample(.53)
    f=u+u*ux+nu*math.pi**2*u
    errors=[]
    for h in (.01,.005,.0025):
        c,v=target(*sample(.53-h),*sample(.53-2*h),h)
        errors.append(float(np.linalg.norm(c*u+h*nu*math.pi**2*u-v-h*f)))
    assert min(np.log2(np.array(errors[:-1])/errors[1:]))>2.94
    assert delta(.1,.2,OPTIONS)==(0.,1.) and delta(.2,.1,OPTIONS)==(1.,1.)
    return dict(fd=grad,gradient=g,local_errors=errors,derivatives='complex step',qr='independent SVD')
