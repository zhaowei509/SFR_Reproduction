"""Exploratory SFR on a smooth star. Only the initial condition enters the solver.

Uses tanh or Gaussian ridges on physical inputs or an optional disk map. Both
hidden features and the constant output are multiplied by d=1-|Z|^2.
The same inputs, basis and regularization are used in each pair.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse, hashlib, json, math, time, platform, sys
import scipy
from pathlib import Path
import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.stats.qmc import Sobol
from threadpoolctl import threadpool_limits

# Same reduced, reorthogonalized OMP prefix as ../residual_omp.py.
# The final column is the coefficient of d, always part of the fit.
def prefix(A,y,limit):
    a=np.asfortranarray(A)
    v=y.copy()
    m=len(y)-1
    assert a.shape==(m+1,m+1) and limit>=0
    norm=np.sqrt(np.einsum('ij,ij->j',a,a))
    if not (np.isfinite(y).all() and np.isfinite(norm).all() and np.all(norm>0)):
        raise FloatingPointError('invalid reduced system')
    scale=1/norm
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
        if not length>np.finfo(float).eps*max(1.,norm[index]):
            raise FloatingPointError('dependent column')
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
    return order,extra

def renew(params,c,ids,step,o):
    keep=params[ids]
    count=len(params)-len(ids)
    prob=np.abs(c[ids])
    prob=prob/prob.sum() if prob.sum()>0 else None
    rng=np.random.default_rng([o.seed,1,step])
    w=keep.std(0)
    fallback=np.maximum(params.std(0),1e-3)
    w=np.where(w==0,fallback,w)
    w[-1]=max(w[-1],fallback[-1])
    parents=keep[rng.choice(len(keep),size=count,p=prob)]
    children=parents+o.sigma*w*rng.normal(size=parents.shape)
    return np.vstack((keep,children))

def radius(theta,o):
    return (1-o.alpha*np.cos(5*theta))**(-.2)

def disk(z,o):
    return z/(1+o.alpha*(z**5).real)**.2

def star(Z,o):
    return Z/(1-o.alpha*(Z**5).real)**.2

def velocity(z,o):
    return o.omega*z*(1j-o.alpha*(z**5).imag)

def initial(z,o):
    Z=disk(z,o)
    return 2*(1-abs(Z)**2)*Z.real

def exact(z,t,o):
    Z=disk(z,o)
    a=2*(1-abs(Z)**2)*(Z*np.exp(-1j*o.omega*t)).real
    return a/np.sqrt(a*a+(1-a*a)*np.exp(-2*o.rate*t))

def points(n,seed,o):
    R=radius(0,o)
    s=Sobol(2,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(6*n))))
    z=R*((2*s[:,0]-1)+1j*(2*s[:,1]-1))
    z=z[np.abs(z)<radius(np.angle(z),o)]
    assert len(z)>=n
    return z[:n]

def orbit(z,o,k):
    """Taylor coefficients along the autonomous flow with physical time s."""
    if o.map=='disk':
        f=disk(z,o)
        return [f*(1j*o.omega)**j/math.factorial(j) for j in range(k+1)]
    # z'(s)=omega z(s) [i-alpha Im(z(s)^5)]. Real Taylor coefficients
    # of Im(z(s)^5) obtained by polynomial convolution.
    p=[z]
    for j in range(k):
        power=[np.ones_like(z)]+[np.zeros_like(z)]*j
        for _ in range(5):
            power=[sum(power[l]*p[i-l] for l in range(i+1)) for i in range(j+1)]
        p.append(o.omega*(1j*p[j]-o.alpha*sum(p[j-i]*power[i].imag for i in range(j+1)))/(j+1))
    return p

def basis(z,par,o,k=0):
    """Columns of the trial basis and Taylor coefficients along v."""
    d=(1-abs(disk(z,o))**2)[:,None]
    f=orbit(z,o,k)
    W=par[:,:2].T
    h=[np.stack((p.real,p.imag),axis=1)@W for p in f]
    h[0]+=par[:,2]
    if o.net=='tanh':
        b=[np.tanh(h[0])]
        for n in range(1,k+1):
            b.append(sum((i*h[i])*((1. if n==i else 0.)-sum(b[j]*b[n-i-j] for j in range(n-i+1))) for i in range(1,n+1))/n)
    elif o.net=='gaussian':
        # f=exp(-h^2/2) gives f'=-h'*(h*f), exactly as in ../features.py.
        b=[np.exp(-.5*h[0]**2)]
        prod=[]
        for n in range(1,k+1):
            prod.append(sum(h[j]*b[n-1-j] for j in range(n)))
            b.append(-sum(i*h[i]*prod[n-i] for i in range(1,n+1))/n)
    else:
        raise ValueError(o.net)
    return [np.hstack((d*r,d if i==0 else np.zeros_like(d))) for i,r in enumerate(b)]

def jet_rhs(U,o):
    """For U=(u, Du, D^2u/2!,...), return the jet for -Du+a(u-u^3)."""
    n=len(U)-1
    sq=[sum(U[j]*U[i-j] for j in range(i+1)) for i in range(n)]
    return np.stack([-(i+1)*U[i+1]+o.rate*(U[i]-sum(U[j]*sq[i-j] for j in range(i+1))) for i in range(n)])

def rk4(U,h,o):
    k1=jet_rhs(U,o)
    k2=jet_rhs(U[:4]+.5*h*k1,o)
    k3=jet_rhs(U[:3]+.5*h*k2,o)
    k4=jet_rhs(U[:2]+h*k3,o)
    return U[0]+h*(k1[0]+2*k2[0]+2*k3[0]+k4[0])/6

def bdf(H,h,o):
    d,c,b,a=H[-4:]
    v=10*a-20*b+15*c-4*d
    return (214*a[0]-234*b[0]+122*c[0]-25*d[0]+12*h*jet_rhs(v,o)[0])/77

def draw(o,r=None):
    if r is None:r=o.r
    gen=np.random.default_rng([o.seed,0])
    return np.column_stack((gen.uniform(-r,r,(o.width,2)),gen.normal(size=o.width)))

class Basis:
    def __init__(self,z,test,par,o):
        self.par=par
        self.A,self.V=basis(z,par,o,1)
        self.Q,self.R=qr(np.vstack((self.A,np.sqrt(o.ridge)*np.eye(len(par)+1))),mode='economic')
        self.test=basis(test,par,o)[0]
    def fit(self,g):
        y=self.Q[:len(g)].T@g
        c=solve_triangular(self.R,y)
        u=self.A@c
        return c,u,np.mean((u-g)**2),y
    def select(self,g,y,o):
        j0=np.linalg.norm(np.r_[g,np.zeros(len(y))]-self.Q@y)**2
        ids,extra=prefix(self.R,y,j0*(o.kappa**2-1))
        ratio=math.sqrt(1+extra/j0)
        if len(ids)<o.width:
            assert ratio<=o.kappa*(1+1e-10)
        return ids,ratio

def validate(o):
    """Independent spatial finite differences, characteristic RK4 by FFT,
    exact initial/boundary data, PDE and BDF4-2 stencil from moments."""
    rng=np.random.default_rng(832)
    z=points(27,18103,o)*.93
    Z=disk(z,o)
    err={}
    err['inverse']=float(np.max(abs(star(Z,o)-z)))
    err['initial']=float(np.max(abs(initial(z,o)-exact(z,0.,o))))
    eps=1e-5
    theta=2*np.pi*np.arange(1000)/1000
    edge=np.exp(1j*theta)*radius(theta,o)
    err['edge_exact']=float(np.max(abs(exact(edge,1.,o))))
    vel=velocity(z,o)
    err['flow']=float(np.max(abs((star(Z*np.exp(1j*o.omega*eps),o)-star(Z*np.exp(-1j*o.omega*eps),o))/(2*eps)-vel)))
    at=.43
    dt=(exact(z,at+eps,o)-exact(z,at-eps,o))/(2*eps)
    dv=(exact(z+eps*vel,at,o)-exact(z-eps*vel,at,o))/(2*eps)
    e=exact(z,at,o)
    err['pde']=float(max(abs(dt+dv-o.rate*(e-e**3))))
    p=draw(o)[:14]/2
    cc=rng.normal(size=len(p)+1)/8
    H=np.stack([a@cc for a in basis(z,p,o,4)])
    df=((basis(z+eps*vel,p,o)[0]-basis(z-eps*vel,p,o)[0])@cc)/(2*eps)
    err['directional']=float(max(abs(H[1]-df)))
    N=512
    arc=star(Z[:,None]*np.exp(2j*np.pi*np.arange(N)[None,:]/N),o)
    u=(basis(arc.ravel(),p,o)[0]@cc).reshape(arc.shape)
    ik=-2j*np.pi*o.omega*np.fft.fftfreq(N,d=2*np.pi/N)
    op=lambda v:np.fft.ifft(ik*np.fft.fft(v,axis=-1),axis=-1).real+o.rate*(v-v**3)
    h=.01
    a=op(u); b=op(u+.5*h*a); c=op(u+.5*h*b); d=op(u+h*c)
    err['rk4']=float(max(abs(rk4(H,h,o)-(u+h*(a+2*b+2*c+d)/6)[:,0])))
    hist=rng.normal(size=(4,2,len(z)))
    x=np.arange(-4.,1.)
    deriv=np.linalg.solve(x[None,:]**np.arange(5)[:,None],np.arange(5))
    ext=np.linalg.solve(x[None,:4]**np.arange(4)[:,None],np.ones(4))
    a,b=np.tensordot(ext,hist,axes=1)
    g=(h*(-b+o.rate*(a-a**3))-deriv[:4]@hist[:,0])/deriv[4]
    err['bdf']=float(max(abs(bdf(hist,h,o)-g)))
    A=rng.normal(size=(22,10))
    q,R=qr(A,mode='economic');rhs=rng.normal(size=22)
    y=q.T@rhs
    res=np.linalg.norm(rhs-q@y)**2
    ids,extra=prefix(R,y,.1*res)
    B=A[:,[9]+ids]
    err['prefix']=float(abs(res+extra-np.linalg.norm(rhs-B@np.linalg.lstsq(B,rhs,rcond=None)[0])**2))
    if max(err.values())>1e-6:
        raise ValueError(err)
    return err

def solve(method,z,test,o,base,first,setup_time):
    t0=time.perf_counter()
    B=base
    history=[];events=[];saved=[];u_test=[];loss=[];norms=[]
    h=1./o.steps
    last=-o.gap
    for step in range(o.steps+1):
        if step==0:g=initial(z,o)
        elif step<=3:g=rk4(np.stack([a@c for a in basis(z,B.par,o,4)]),h,o)
        else:g=bdf(history,h,o)
        c,u,mse,y=first if step==0 else B.fit(g)
        if method=='sfr' and step and mse>o.tau and step-last>=o.gap:
            ids,ratio=B.select(g,y,o)
            prev=mse
            B=Basis(z,test,renew(B.par,c,ids,step,o),o)
            c,u,mse,y=B.fit(g)
            last=step
            events.append(dict(step=step,p=len(ids),ratio=ratio,pre=float(prev),post=float(mse)))
        if not np.isfinite(u).all() or max(abs(u))>5:raise FloatingPointError(f'Unstable fit at step {step}')
        history.append(np.stack((u,B.V@c)))
        history=history[-4:]
        loss.append(mse)
        norms.append(np.linalg.norm(c))
        if step%(o.steps//100)==0:u_test.append(B.test@c)
        if step%(o.steps//3)==0:saved.append((B.par.copy(),c.copy()))
    assert len(saved)==4 and len(u_test)==101
    return dict(pred=np.stack(u_test),loss=np.array(loss),norms=np.array(norms),events=events,saved=saved,seconds=setup_time+time.perf_counter()-t0)

def metrics(pred,truth):
    e=np.linalg.norm(pred-truth,axis=1)
    v=np.linalg.norm(truth,axis=1)
    w=np.ones(len(e)); w[[0,-1]]=.5
    return dict(est=float(np.sqrt(w@(e**2)/(w@(v**2)))),final=float(e[-1]/v[-1]),peak=float((e/v).max()),initial=float(e[0]/v[0]),max_abs=float(np.max(abs(pred-truth))))

def renderdata(pairs,o):
    axis=np.linspace(-1.02*radius(0,o),1.02*radius(0,o),o.grid)
    z=axis[None,:]+1j*axis[:,None]
    mask=abs(z)<radius(np.angle(z),o)
    t=np.arange(4)/3.
    theta=np.linspace(0,2*np.pi,721)
    bd=np.exp(1j*theta)*radius(theta,o)
    out=dict(x=axis,y=axis,mask=mask,t=t,boundary=np.column_stack((bd.real,bd.imag)))
    g=np.full((4,)+mask.shape,np.nan)
    g[:,mask]=exact(z[mask][None,:],t[:,None],o)
    out['truth']=g
    for name,pair in pairs.items():
        field=np.full_like(g,np.nan)
        bmax=[]
        for i,(par,c) in enumerate(pair['saved']):
            field[i,mask]=np.concatenate([basis(zz,par,o)[0]@c for zz in np.array_split(z[mask],max(1,math.ceil(mask.sum()/2048)))])
            bmax.append(float(np.max(abs(basis(bd,par,o)[0]@c))))
        out[name]=field
        pair['boundary_max']=max(bmax)
        pair['snapshot_errors']=list(np.linalg.norm(field[:,mask]-g[:,mask],axis=1)/np.linalg.norm(g[:,mask],axis=1))
    return out

def save_json(p,a):
    p.write_text(json.dumps(a,indent=2,allow_nan=False)+'\n',encoding='utf8')

def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--out',type=Path,required=True)
    for key,default in dict(seed=20261219,width=180,n=1600,test=4096,grid=241,steps=300,gap=12,alpha=.55,omega=np.pi*.5,rate=1.7,r=1.0,ridge=1e-20,tau=1e-10,sigma=.65,kappa=100.).items():
        ap.add_argument('--'+key,type=type(default),default=default)
    ap.add_argument('--map',choices=['physical','disk'],default='physical')
    ap.add_argument('--tuned-r',type=float,default=None,help='Additional Fixed scale, default tanh 3 or Gaussian 4; 0 disables it')
    ap.add_argument('--net',choices=['tanh','gaussian'],default='tanh')
    ap.add_argument('--fixed-only',action='store_true',help='Development sweep of the Fixed scale')
    o=ap.parse_args()
    if o.tuned_r is None:o.tuned_r=3. if o.net=='tanh' else 4.
    assert o.steps%300==0 and o.steps>=300 and 0<=o.alpha<1 and o.width<o.n and o.ridge>0 and o.kappa>1
    o.out.mkdir(parents=True,exist_ok=False)
    meta={'args':{k:v for k,v in vars(o).items() if k!='out'},'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'status':'running'}
    meta['environment']=dict(numpy=np.__version__,scipy=scipy.__version__,python=sys.version,platform=platform.platform(),blas_threads=1)
    save_json(o.out/'summary.json',meta)
    try:
        meta['checks']=validate(o)
        z=points(o.n,80957,o)
        test=points(o.test,4514,o)
        assert not np.intersect1d(z,test).size
        result={}
        raw=dict(train=z,test=test,t=np.arange(101)/100)
        methods=['fixed'] if o.fixed_only else ['fixed','sfr']+(['tuned'] if o.tuned_r>0 else [])
        for method in methods:
            meta['current']=method
            if method!='sfr':
                begin=time.perf_counter()
                base=Basis(z,test,draw(o,o.tuned_r if method=='tuned' else o.r),o)
                first=base.fit(initial(z,o))
                setup_time=time.perf_counter()-begin
            r=solve(method,z,test,o,base,first,setup_time)
            result[method]=r
            for key in ['pred','loss','norms']:raw[method+'_'+key]=r[key]
            for j,(par,c) in enumerate(r['saved']):
                raw[f'{method}_p{j}']=par
                raw[f'{method}_c{j}']=c
            np.savez(o.out/'raw.npz',**raw)
        raw['reference']=exact(test[None,:],raw['t'][:,None],o)
        np.savez(o.out/'raw.npz',**raw)
        if not o.fixed_only:assert np.array_equal(result['fixed']['pred'][0],result['sfr']['pred'][0])
        fields=renderdata(result,o)
        np.savez_compressed(o.out/'fields.npz',**fields)
        for method,r in result.items():
            m=metrics(r['pred'],raw['reference'])
            m.update(updates=len(r['events']),events=r['events'],seconds=r['seconds'],boundary_max=r['boundary_max'],snapshot_errors=r['snapshot_errors'],coefficient_norm_max=float(max(r['norms'])))
            meta[method]=m
            print(method,{k:v for k,v in m.items() if k!='events'},flush=True)
        assert max(meta[k]['boundary_max'] for k in methods)<1e-9
        if not o.fixed_only:assert np.allclose(fields['fixed'][0],fields['sfr'][0],atol=2e-8,rtol=0,equal_nan=True)
        del meta['current']
        meta['status']='ok'
        save_json(o.out/'summary.json',meta)
    except Exception as e:
        meta.update(status='failed',message=repr(e))
        save_json(o.out/'summary.json',meta)
        raise

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
