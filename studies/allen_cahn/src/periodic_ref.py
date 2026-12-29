"""Checks for the periodic box. Characteristic solution never called in integrate()."""
import numpy as np
from math import pi
from types import SimpleNamespace as NS

def shift(X,t,o):
    # Integral of the x speed (or compression coefficient) along the transverse path ending at X.
    def integral(p,c):return t*np.sinc(t*c/2)*np.sin(pi*(p-c*t/2))
    y=X[:,1]
    if o.dim==2:term=integral(y,o.cy)
    else:
        z=X[:,2]
        term=.5*(integral(y+z,o.cy+o.cz)+integral(y-z,o.cy-o.cz))
    return o.adv*t+o.shear*term

def exact(X,t,o):
    a=shift(X,t,o)
    x=X[:,0]
    if o.case=='shear':
        u=np.sin(pi*(x-a))
        return u/np.sqrt(u*u+(1-u*u)*np.exp(-2*o.rate*t))
    return np.sin(pi*x)/(np.cosh(pi*a)+np.cos(pi*x)*np.sinh(pi*a))

def gradient(X,t,o):
    return np.column_stack([exact(X+1.e-20j*e,t,o).imag/1.e-20 for e in np.eye(o.dim)])

def velocity(X,o):
    v=o.adv+o.shear*np.sin(pi*X[:,1])*(np.cos(pi*X[:,2]) if o.dim==3 else 1.)
    if o.case=='compress':v*=np.sin(pi*X[:,0])
    return np.column_stack((v,*[np.full_like(v,c) for c in [o.cy,o.cz][:o.dim-1]]))

def orbit(X,t,o):
    """Evaluate the forward position by Gauss--Legendre quadrature, independent of shift()."""
    nodes,weights=np.polynomial.legendre.leggauss(16)
    times=t*(nodes+1)*.5
    Y=X[:,1,None]+o.cy*times
    v=o.adv+o.shear*np.sin(pi*Y)*(np.cos(pi*(X[:,2,None]+o.cz*times)) if o.dim==3 else 1.)
    integral=.5*t*(v@weights)
    x=X[:,0]
    if o.case=='shear':p=x+integral
    else:
        # For the contour test use the branch near x, with real x in (-1,1).
        p=(2/pi)*np.arctan(np.tan(pi*x/2)*np.exp(pi*integral))
    return np.column_stack((p,Y[:,0]*0.+X[:,1]+o.cy*t,*([X[:,2]+o.cz*t] if o.dim==3 else [])))

def network(X,p,c):
    z=pi*X
    emb=np.stack((np.sin(z),np.cos(z)),2).reshape(len(X),-1)
    return np.tanh(emb@p[:,:-1].T+p[:,-1])@c[:-1]+c[-1]

def series(X,o,fun):
    n=40;r=.023
    vals=np.stack([fun(orbit(X,r*np.exp(2j*pi*j/n),o)) for j in range(n)])
    return np.fft.fft(vals,axis=0).real[:5]/n/r**np.arange(5)[:,None]

def preflight(a,o,train,test):
    rng=np.random.default_rng(712334)
    X=rng.uniform(-.98,.98,(72,o.dim))
    x=a.gpu(X)
    np.testing.assert_allclose(velocity(X,o),a.velocity(x,o).cpu().numpy(),atol=2e-14)
    pde=[];gr=[];char=[];bd=[]
    for t in [0.,.21,.54,1.]:
        u=exact(X,t,o)
        ut=exact(X,t+1e-20j,o).imag/1e-20
        g=gradient(X,t,o)
        pde.append(np.max(abs(ut+(velocity(X,o)*g).sum(1)-o.rate*u*(1-u*u))))
        gr.append(max(np.max(abs((exact(X+1.e-6*e,t,o)-exact(X-1.e-6*e,t,o))/2.e-6-g[:,i])) for i,e in enumerate(np.eye(o.dim))))
        bd.append(max(np.max(abs(exact(X+2*e,t,o)-u)) for e in np.eye(o.dim)))
        f=a.init(X,o)
        v=f*np.exp(o.rate*t)/np.sqrt(1.+f*f*np.expm1(2*o.rate*t))
        char.append(np.max(abs(exact(orbit(X,t,o),t,o)-v)))
    assert max(pde+bd+char)<1e-10 and max(gr)<1e-5,(pde,gr,char,bd)
    np.testing.assert_allclose(exact(X,0.,o),a.init(X,o),atol=2.e-14)
    params=rng.uniform(-.5,.5,(26,2*o.dim+1));coeff=rng.normal(size=27)/8
    p=a.gpu(params);c=a.gpu(coeff)
    J=a.jet(x,p,c,o);Q=series(X,o,lambda X:network(X,params,coeff))
    e=np.linalg.norm(J.cpu().numpy()-Q,axis=1)/np.maximum(1,np.linalg.norm(Q,axis=1))
    assert max(e)<1.e-7,e
    A=a.cols(x,p,o)
    np.testing.assert_allclose((A@c).cpu().numpy(),Q[:2],atol=2.e-12)
    G=a.derivatives(x,p,c,o).cpu().numpy()
    G2=np.column_stack([network(X+1.e-20j*d,params,coeff).imag/1.e-20 for d in np.eye(o.dim)])
    np.testing.assert_allclose(G,G2,atol=1.e-12)
    np.testing.assert_allclose((A@c).cpu().numpy(),(a.cols(a.gpu(X+2),p,o)@c).cpu().numpy(),atol=1e-12)
    np.testing.assert_allclose(a.rk4(J,.001,o).cpu().numpy(),a.F.rk4(Q,.001,o),atol=5.e-13)
    H=rng.normal(size=(4,2,72))
    np.testing.assert_allclose(a.bdf(a.gpu(H),1/o.N,o).cpu().numpy(),a.F.bdf(H,1/o.N,o),atol=5.e-13)
    # Independent full least-squares solve vs reduced GPU projection on the original sampled columns.
    opts=NS(**dict(vars(o),width=len(params)))
    B=a.Basis(a.gpu(train[:256]),a.gpu(test[:80]),params,opts)
    tgt=a.init(train[:256],o)
    coeffs,st,loss,y=B.fit(a.gpu(tgt))
    full=np.vstack([B.A.cpu().numpy(),np.eye(len(params)+1)*o.ridge**.5])
    cc=np.linalg.lstsq(full,np.r_[tgt,np.zeros(len(params)+1)],rcond=0.)[0]
    np.testing.assert_allclose(st[0].cpu().numpy(),full[:256]@cc,atol=1.e-11)
    local=[]
    for t in [.31,.64,1.]:
        target=exact(X,t,o); errors=[]
        for N in [100,200,400,800,1600,3200]:
            dt=1./N
            jet=series(X,o,lambda P:exact(P,t-dt,o))
            r=a.rk4(a.gpu(jet),dt,o).cpu().numpy()
            H=[]
            for m in [4,3,2,1]:
                tt=t-dt*m
                H.append(np.stack([exact(X,tt,o),(gradient(X,tt,o)*velocity(X,o)).sum(1)]))
            b=a.bdf(a.gpu(np.stack(H)),dt,o).cpu().numpy()
            errors.append([np.linalg.norm(r-target),np.linalg.norm(b-target)])
        slopes=np.log2(np.array(errors[:-1])/np.array(errors[1:]))
        last=[int(np.flatnonzero(np.array(errors)[1:,j]>2e-13)[-1]) for j in range(2)]
        observed=np.array([slopes[i,j] for j,i in enumerate(last)])
        assert max(abs(observed-5))<.2,(t,errors,slopes,observed)
        local.append(dict(t=t,errors=errors,observed=observed,interval=last,slopes=slopes))
    print(o.case,o.dim,'pde',max(pde),'periodic',max(bd),'characteristics',max(char),'jet',max(e),'orders',[q['observed'] for q in local])
    return dict(pde=pde,gradient=gr,characteristics=char,periodic=bd,jet=e,local=local,omp=a.st.precheck(a.F.prefix))
