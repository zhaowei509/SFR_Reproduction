"""Evaluation data. Only the driver imports this file, never the integrator."""
import math,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
import h5py

known={'burgers':('reference.h5','324cb4eac6019501536a47b69a9ca544e5636c051ed63d4bae9465479b95ff0b'),
       'ac':('ac_reference.h5','8c3cdc73e0c62f82179992a14da99701a6f53fb4965428cfc8a6df05bd4200d5')}

def ref_file(eq):
    up=Path(__file__).resolve().parent.parent
    name,dig=known[eq]
    for f in [up/name,up/'solver'/name,up/'references'/name,up/'data'/name]:
        if f.is_file():
            assert hashlib.sha256(f.read_bytes()).hexdigest()==dig,('reference hash mismatch',name)
            return f
    raise FileNotFoundError(name)

@lru_cache(8)
def truth(eq,n):
    t=np.arange(101,dtype=np.float64)[:,None]/100
    x=-1+(np.arange(n)+.5)*(2/n)
    if eq in known:
        with h5py.File(ref_file(eq)) as f:
            assert np.allclose(f['x'][:],x,atol=1.e-15,rtol=0)
            assert np.allclose(f['t'][:],t[:,0],atol=1.e-15,rtol=0)
            u=f['truth'][:].T.copy()
        s=np.sin(np.pi*x)
        init=-s if eq=='burgers' else .5*s+.15*np.sin(2*np.pi*x)
    elif eq=='shear':
        X,Y=np.meshgrid(x,x,indexing='ij')
        X,Y=X.ravel(),Y.ravel()
        u=np.sin(np.pi*(X-2*np.sin(np.pi*Y)*t))
        init=np.sin(np.pi*X)
    elif eq=='transport':
        y=np.pi*x/2
        h=np.exp(-1.5*np.pi*t)
        u=2*h*np.sin(y)*np.cos(y)/(np.cos(y)**2+(h*np.sin(y))**2)
        init=np.sin(np.pi*x)
    else:raise ValueError(eq)
    assert np.isfinite(u).all() and np.max(np.abs(init-u[0]))<2.e-14
    u.flags.writeable=False
    return u

def score(p,raw):
    z=raw['u'];t=raw['states'][:,0]
    ref=truth(p['problem'],p['eval_n'])
    assert z.shape==ref.shape and np.isfinite(z).all() and np.allclose(t,np.arange(101)/100,atol=3.e-15,rtol=0)
    a=np.square(z-ref).sum(1);b=np.square(ref).sum(1)
    h=np.ones(len(a));h[[0,-1]]=.5
    E=np.sqrt(a/b)
    return dict(est=float(np.sqrt(h@a/(h@b))),final=float(E[-1]),peak=float(max(E)),
                maxabs=float(np.max(np.abs(z-ref))),at_peak=int(np.argmax(E)),errors=E.tolist())

def audit_truth():
    from scipy.special import roots_legendre
    report={}
    # A different quadrature on four complete spatial slices.
    x=-1+2*(np.arange(4096)+.5)/4096
    ref=truth('burgers',4096)
    z,w=roots_legendre(640);z*=13.
    worst=0.
    for j in (3,32,53,100):
        y=np.pi*(x[:,None]+np.sqrt(4*(.01/np.pi)*j/100)*z)
        f=w*np.exp(-z*z-50*np.cos(y))
        v=-(np.sin(y)*f).sum(1)/f.sum(1)
        worst=max(worst,float(abs(v-ref[j]).max()))
    assert worst<1.e-13,worst
    report['cole_hopf_max']=worst
    # The reference generator and its two refinements were checked separately.
    v=truth('ac',4096)
    report['ac_odd_max']=float(abs(v+v[:,::-1]).max())
    assert report['ac_odd_max']<2.e-12 and np.max(abs(v))<1.00001
    # Backward characteristics and complex-step PDE residual for variable speed.
    u=truth('transport',4096)
    xi=np.pi*x/2
    t=np.arange(101)[:,None]/100
    alt=np.sin(2*np.arctan2(np.exp(-1.5*np.pi*t)*np.sin(xi),np.cos(xi)))
    report['transport_alt']=float(np.abs(u-alt).max())
    def G(x,t):
        a=np.pi*x/2;h=np.exp(-1.5*np.pi*t)
        return h*np.sin(np.pi*x)/(np.cos(a)**2+(h*np.sin(a))**2)
    d=1.e-22
    res=(G(x,t+1j*d).imag+1.5*np.sin(np.pi*x)*G(x+1j*d,t).imag)/d
    report['transport_pde']=float(np.abs(res).max())
    assert report['transport_alt']<2.e-15 and report['transport_pde']<1.e-11,report
    v=truth('shear',64)
    report['shear_invariant']=float(abs(np.mean(v*v,axis=1)-.5).max())
    assert report['shear_invariant']<1.e-14
    for eq in ('ac','burgers','transport','shear'):
        n=64 if eq=='shear' else 4096
        ref=truth(eq,n)
        data=dict(u=ref*1.25,states=t)
        s=score(dict(problem=eq,eval_n=n),data)
        assert max(abs(s[k]-.25)for k in ('est','final','peak'))<2.e-14
    return report
if __name__=='__main__':
    import json
    print(json.dumps(audit_truth()))
