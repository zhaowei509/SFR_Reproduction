"""Analytic references for a periodic Hamilton-Jacobi equation and an advected reaction front."""
from pathlib import Path
import os,sys,math,json
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from functools import lru_cache
import numpy as np
from reference import truth
nu=.01/np.pi
speed={'front':.5,'front10':.1,'front25':.25,'front0':0.}
rate=4.

def hj(x,t,legendre=False):
    """Cole--Hopf quadrature for the potential and the derivative. Input x is flat."""
    if t==0:return np.cos(np.pi*x)/np.pi,-np.sin(np.pi*x)
    if legendre:
        from scipy.special import roots_legendre
        nodes,w=roots_legendre(640)
        nodes*=13.
        weights=w*13*np.exp(-nodes*nodes)/np.sqrt(np.pi)
    else:
        from scipy.special import roots_hermite
        nodes,weights=roots_hermite(256)
        weights/=np.sqrt(np.pi)
    y=np.pi*(x[:,None]+math.sqrt(4*nu*t)*nodes)
    phi=np.exp(-np.cos(y)/(2*np.pi*nu))*weights
    value=phi.sum(1)
    return -2*nu*np.log(value),-(phi*np.sin(y)).sum(1)/value

def flow(x,t,c):
    z=np.pi*(x-c*t)
    s=np.sin(z);a=np.cos(z)
    h=np.exp(-2*rate*t)
    d=s*s+h*a*a
    return s/np.sqrt(d),np.pi*h*a/d**1.5

@lru_cache(5)
def fields(eq,n):
    x=-1+2*(np.arange(n)+.5)/n
    t=np.arange(101)/100
    if eq in speed:
        value,derivative=flow(x[None,:],t[:,None],speed[eq])
    elif eq=='hj':
        value,derivative=np.stack([hj(x,z)for z in t],axis=1)
        if n==4096:
            np.testing.assert_allclose(derivative,truth('burgers',4096),rtol=2.e-13,atol=2.e-14)
    else:raise ValueError(eq)
    for a in (value,derivative):
        assert a.shape==(101,n) and np.all(np.isfinite(a))
        a.flags.writeable=False
    return value,derivative
def ref(eq,n):
    return fields(eq,n)[0]
def verify():
    x=-1+(np.arange(4096)+.5)/2048
    v,d=fields('hj',len(x))
    err=np.zeros(2)
    for i in range(1,101):
        a,b=hj(x,i/100,True)
        err=np.maximum(err,[abs(a-v[i]).max(),abs(b-d[i]).max()])
    assert max(err)<1.e-12
    audit={'potential':float(err[0]),'gradient':float(err[1]),'gradient_table':float(np.max(abs(d-truth('burgers',4096))))}
    for key,c in speed.items():
        u,ux=fields(key,len(x))
        np.testing.assert_allclose(u[0],np.sin(np.pi*x),rtol=0,atol=1e-14)
        t=np.arange(101)[:,None]/100
        s=np.sin(np.pi*(x[None,:]-c*t))
        a=np.cos(np.pi*(x[None,:]-c*t))
        h=np.exp(-2*rate*t)
        ut=-np.pi*c*a/np.sqrt(h+(1-h)*s*s)+s*(rate*h*a*a+(1-h)*s*np.pi*c*a)/(h+(1-h)*s*s)**1.5
        loss=float(abs(ut+c*ux-rate*u*(1-u*u)).max())
        assert loss<1.e-11
        audit[key]=loss
    return audit
if __name__=='__main__':print(json.dumps(verify(),indent=1))
