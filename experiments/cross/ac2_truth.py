"""Fourier-Galerkin reference for SDTM example (4.7). No dependency on the solver.
After symmetry reduction retain the positive odd sine modes in each coordinate.
"""
from pathlib import Path
import os,json,sys,hashlib,time,math
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
from functools import lru_cache
import numpy as np
base=Path(__file__).resolve().parent
def mat(x,q):return np.sin(np.pi*x[:,None]*np.arange(1,2*q,2))
def evaluate(C,n=128):
    x=-1+(np.arange(n)+.5)*2/n
    V=mat(x,C.shape[-1])
    return V@C@V.T

def solve(q=24,steps=4000,tmax=10.,scheme='rk4'):
    dt=tmax/steps
    assert steps%100==0
    modes=np.arange(1,2*q,2)
    # 4q midpoints on (0,1), reduced to 2q by reflection at 1/2.
    # The largest frequency after multiplying the cubic by a test function
    # is 4(2q-1), strictly below the first alias 8q.
    A=mat((np.arange(2*q)+.5)/(4*q),q)
    B=A.T/q
    assert np.max(abs(B@A-np.eye(q)))<1e-13
    D=-.01*np.pi**2*(modes[:,None]**2+modes[None,:]**2)
    C=np.zeros((q,q));C[0,0]=.05
    assert (abs(D).max()-1)*dt<2.75 or scheme=='strang'
    def f(c):
        u=A@c@A.T
        return (D+1)*c-B@(u*u*u)@B.T
    def react(c):
        u=A@c@A.T
        return B@(np.exp(dt/2)*u/np.sqrt(1+np.expm1(dt)*u*u))@B.T
    diff=np.exp(dt*D)
    r=[C.copy()]
    for n in range(1,steps+1):
        if scheme=='rk4':
            a=f(C);b=f(C+dt/2*a);c=f(C+dt/2*b);d=f(C+dt*c)
            C=C+dt/6*(a+2*(b+c)+d)
        elif scheme=='strang':C=react(diff*react(C))
        else:raise ValueError(scheme)
        if n%(steps//100)==0:r.append(C.copy())
    C=np.stack(r)
    assert C.shape==(101,q,q) and np.isfinite(C).all()
    return C
@lru_cache(2)
def truth(n=128):
    path=base/'ac2_modes.npy'
    if not path.exists():path=base.parent/'results'/'sdtm'/'ac2_modes.npy'
    return evaluate(np.load(path,allow_pickle=False),n)

def main():
    begin=time.perf_counter()
    C=solve(32,8000)
    u=evaluate(C)
    x=-1+(np.arange(128)+.5)/64
    init=.05*np.sin(np.pi*x[:,None])*np.sin(np.pi*x[None,:])
    assert np.max(abs(init-u[0]))<1.e-15 and np.max(abs(u))<=1+1e-9
    norm=float(np.linalg.norm(u))
    def cmp(v):
        d=v-u
        return dict(maximum=float(np.abs(d).max()),relative=float(np.linalg.norm(d)/norm))
    time_test=cmp(evaluate(solve(32,16000)))
    space_test=cmp(evaluate(solve(24,8000)))
    coarse=evaluate(solve(32,2000,scheme='strang'))
    fine=evaluate(solve(32,4000,scheme='strang'))
    test=cmp((4*fine-coarse)/3)
    data=dict(reference='Fourier sine Galerkin RK4',modes=63,steps=8000,T=10,eps=.1,n=128,
              space47=space_test,time16000=time_test,strang2000=cmp(coarse),strang4000=cmp(fine),richardson=test,
              peak=float(abs(u).max()),seconds=time.perf_counter()-begin)
    assert max(test['maximum'],space_test['maximum'],time_test['maximum'])<1.e-8,data
    if '--write' in sys.argv:
        dest=base/'ac2_modes.npy'
        with dest.open('xb')as f:np.save(f,C,allow_pickle=False)
        data['sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
        (base/'ac2_modes.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print(json.dumps(data,indent=1))
if __name__=='__main__':main()
