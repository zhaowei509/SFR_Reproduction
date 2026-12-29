"""Moving Burgers transition via the Galilean symmetry of the original equation.
The SDTM solver sees U=a+u, and the stored solution is u=U-a.
"""
from pathlib import Path
import sys,os,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from reference import truth
from functools import lru_cache
speeds={'burgers':0.,'move10':.1,'move50':.5,'move100':1.}
@lru_cache(4)
def shifted(problem,n):
    u=truth('burgers',n)
    a=speeds[problem]
    if a==0:return u
    t=np.arange(101)[:,None]/100
    k=np.arange(n//2+1)
    coeff=np.fft.rfft(u,axis=1)
    phase=np.exp(-1j*math.pi*a*t*k)
    return np.fft.irfft(coeff*phase,n=n,axis=1)

def audit():
    from scipy.special import roots_legendre
    n=4096
    xx=-1+(np.arange(n)+.5)*2/n
    w,z=roots_legendre(640)
    nu=.01/math.pi
    check={}
    for problem,a in speeds.items():
        u=shifted(problem,n)
        assert abs(u[0]+np.sin(np.pi*xx)).max()<4e-14
        diff=0.
        for i in (5,32,41,50,68,100):
            y=xx[:,None]-a*i/100+np.sqrt(4*nu*i/100)*w*13
            f=z*np.exp(-169*w*w-50*np.cos(np.pi*y))
            v=-(f*np.sin(np.pi*y)).sum(1)/f.sum(1)
            diff=max(diff,float(np.max(abs(u[i]-v))))
        assert diff<1.e-13,(a,diff)
        check[problem]=diff
    return check

if __name__=='__main__':
    import json
    print(json.dumps(audit()))
