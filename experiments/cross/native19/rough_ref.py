"""Independent spectral reference to Allen-Cahn with x^2 cos(pi*x) initial data.
Start from analytic Fourier coefficients. Discard modes only after heat decay.
Compare space and time independently. Independently split reaction and heat.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import time,math,sys,argparse,hashlib,json
import numpy as np
from scipy.fft import rfft,irfft,rfftfreq
from scipy.special import roots_legendre
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def initial(k):
    # integral over [-1,1] of x^2 cos(m*pi*x)
    def I(m):
        return np.where(m==0,2/3,4*(-1.)**m/(np.pi*np.maximum(1,np.abs(m)))**2)
    return ((I(k-1)+I(k+1))*.25)*(-1.)**k
def solve(N,refine=1,split=False):
    period=np.pi
    nout=4096
    x=(np.arange(nout)+.5)*2/nout-1.
    out=[x*x*np.cos(np.pi*x)]
    saved_t=[0.]
    def reaction(u,h):
        return u/np.sqrt(u*u+(1.-u*u)*math.exp(-10*h))
    # resolution changes at t=.001 and t=.01. Grids are nested and include
    # the 4096 midpoints exactly. The smallest grid has 8192 points.
    spec=None
    loss=0.
    for n,ns,nsteps,first in [(N,50*refine,10,0.),(N//4,5*refine,90,.001),(8192,100*refine,99,.01)]:
        dt=(.0001 if first<.01 else .01)/ns
        assert n%8192==0
        k=np.arange(n//2+1)
        lam=(-1e-4*np.pi**2)*k*k
        assert abs(dt*lam[-1])<2.65
        if spec is None:co=initial(k)
        else:
            loss=max(loss,float(np.linalg.norm(spec[n//2:])))
            co=spec[:n//2+1].copy()
        co[-1]=0.
        v=irfft(n*co,n=n)
        heat=np.exp(lam*dt)
        def F(v):
            return irfft(lam*rfft(v),n=n)+5*v*(1-v*v)
        for step in range(1,nsteps+1):
            for _ in range(ns):
                if split:
                    # Even initial data on [-1,1], heat and reaction both preserve parity.
                    # Remove only odd roundoff modes from the splitting cross-check.
                    v=reaction(irfft(heat*rfft(reaction(v,dt*.5)).real,n=n),dt*.5)
                else:
                    a=F(v);b=F(v+.5*dt*a);c=F(v+.5*dt*b);d=F(v+dt*c)
                    v=v+(dt/6)*(a+2*b+2*c+d)
            t=first+step*dt*ns
            if (first==0 and step in (1,2,3,10)) or (first==.001 and step==90) or first==.01:
                out.append(v[n//8192::n//4096].copy());saved_t.append(t)
        spec=rfft(v)/n
    arr=np.stack(out)
    assert np.allclose(saved_t,[0,.0001,.0002,.0003,.001]+list(np.arange(1,101)/100),rtol=0,atol=3e-15)
    print("ranges", N,refine,split,arr.shape,abs(arr).max(),np.max(abs(arr-arr[:,::-1])),flush=True)
    assert arr.shape==(105,nout) and abs(arr).max()<1.000000001 and np.max(abs(arr-arr[:,::-1]))<5e-12
    return x,np.array(saved_t),arr,loss
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True)
    k=np.arange(41)
    xq,w=roots_legendre(250)
    quad=(.5*w*xq*xq*np.cos(np.pi*xq))@np.cos(np.pi*(1+xq[:,None])*k)
    err=float(np.max(abs(initial(k)-quad)))
    assert err<1e-13
    results={};discard={};cost={}
    for name,n,r,split in [('rk_space',32768,1,False),('rk_time',65536,1,False),('rk',65536,2,False),('split',65536,1,True),('split_fine',65536,2,True)]:
        tic=time.time()
        x,t,v,d=solve(n,r,split)
        cost[name]=time.time()-tic
        results[name]=v;discard[name]=d
        print(name,round(cost[name],3),d,flush=True)
    results['richardson']=(4*results['split_fine']-results['split'])/3
    q=results['rk']
    diffs={}
    for key,A,B in [('space',results['rk_space'],results['rk_time']),('time',results['rk_time'],q),
                   ('split',results['split'],q),('split_fine',results['split_fine'],q),('extrapolated_split',results['richardson'],q)]:
        e=abs(A-B)
        diffs[key]=dict(maximum=float(e.max()),early=float(e[1:4].max()),final=float(e[-1].max()))
    np.savez_compressed(a.out/'reference.npz',x=x,t=t,truth=q)
    out=dict(diffs=diffs,initial=err,truncation_norm=discard,seconds=cost,sha=sha(__file__),data=sha(a.out/'reference.npz'))
    (a.out/'checks.json').write_text(json.dumps(out,indent=1))
    print(diffs,flush=True)
    assert max(diffs[k]['maximum'] for k in ['space','time','extrapolated_split'])<1e-9
if __name__=='__main__':main()
