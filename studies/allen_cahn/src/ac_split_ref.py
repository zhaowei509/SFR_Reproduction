"""Independent reference for the published AC problems.
Even continuation and a tensor cosine spectral heat solve, with symmetric reaction splitting.
Only command-line cases explicitly listed are run; existing results are checked, never replaced.
"""
from pathlib import Path
from threadpoolctl import threadpool_limits
import sys,math,hashlib,time,json,os
import numpy as np
from scipy.fft import dctn,idctn
H=Path(__file__).resolve().parent
F=H/'reference_split'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
def put(path,obj):
    if path.exists():assert read(path)==obj
    else:
        with path.open('x')as f:json.dump(obj,f,indent=1,allow_nan=False)
def axis(n,d):
    x=np.arange(n+1)/n
    return np.ix_(*(x,)*d)
def initial(n,d):
    v=axis(n,d)
    return (1-np.exp(-sum(z**2 for z in v)))*math.prod(np.cos(np.pi*z)for z in v)
def kernel(n,d,dt):
    k=np.ix_(*(np.arange(n+1,dtype=np.float64),)*d)
    return np.exp(-(np.pi**2*1e-4*dt)*sum(a*a for a in k))
def heat(x,k):
    v=dctn(x,type=1,norm='backward',overwrite_x=True,workers=1)
    v*=k
    return idctn(v,type=1,norm='backward',overwrite_x=True,workers=1)
def reaction(u,h):
    w=u*u;w*=-math.expm1(-10*h);w+=math.exp(-10*h)
    np.sqrt(w,out=w);u/=w
    return u
def test(d):
    n=12;dt=1/100
    X=axis(n,d)
    y=math.prod(np.cos(np.pi*(i+1)*z)for i,z in enumerate(X))
    val=heat(y.copy(),kernel(n,d,dt))
    truth=y*math.exp(-dt*1e-4*math.pi**2*sum((i+1)**2 for i in range(d)))
    np.testing.assert_allclose(val,truth,rtol=2e-13,atol=1e-14)
    u=initial(n,d)
    a=np.arange(2*n);p=np.minimum(a,2*n-a)
    full=u[np.ix_(*(p,)*d)]
    k=np.ix_(*(np.fft.fftfreq(2*n,d=.5/n),)*d)
    q=np.fft.ifftn(np.fft.fftn(full)*np.exp(-1e-4*np.pi**2*dt*sum(v*v for v in k))).real
    v=heat(u.copy(),kernel(n,d,dt))
    np.testing.assert_allclose(q[(slice(0,n+1),)*d],v,rtol=0,atol=2e-14)
    c=np.linspace(-1,1,73);v=c.copy()
    for i in range(100):reaction(v,.01)
    np.testing.assert_allclose(v,c*np.exp(5)/np.sqrt(1+c*c*np.expm1(10.)),rtol=1e-13,atol=2e-15)
    return float(np.max(abs(val-truth)))
def calc(d,n,steps):
    outputs=100 if d==2 else 50
    assert n%64==0 and d in (2,3)and steps%outputs==0 and steps>0
    key='s%d_%d_%d'%(d,n,steps)
    f=F/(key+'.npz');meta=F/(key+'.json')
    if meta.exists():
        v=read(meta)
        assert sha(Path(__file__))==v['code'] and sha(f)==v['field']
        print(key,'verified',flush=True);return
    assert not f.exists()
    start=time.perf_counter();err=test(d);h=1./steps
    u=initial(n,d);k=kernel(n,d,h)
    g=read(H/f'grid{d}.json')
    assert sha(H/f'grid{d}.npz')==g['grid']
    with np.load(H/f'grid{d}.npz',allow_pickle=False)as a:pts=a['pts']
    j=np.rint(pts*n).astype(int);ix=tuple(j.T)
    assert np.array_equal(n*pts,j)
    np.testing.assert_allclose(u[ix],(1.-np.exp(-np.sum(pts*pts,axis=1)))*np.cos(np.pi*pts).prod(axis=1),rtol=0,atol=2e-15)
    out=[u[ix].copy()];asym=0.
    reaction(u,h/2)
    for i in range(1,steps+1):
        if any(x.exists()for x in [F/'STOP',H/'STOP']):raise InterruptedError()
        u=heat(u,k)
        if i%(steps//outputs)==0:
            # Store the symmetric split endpoint, but keep the unrounded full heat output
            # for the full reaction flow that connects successive heat solves.
            x=reaction(u[ix].copy(),h*.5)
            assert np.isfinite(x).all() and max(abs(x))<1.02
            for jj in (j[:,::-1],np.roll(j,1,axis=1)):
                asym=max(asym,np.max(abs(x-reaction(u[tuple(jj.T)],h*.5))))
            out.append(x)
        if i<steps:reaction(u,h)
        if i%(steps//5)==0:print(key,i,'/',steps,round(time.perf_counter()-start,2),flush=True)
    assert len(out)==outputs+1 and asym<2e-10
    with f.open('xb')as q:np.savez(q,U=np.stack(out),pts=pts)
    put(meta,dict(key=key,dim=d,N=steps,half_intervals=n,code=sha(Path(__file__)),field=sha(f),grid=g['grid'],
        seconds=time.perf_counter()-start,mode_error=err,symmetry=float(asym)))
    print(key,'ok',round(time.perf_counter()-start,3),flush=True)
def main():
    F.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        if sys.argv[1:] == ['test']:
            print(test(2),test(3));return
        import msvcrt
        with (F/'calculate.lck').open('a+b')as f:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            for a in sys.argv[1:]:
                d,n,steps=map(int,a.split('_'))
                calc(d,n,steps)
if __name__=='__main__':main()
