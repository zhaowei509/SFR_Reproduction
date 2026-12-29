"""Reference for 2D alternating shears with molecular diffusion.
Galerkin evolution of complex Fourier coefficients with zero extension,
independent of the random feature approximation. Arrays have order y,x.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import argparse,math,hashlib,json,time
from pathlib import Path
import numpy as np
import scipy.fft as fft
NU=.003
AMP=1.6
def coef(t):return AMP*.5*(1+np.cos(np.pi*t)),-AMP*.5*(1-np.cos(np.pi*t))
def initial(z):return (-np.sin(np.pi*z.real)+.3*np.cos(np.pi*z.imag))/1.3
def mesh(n,shift=.5):
    x=-1+(np.arange(n)+shift)*2/n
    return (x[None,:]+1j*x[:,None]).ravel()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def modes(K):
    C=np.zeros((2*K+1,2*K+1),complex)
    C[K,K+1]=.5j/1.3;C[K,K-1]=-.5j/1.3
    C[K+1,K]=C[K-1,K]=.15/1.3
    return C
def operator(K):
    k=np.arange(-K,K+1)*np.pi
    d=-NU*(k[None,:]**2+k[:,None]**2)
    def rhs(c,t):
        a,b=coef(t)
        y=d*c
        u=c*(a*.5*k[None,:])
        v=c*(b*.5*k[:,None])
        y[1:]-=u[:-1];y[:-1]+=u[1:]
        y[:,1:]-=v[:,:-1];y[:,:-1]+=v[:,1:]
        return y
    return rhs,d
def synth(c,n,shift=.5):
    K=c.shape[0]//2
    m=max(1,math.ceil((2*K+1)/n))
    q=np.arange(-K,K+1)
    h=np.exp(1j*np.pi*(-1+shift*2/n)*q)
    A=np.zeros((m*n,m*n),complex)
    A[np.ix_(q,q)]=h[None,:]*h[:,None]*c
    z=fft.ifft2(A,norm='forward')[::m,::m]
    assert abs(z.imag).max()<2e-13
    return z.real.ravel()
def fdcheck(c,t):
    # Verify one arbitrary state against physical products on a padded Fourier grid.
    K=len(c)//2
    n=4*K+8
    x=mesh(n,0.).reshape(n,n)
    v=synth(c,n,0.).reshape(n,n)
    w=fft.fft2(v); k=2j*np.pi*fft.fftfreq(n,2./n)
    a,b=coef(t)
    f=-a*np.sin(np.pi*x.imag)*fft.ifft2(k[None,:]*w).real-b*np.sin(np.pi*x.real)*fft.ifft2(k[:,None]*w).real
    f+=NU*fft.ifft2((k[:,None]**2+k[None,:]**2)*w).real
    m=np.arange(-K,K+1)
    p=fft.fft2(f,norm='forward')[np.ix_(m,m)]*(-1.)**(m[None,:]+m[:,None])
    d=float(abs(p-operator(K)[0](c,t)).max())
    assert d<2.e-12,d
    return d
def solve(K,N,n=64):
    assert N%300==0
    start=time.perf_counter()
    c=modes(K)
    F,d=operator(K)
    h=1/N
    samples=[];maps=[];energy=[];slope=[];tail=0.;worst=0.
    for j in range(N+1):
        t=j*h
        if j in [0,N//3,2*N//3,N]:worst=max(worst,fdcheck(c,t))
        if j%(N//100)==0:
            samples.append(synth(c,n))
            energy.append(float(np.sum(abs(c)**2)))
            slope.append(float(np.sum(-d*abs(c)**2)/NU))
            tail=max(tail,float(max(abs(c[[0,-1]]).max(),abs(c[:,[0,-1]]).max())))
        if j%(N//3)==0:maps.append(synth(c,192))
        if j==N:break
        k1=F(c,t);k2=F(c+.5*h*k1,t+.5*h);k3=F(c+.5*h*k2,t+.5*h);k4=F(c+h*k3,t+h)
        c+=h*(k1+2*k2+2*k3+k4)/6
        if not np.isfinite(c).all() or abs(c[K,K])>1e-13:raise FloatingPointError('unstable reference')
    out=dict(reference=np.stack(samples),snapshots=np.stack(maps),energy=np.array(energy),grad_sq=np.array(slope),
             test=mesh(n),t=np.linspace(0,1,101))
    assert np.max(np.diff(energy))<=1e-12 and abs(samples[0]-initial(mesh(n))).max()<1e-13
    return out,dict(K=K,N=N,seconds=time.perf_counter()-start,tail=tail,grid_check=worst,mean_drift=abs(float(c[K,K].real)))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True)
    rows=[];prev=None
    for k,n in [(36,600),(56,600),(56,1200),(80,1200)]:
        ans,meta=solve(k,n)
        if prev is not None:
            u=ans['reference'];v=prev['reference']
            meta.update(change=float(np.linalg.norm(u-v)/np.linalg.norm(u)),maximum=float(np.max(abs(u-v))))
        rows.append(meta);prev=ans
        print(meta,flush=True)
    file=a.out/'reference.npz'
    np.savez_compressed(file,**ans)
    rec=dict(diagnostics=rows,source=sha(__file__),arrays=sha(file),nu=NU,amplitude=AMP)
    (a.out/'checks.json').write_text(json.dumps(rec,indent=1))
    assert max(r['change'] for r in rows[-2:])<1e-8
if __name__=='__main__':main()
