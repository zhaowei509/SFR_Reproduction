"""Tangential compressive transport in the disk and a five-lobed domain.
No sources, exact solutions or derivatives at positive times enter the integrator.
Import flower.py from this folder on the workstation, or adjacent flower/ locally.
"""
from pathlib import Path
import sys, copy, math
folder=Path(__file__).resolve().parent
sys.path[:0]=[str(folder),str(folder.parent/'flower')]
import flower as f
from flower import np
angular_orbit=f.orbit

def initial(z,o):
    Z=f.disk(z,o)
    return 2*(1-abs(Z)**2)*Z.imag

def velocity(z,o):
    return o.omega*f.disk(z,o).imag*z*(1j-o.alpha*(z**5).imag)

def exact(z,t,o):
    Z=f.disk(z,o)
    r=abs(Z)
    a=o.omega*t*r
    return initial(z,o)/(np.cosh(a)+Z.real/np.where(r>0,r,1)*np.sinh(a))

def orbit(z,o,k):
    """Compose the unit-speed rotation jet z(theta) with theta' = gamma Im(Z exp(i theta))."""
    if k==0:
        return [f.disk(z,o) if o.map=='disk' else z]
    base=copy.copy(o);base.omega=1.
    u=angular_orbit(z,base,k)
    Z=f.disk(z,o)
    phase=[np.zeros_like(z.real)]
    e=[np.ones_like(z)]
    for n in range(1,k+1):
        phase.append(o.omega*(Z*e[-1]).imag/n)
        e.append(sum(1j*j*phase[j]*e[n-j] for j in range(1,n+1))/n)
    # Horner evaluation on truncated jets
    out=[u[k]]
    for n in range(k-1,-1,-1):
        out=[u[n]]+[sum(phase[i]*out[j-i] for i in range(1,j+1)) for j in range(1,k-n+1)]
    return out

def validate(o):
    assert o.rate==0 and 0<o.omega<=6
    z=f.points(73,16219,o)*.95
    Z=f.disk(z,o);v=velocity(z,o)
    h=4.e-6
    t=.53
    residual=(exact(z,t+h,o)-exact(z,t-h,o)+exact(z+h*v,t,o)-exact(z-h*v,t,o))/(2*h)
    th=np.linspace(-np.pi,np.pi,1001)
    bd=f.radius(th,o)*np.exp(1j*th)
    # The characteristic in polar coordinates gives a second form of the analytic solution.
    ang=2*np.arctan2(np.exp(-o.omega*t*abs(Z))*np.sin(np.angle(Z)/2),np.cos(np.angle(Z)/2))
    init=initial(f.star(abs(Z)*np.exp(1j*ang),o),o)
    errors=dict(inverse=float(max(abs(f.star(Z,o)-z))),initial=float(max(abs(initial(z,o)-exact(z,0.,o)))),
                pde=float(max(abs(residual))),edge_exact=float(max(abs(exact(bd,1.,o)))),
                characteristic=float(max(abs(init-exact(z,t,o)))))
    # Test the full RK4 target by independent Fourier differentiation on circular orbits.
    rng=np.random.default_rng(1230)
    par=f.draw(o)[:16]/2
    c=rng.normal(size=len(par)+1)*.1
    jet=np.stack([a@c for a in f.basis(z,par,o,4)])
    fd=(f.basis(z+h*v,par,o)[0]-f.basis(z-h*v,par,o)[0])@c/(2*h)
    errors['directional']=float(max(abs(fd-jet[1])))
    n=512
    arc=Z[:,None]*np.exp(2j*np.pi*np.arange(n)[None,:]/n)
    x=f.star(arc,o)
    w=(f.basis(x.ravel(),par,o)[0]@c).reshape(x.shape)
    ik=1j*np.fft.fftfreq(n,d=1/n);ik[n//2]=0
    def F(v):
        return -o.omega*arc.imag*np.fft.ifft(ik*np.fft.fft(v,axis=1),axis=1).real
    h=1/o.steps
    a=F(w);b=F(w+.5*h*a);d=F(w+.5*h*b);e=F(w+h*d)
    errors['rk4']=float(max(abs(f.rk4(jet,h,o)-(w+h*(a+2*b+2*d+e)/6)[:,0])))
    x=np.arange(-4.,1.)
    deriv=np.linalg.solve(x[None,:]**np.arange(5)[:,None],np.arange(5))
    ext=np.linalg.solve(x[None,:4]**np.arange(4)[:,None],np.ones(4))
    H=rng.normal(size=(4,2,len(z)))
    expected=(-h*(ext@H[:,1])-deriv[:4]@H[:,0])/deriv[4]
    errors['bdf']=float(max(abs(expected-f.bdf(H,h,o))))
    if max(errors.values())>2.e-7:raise ValueError(errors)
    return errors

def bind():
    f.initial=initial;f.velocity=velocity;f.exact=exact;f.orbit=orbit;f.validate=validate

if __name__=='__main__':
    bind()
    if '--rate' not in sys.argv:sys.argv.extend(['--rate','0'])
    if '--omega' not in sys.argv:sys.argv.extend(['--omega','3.0'])
    with f.threadpool_limits(limits=1):f.main()
