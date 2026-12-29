"""DDAD-DT developer check: second-order start for the same IMEX-BDF2 recurrence.
No t>0 exact values. The first step uses trapezoidal diffusion and explicit
midpoint convection predicted from the prescribed sine and its spatial derivatives.
All subsequent steps, random draws, trigger parameters and timings stay fixed.
"""
import ddad as D
from study import *
import benchmark as study_driver
D.OPTIONS['start']='trapezoidal diffusion and explicit midpoint advection'
unmodified=D.target
def first(u,ux,old,oldx,h):
    if old is not None:return unmodified(u,ux,old,oldx,h)
    # The given Burgers initial data satisfy uxx=-pi^2 u, uxxx=-pi^2 ux.
    uxx=-math.pi**2*u
    uxxx=-math.pi**2*ux
    pred=u+.5*h*(D.nu*uxx-u*ux)
    pred_x=ux+.5*h*(D.nu*uxxx-ux**2-u*uxx)
    return 2.,2*u+h*D.nu*uxx-2*h*pred*pred_x
D.target=first
check_initial=D.check
def checked():
    report=check_initial()
    x=D.uniform(61)
    u=-np.sin(math.pi*x)
    ux=-math.pi*np.cos(math.pi*x)
    uxx=-math.pi**2*u
    # Independent Fourier differentiation of the PDE for the Taylor defect;
    # use periodic nodes here, as the first-step check involves no fit.
    x=np.arange(64)/32.-1
    u=-np.sin(np.pi*x);ux=-np.pi*np.cos(np.pi*x)
    kk=2j*np.pi*np.fft.fftfreq(64,d=1/32.)
    def dx(y,m=1):return np.fft.ifft(kk**m*np.fft.fft(y)).real
    d1=D.nu*dx(u,2)-u*dx(u)
    d2=D.nu*dx(d1,2)-d1*dx(u)-u*dx(d1)
    errs=[]
    for h in (.01,.005,.0025):
        a,v=first(u,ux,None,None,h)
        y=u+h*d1+.5*h*h*d2
        errs.append(np.linalg.norm(a*y-h*D.nu*dx(y,2)-v))
    assert min(np.log2(np.array(errs[:-1])/errs[1:]))>2.99
    report['first']=errs
    return report
D.check=checked
original=study_driver.campaign
def recorded(key,sources,*args):return original(key,sources+[__file__],*args)
study_driver.campaign=recorded
if __name__=='__main__':
    assert sys.argv[1] in ['devad2','compare2']
    with threadpool_limits(limits=1):study_driver.main(sys.argv[1])
