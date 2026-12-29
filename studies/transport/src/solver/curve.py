"""Example 9, unchanged CPU code. Independent spatial derivative and test-grid diagnostics."""
import sys,time
from types import SimpleNamespace as NS
import numpy as np
import study as st
sys.path.insert(0,str(st.CROSS/'geometry19'))
import compression as comp
F=comp.f
def xy(z):return np.stack((z.real,z.imag),axis=1)
def d(X,o):
    x,y=X.T
    return 1-(x*x+y*y)*(1+o.alpha*(x**5-10*x**3*y**2+5*x*y**4))**(-.4)
def diff(fun,X):
    h=1.5e-5
    return np.stack([(8*(fun(X+h*v)-fun(X-h*v))-(fun(X+2*h*v)-fun(X-2*h*v)))/(12*h)
                     for v in np.eye(2)],axis=1)
def predict_grad(P,c,X,o):
    b=np.tanh(X@P[:,:2].T+P[:,2])
    grad_d=np.column_stack([d(X+1e-20j*e,o).imag/1e-20 for e in np.eye(2)])
    return d(X,o)[:,None]*(((1-b*b)*c[:-1])@P[:,:2])+(b@c[:-1]+c[-1])[:,None]*grad_d

def check(cfg):
    global R,G
    comp.bind()
    o=NS(**cfg['tasks'][0])
    assert all(t['case']==o.case and t['alpha']==o.alpha and t['omega']==o.omega==3 and t['rate']==0
               and t['net']=='tanh' and t['steps']==t['N'] and t['N']%300==0 and t['test']==o.test and t['eval_seed']==o.eval_seed
               and t['width']<t['n'] and t['map']=='physical' for t in cfg['tasks'])
    z=F.points(o.test,o.eval_seed,o); X=xy(z)
    R=F.exact(z[None,:],np.arange(101)[:,None]/100.,o)
    G=diff(lambda Y:F.exact(Y[:,0]+1j*Y[:,1],1.,o),X)
    r=comp.validate(o); r['omp']=st.precheck(F.prefix)
    P=F.draw(o)[:23];c=np.random.default_rng(981).normal(size=len(P)+1)
    v=predict_grad(P,c,X[:80],o)
    g=diff(lambda Y:F.basis(Y[:,0]+1j*Y[:,1],P,o)[0]@c,X[:80])
    assert np.max(abs(v-g))<1e-7
    r['grad_gap']=np.max(abs(v-g))
    print('validation',r)
    return r,[comp.__file__,F.__file__]

def solve(t,raw):
    o=NS(**t)
    z=F.points(o.n,o.point_seed,o); test=F.points(o.test,o.eval_seed,o)
    assert not np.intersect1d(z,test).size
    X=xy(z);Z=xy(test)
    start=time.perf_counter()
    base=F.Basis(z,test,F.draw(o),o)
    first=base.fit(F.initial(z,o))
    setup=time.perf_counter()-start
    try:a=F.solve(o.method,z,test,o,base,first,setup)
    except FloatingPointError as exc:
        return dict(status='failed',seconds=time.perf_counter()-start,message=str(exc)),None
    P,c=map(np.stack,zip(*a['saved']))
    U=a['pred']; grad=predict_grad(P[-1],c[-1],Z,o)
    e=F.metrics(U,R)
    q=dict(**e,status='completed',gradient=np.linalg.norm(grad-G)/np.linalg.norm(G),updates=len(a['events']),events=a['events'],
           seconds=a['seconds'],initial_par=st.stamp(P[0]),initial_c=st.stamp(c[0]),initial_u=st.stamp(U[0]),
           train_sha=st.stamp(X),test_sha=st.stamp(Z),err2=np.sum((U-R)**2,axis=1),den2=np.sum(R**2,axis=1))
    return q,dict(X=X,Z=Z,par=P,c=c,U=U,loss=a['loss'],grad=grad,cnorm=a['norms'])
