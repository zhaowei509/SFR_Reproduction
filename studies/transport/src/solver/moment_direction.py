"""Common-parent study. Existing OMP, residual, sample streams and trajectory integrator are reused."""
from pathlib import Path
from types import SimpleNamespace as NS
import math,numpy as np
import tangent_rules as T
import scale_rules as W
def step(P,c,ids,step,o,sensitivity):
    assert o.parent=='coeff' and o.dilate==0
    if o.moment=='native':
        return T.original(P,c,ids,step,o,sensitivity)
    if not o.tilt:
        return W.kernel(P,c,ids,step,NS(seed=o.seed,sigma=o.sigma,normalize=True,scale_rule='rms'))
    K=P[ids];n=len(P)-len(K);h=P.shape[1]
    prob=abs(c[ids]);p=prob/prob.sum() if prob.sum()>0 else None
    D=T.scales(P,K)
    s=np.sqrt(np.average(K*K,axis=0,weights=p))
    s=np.where(s==0,D,s)
    G=sensitivity*(s/D)[None,:]
    norm=np.linalg.norm(G,axis=1,keepdims=True)
    g=np.random.default_rng([o.seed,1,step])
    i=g.choice(len(K),size=n,p=p)
    xi=g.normal(size=(n,h))
    v=G[i]/np.maximum(norm[i],1.e-250)
    z=np.random.default_rng([o.seed,391,step]).normal(size=(n,1))
    a=math.sqrt(h)*v
    if o.moment=='diag':perturb=(xi+a*z)/np.sqrt(1+a*a)
    elif o.moment=='trace':perturb=(xi+a*z)/math.sqrt(2.)
    else:raise ValueError(o.moment)
    e=np.where(norm[i]>1.e-250,perturb,xi)
    out=np.vstack((K,(K[i]+o.sigma*s*e)/math.sqrt(1+o.sigma**2)))
    assert out.shape==P.shape and np.isfinite(out).all() and np.array_equal(out[:len(ids)],K)
    return out

def test():
    rng=np.random.default_rng(11001)
    for h in [4,5,7]:
        P=rng.normal(size=(73,h));ids=list(range(14));K=P[ids]
        c=rng.normal(size=(74,));p=abs(c[ids]);p/=p.sum()
        D=T.scales(P,K);G=rng.normal(size=(len(ids),h))
        s=np.sqrt(p@K.__pow__(2));y=s*G
        v=y/np.linalg.norm(y,axis=1)[:,None]
        for mode in ['diag','trace']:
            raw=np.eye(h)+h*(v[:,:,None]*v[:,None,:])
            d=np.sqrt(1+h*v**2) if mode=='diag' else np.full_like(v,np.sqrt(2.))
            C=raw/(d[:,:,None]*d[:,None,:])
            assert np.linalg.eigvalsh(C).min()>0
            np.testing.assert_allclose(np.trace(C,axis1=1,axis2=2),h,rtol=1.e-13)
            if mode=='diag':np.testing.assert_allclose(C.diagonal(axis1=1,axis2=2),1.,rtol=2.e-13)
            o=NS(moment=mode,seed=17432,sigma=.30,dilate=0,parent='coeff',tilt=True)
            trial=step(P,c,ids,12,o,G*D)
            g=np.random.default_rng([o.seed,1,12])
            parent=g.choice(len(K),size=len(P)-len(K),p=p)
            e=g.normal(size=(len(parent),h))
            z=np.random.default_rng([o.seed,391,12]).normal(size=(len(parent),1))
            for l,j in enumerate(parent):
                expected=(K[j]+o.sigma*s*((e[l]+np.sqrt(h)*v[j]*z[l])/d[j]))/np.hypot(1,o.sigma)
                np.testing.assert_allclose(trial[len(K)+l],expected,atol=3.e-14,rtol=2.e-13)
            for j in (1,len(P)):
                step(P,c,list(range(j)),12,o,np.zeros_like(P[:j]))
    return 6

def check(cfg):
    sub=dict(cfg,adapter='tangent_cpu'if cfg['adapter']=='moment_cpu'else 'tangent_rules')
    a,files=T.check(sub)
    assert all(q['moment']in ('native','diag','trace')and q['parent']=='coeff' for q in cfg['tasks'])
    a['coordinate_and_total_variance']=test()
    return a,[Path(__file__),W.__file__,T.__file__]+files
def solve(t,raw):
    T.original=T.sample;T.sample=step
    try:return T.solve(t,raw)
    finally:T.sample=T.original
