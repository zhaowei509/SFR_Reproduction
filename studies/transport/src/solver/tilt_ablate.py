"""Check whether the gains arise from direction information or from noise strength alone."""
import numpy as np
from types import SimpleNamespace as NS
import math
from pathlib import Path
import tangent_rules as T
def sample(P,c,ids,step,o,sensitivity):
    if not o.tilt:return T.original_sample(P,c,ids,step,o,sensitivity)
    assert o.parent=='coeff' and 0.<o.fraction<1.
    k=P[ids];p=np.abs(c[ids])
    g=np.random.default_rng([o.seed,1,step])
    n=len(P)-len(ids);h=P.shape[1]
    i=g.choice(len(ids),size=n,p=p/p.sum() if p.sum()>0 else None)
    noise=g.normal(size=(n,h))
    eta=np.random.default_rng([o.seed,391,step]).normal(size=(n,1))
    u=sensitivity
    if o.direction=='random':
        u=np.random.default_rng([o.seed,714,step]).normal(size=u.shape)
    elif o.direction=='permuted':
        u=np.random.default_rng([o.seed,714,step]).permutation(u,axis=0)
    else:assert o.direction=='true'
    l=np.linalg.norm(u,axis=1)[i,None];direction=u[i]/np.maximum(l,1.e-250)
    if o.fraction==.5:
        # Match original development operation order bit for bit.
        correlated=(noise+math.sqrt(h)*eta*direction)/math.sqrt(2)
    else:
        correlated=math.sqrt(1-o.fraction)*noise+math.sqrt(o.fraction*h)*eta*direction
    shift=T.scales(P,k)*o.sigma*np.where(l>1.e-250,correlated,noise)
    out=np.vstack([k,k[i]+shift])
    assert np.isfinite(out).all()and np.array_equal(k,out[:len(ids)])
    return out
def verify():
    rnd=np.random.default_rng(131)
    for h in [4,5,7]:
        k=rnd.normal(size=(50,h));c=rnd.normal(size=51);ids=list(range(19))
        u=rnd.normal(size=(19,h))
        o=NS(tilt=True,seed=60599,sigma=.3,parent='coeff',direction='true',fraction=.5)
        np.testing.assert_array_equal(sample(k,c,ids,5,o,u),T.sample(k,c,ids,5,o,u))
        for alpha in [.25,.5,.75]:
            v=u[2];d=v/np.linalg.norm(v)
            C=(1-alpha)*np.eye(h)+alpha*h*np.outer(d,d)
            assert math.isclose(np.trace(C),h) and np.linalg.eigvalsh(C).min()>0
            assert math.isclose(v@C@v,(1-alpha+alpha*h)*(v@v))
    return True
def check(cfg):
    c=dict(cfg,adapter='tangent_cpu' if cfg['adapter']=='tilt_cpu'else 'tangent_rules')
    tests,files=T.check(c)
    tests['unchanged_tilt']=verify()
    return tests,[Path(__file__)]+files
def solve(t,raw):
    T.original_sample=T.sample;T.sample=sample
    try:return T.solve(t,raw)
    finally:T.sample=T.original_sample
