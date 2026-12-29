"""Check a one-line, sign-invariant, weighted second-moment rule for mutation."""
import numpy as np
from pathlib import Path
from types import SimpleNamespace as NS

def kernel(P,c,ids,step,o,trace=False):
    K=P[ids];count=len(P)-len(ids)
    w=abs(c[ids]);prob=w/w.sum() if w.sum()>0 else None
    rng=np.random.default_rng([o.seed,1,step])
    who=rng.choice(len(K),size=count,p=prob)
    selected=K[who]
    eps=rng.normal(size=selected.shape)
    D=K.std(axis=0);floor=np.maximum(P.std(axis=0),1.e-3)
    D=np.where(D==0,floor,D);D[-1]=max(D[-1],floor[-1])
    if o.scale_rule=='native':S=D
    elif o.scale_rule in ('rms','local'):
        S=np.sqrt(np.average(K*K,axis=0,weights=prob)) if o.scale_rule=='rms'else np.abs(selected)
        S=np.where(S==0,D,S)
    else:raise ValueError(o.scale_rule)
    rows=selected+o.sigma*S*eps
    if o.normalize:rows/=np.sqrt(1+o.sigma**2)
    if trace:return who,eps,S
    children=np.vstack((K,rows))
    assert np.isfinite(children).all()and children.shape==P.shape and np.array_equal(K,children[:len(K)])
    return children

def verify(rules):
    gen=np.random.default_rng(60771)
    for i in range(12):
        P=gen.normal(size=(150,4+i%4));c=gen.normal(size=151)
        if i==1:c*=0
        if i==2:P[:,2]*=0
        take=[1,14,100,150][i%4]
        ids=gen.choice(len(P),size=take,replace=False)
        o=NS(scale_rule='native',normalize=False,sigma=.3,seed=i)
        np.testing.assert_array_equal(kernel(P,c,ids,1,o),rules.parent_draw(P,c,ids,1,o))
        K=P[ids];p=abs(c[ids]);p=p/p.sum()if p.sum()>0 else np.ones(take)/take
        w,x,_=kernel(P,c,ids,1,o,True)
        for o.scale_rule in ['rms','local']:
            o.normalize=True
            sel,z,S=kernel(P,c,ids,1,o,True)
            assert np.array_equal(sel,w)and np.array_equal(z,x)and np.all(S>0)
            if o.scale_rule=='rms' and i!=2:
                m=p@(K**2)
                np.testing.assert_allclose(S**2,m,rtol=1.e-12,atol=0)
                np.testing.assert_allclose((m+o.sigma**2*S**2)/(1+o.sigma**2),m,rtol=1.e-12,atol=0)
            if o.scale_rule=='local'and i!=2:
                np.testing.assert_array_equal(S,abs(K[w]))
            out=kernel(P,c,ids,1,o);assert np.array_equal(out[:len(ids)],K)
    return 12
def check(cfg):
    global rr
    if cfg['adapter']=='scale_cpu':import renewal_cpu as rr
    else:import renewal_rules as rr
    assert all(t['dilate']==0 and t['scale_rule']in ('native','local','rms') and type(t['normalize']) is bool for t in cfg['tasks'])
    tests,files=rr.check(cfg)
    tests['moment_tests']=verify(rr)
    return tests,[Path(__file__),rr.__file__]+files
def solve(t,raw):
    original=rr.draw;rr.draw=kernel
    try:return rr.solve(t,raw)
    finally:rr.draw=original
