"""Optional experiments in their own process. The archived SFR is not edited.
A cap on the extra squared augmented residual changes the index at which OMP
stops, not its ranking, the retained columns, or their joint refit.
"""
from types import SimpleNamespace as NS
from math import sqrt
import numpy as np
import torch
import periodic as pc
from pathlib import Path
parent_select=pc.Basis.select
parent_draw=pc.F.renew

def budget(rule,best,n,tau,kappa):
    assert n>0 and tau>0 and best>0 and kappa>1
    a=best
    if rule=='cap':a=min(best,n*tau)
    elif rule=='mid':a=sqrt(best*min(best,n*tau))
    elif rule!='rel':raise ValueError(rule)
    return (kappa*kappa-1)*a
def select(b,g,y,o):
    res=torch.cat([g,torch.zeros_like(y)])-b.Q@y
    best=float(res@res)
    limit=budget(o.rule,best,g.numel(),o.tau,o.kappa)
    ids,extra=pc.F.prefix(b.R.cpu().numpy(),y.cpu().numpy(),limit)
    ratio=sqrt(1+extra/best)
    assert 0<len(ids)<=o.width and len(set(ids))==len(ids)
    assert ratio<=o.kappa*(1+1.e-8) and extra<=limit*(1+1.e-8)+1e-23*max(1.,float(y@y))
    b._select_stats=dict(best=best,extra=extra,limit=limit,retain=len(ids))
    return ids,ratio
def draw(params,c,ids,step,o):
    out=parent_draw(params,c,ids,step,o)
    n=len(ids)
    if o.dilate:
        # The same multiplier on the weight and bias leaves the zero level set unchanged.
        out[n:]*=sqrt(1.+o.sigma**2)**o.dilate
    assert np.array_equal(out[:n],params[ids]) and np.isfinite(out).all()
    return out
def verify():
    gen=np.random.default_rng(10071)
    a=gen.normal(size=(64,13))
    y0=gen.normal(size=13)
    target=a@y0+.01*gen.normal(size=64)
    X=np.vstack((a,1.e-3*np.eye(13)));v=np.r_[target,np.zeros(13)]
    Q,R=np.linalg.qr(X);y=Q.T@v
    b=NS(Q=torch.tensor(Q),R=torch.tensor(R))
    g=torch.tensor(target);zz=torch.tensor(y)
    rfull=np.linalg.norm(X@np.linalg.lstsq(X,v,rcond=None)[0]-v)**2
    params=gen.normal(size=(12,7))
    def err(subset):
        m=X[:,list(subset)+[12]]
        return np.linalg.norm(m@np.linalg.lstsq(m,v,rcond=None)[0]-v)**2
    checked=0
    for k in [2.,100.,200.,500.]:
        o=NS(width=12,seed=1003,sigma=.3,tau=2.4e-6,kappa=k,rule='rel',dilate=0)
        ids0,ratio0=parent_select(b,g,zz,o)
        limit0=None
        for mode in ('rel','mid','cap'):
            o.rule=mode
            ids,ratio=select(b,g,zz,o)
            if mode=='rel':assert ids==ids0 and abs(ratio/ratio0-1)<2e-13
            h=b._select_stats
            np.testing.assert_allclose(h['best'],rfull,rtol=1.e-10,atol=0.)
            np.testing.assert_allclose(err(ids),rfull+h['extra'],rtol=1.e-10,atol=2.e-12)
            assert err(ids)-rfull<=h['limit']+1.e-11
            if len(ids)>1:assert err(ids[:-1])-rfull>h['limit']-1.e-11
            if limit0 is not None:
                assert h['limit']<=limit0 and ids[:len(old)]==old
            limit0=h['limit'];old=ids
            for o.dilate in [0,1,2]:
                trial=draw(params,y0,ids,1,o);initial=parent_draw(params,y0,ids,1,o)
                np.testing.assert_array_equal(trial[:len(ids)],params[ids])
                np.testing.assert_allclose(trial[len(ids):],initial[len(ids):]*(1+o.sigma**2)**(.5*o.dilate),rtol=1e-14,atol=0.)
            checked+=1
    return checked
def check(cfg):
    global base
    assert cfg['underlying'] in ('periodic','cuda_ball')
    if cfg['underlying']=='periodic':base=pc
    else:import cuda_ball as base
    tests,files=base.check(cfg)
    for t in cfg['tasks']:
        assert t['rule'] in ('rel','mid','cap') and t['dilate'] in (0,1,2)
        assert 'variant' not in t
    tests['direct_bound_checks']=verify()
    return tests,[pc.__file__,base.__file__]+files
def solve(t,raw):
    items=[]
    def capture(b,g,y,o):
        ids,ratio=select(b,g,y,o)
        items.append(b._select_stats)
        return ids,ratio
    assert pc.Basis.select is parent_select and pc.F.renew is parent_draw
    pc.Basis.select=capture;pc.F.renew=draw
    try:q,a=base.solve(t,raw)
    finally:pc.Basis.select=parent_select;pc.F.renew=parent_draw
    if a is not None:
        assert len(items)==len(q['events'])
        n=len(a['X'])
        for r,e in zip(items,q['events']):
            assert e['p']==r['retain'] and r['best']>=n*e['pre']*(1-1.e-3)
            # Check the unregularized MSE against the measured retained-fit objective.
            assert n*e['post'] <= (r['best']+r['extra'])*(1+1.e-3)+1.e-15*n
            e.update(r)
    return q,a
