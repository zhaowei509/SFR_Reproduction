"""CPU transfer on the original two Example 9 geometries. All changes are process-local."""
from pathlib import Path
from types import SimpleNamespace as NS
import curve as base
from retain_vector import prefix_res
import tangent_rules as T
import numpy as np
import math
F=base.F

def direction(A,Z,res,P,ids):
    d=A[:,-1:]
    da=d-A[:,ids]**2/np.where(d==0.,1.,d)
    return (da.T@(Z*res[:,None]))*T.scales(P,P[ids])

def check(cfg):
    tests,src=base.check(cfg)
    assert all(t["parent"]=="coeff" and t["tilt"]==(t["arm"]=="Tilt") for t in cfg['tasks'])
    tests['retained_fit']=T.verify(base)
    o=NS(**cfg['tasks'][0])
    z=F.points(217,814,o);X=base.xy(z)
    Z=np.c_[X,np.ones(len(X))]
    P=F.draw(o)[:25];A=F.basis(z,P,o)[0]
    np.testing.assert_allclose(A,np.c_[np.tanh(Z@P.T),np.ones(len(X))]*base.d(X,o)[:,None],atol=5.e-15)
    ids=[0,2,3,7,9];r=np.random.default_rng(5432).normal(size=len(X))
    v=direction(A,Z,r,P,ids)
    for j in range(3):
        p=P[ids].astype(complex);p[:,j]+=1.e-20j*T.scales(P,P[ids])[j]
        direct=(r@(F.basis(z,p,o)[0][:,:-1].imag/1.e-20))
        np.testing.assert_allclose(v[:,j],direct,atol=2e-12,rtol=1e-10)
    tests['curve_sensitivity']=True
    return tests,src+[base.__file__,T.__file__,Path(__file__).parent/'retain_vector.py']

def solve(t,raw):
    if not t['tilt']:return base.solve(t,raw)
    init=F.Basis.__init__;pick=F.Basis.select;old=F.renew
    data={}
    def create(b,z,test,P,o):
        init(b,z,test,P,o)
        if 'Z' not in data:data['Z']=np.c_[base.xy(z),np.ones(len(z))]
    def select(b,g,y,o):
        e=np.r_[g,np.zeros(len(y))]-b.Q@y
        best=np.linalg.norm(e)**2
        ids,extra,v=prefix_res(b.R,y,(o.kappa**2-1)*best)
        assert ids and extra<=best*(o.kappa**2-1)*(1+1e-8)
        r=e[:len(g)]+b.Q[:len(g)]@v
        assert 'q'not in data
        data['q']=direction(b.A,data['Z'],r,b.par,ids)
        assert np.isfinite(data['q']).all()
        return ids,math.sqrt(1+extra/best)
    def renew(P,c,ids,j,o):return T.sample(P,c,ids,j,o,data.pop('q'))
    F.Basis.__init__=create;F.Basis.select=select;F.renew=renew
    try:
        x=base.solve(t,raw)
        assert 'q'not in data
        return x
    finally:
        F.Basis.__init__=init;F.Basis.select=pick;F.renew=old
