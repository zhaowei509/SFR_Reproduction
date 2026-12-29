"""Adjust only the INITIAL weight range, applying the same rule to Fixed and SFR.
The PDE, features, bounding of the residual and every renewal are unmodified.
"""
import periodic_cpu as pc
import numpy as np
from types import SimpleNamespace as NS
isotropic=pc.draw
def draw(q):
    p=isotropic(q)
    p[:,2:-1]*=q.transverse
    return p
def check(cfg):
    pc.draw=draw
    for t in cfg['tasks']:
        assert 0<t['transverse']<=1
        o=NS(**t)
        a=isotropic(o);b=draw(o)
        assert np.array_equal(a[:,[0,1,-1]],b[:,[0,1,-1]])
        assert np.array_equal(a[:,2:-1]*o.transverse,b[:,2:-1])
        assert np.array_equal(draw(NS(**dict(t,transverse=1.))),a)
    tests,files=pc.check(cfg)
    tests.update(identical_at_unit_scale=True,only_initial_weight_ranges=True)
    return tests,[pc.__file__]+files
solve=pc.solve
