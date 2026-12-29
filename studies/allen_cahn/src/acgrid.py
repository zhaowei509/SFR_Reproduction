"""Symmetry-compressed evaluation of the complete authors' grids, inclusive endpoints.
Do not assume the numerical reference is symmetric. Retain within-orbit variations exactly."""
from pathlib import Path
import sys,math,json,itertools,hashlib
import numpy as np
from parse3 import sha
from ac_audit import ic
from released import data
H=Path(__file__).resolve().parent
def load_grid(d):
    return np.load(H/f'grid{d}.npz',allow_pickle=False)
def make(d):
    meta,w,truth=data(d)
    # Sort absolute indices into nondecreasing order. Count the contribution of each point.
    x=np.arange(129)-64
    coords=np.abs(np.stack(np.meshgrid(*([x]*d),indexing='ij'),-1).reshape(-1,d))
    coords.sort(axis=1)
    keys=coords@65**np.arange(d)
    unique,first,inverse,counts=np.unique(keys,return_index=True,return_inverse=True,return_counts=True)
    inverse=inverse.ravel()
    assert len(unique)==math.comb(64+d,d) and np.sum(counts)==129**d
    pts=coords[first]/64
    assert np.array_equal(coords,pts[inverse]*64)
    assert abs(truth[0].ravel()-ic(pts)[inverse]).max()<1.e-10
    mu=[];residual=[];norm=[]
    for row in truth:
        f=row.ravel()
        avg=np.bincount(inverse,weights=f)/counts
        v=np.sum((f-avg[inverse])**2)
        n=np.sum(f*f)
        np.testing.assert_allclose(np.sum(counts*avg**2)+v,n,rtol=5.e-14,atol=0)
        mu.append(avg);residual.append(v);norm.append(n)
    a=H/f'grid{d}.npz'
    record=dict(pts=pts,inverse=inverse,counts=counts,mu=np.array(mu),residual=np.array(residual),norm=np.array(norm))
    if not a.exists():np.savez(a,**record)
    with load_grid(d) as q:
        for k,v in record.items():np.testing.assert_array_equal(v,q[k])
    meta=dict(reference=meta['ref'],grid=sha(a),script=sha(Path(__file__)),size=129**d,num=len(pts),
              variation=float(np.sqrt(sum(residual)/sum(norm))))
    print('symmetric grid',d,meta)
    q=H/f'grid{d}.json'
    if not q.exists():q.write_text(json.dumps(meta,indent=1))
    assert json.loads(q.read_bytes())==meta
if __name__=='__main__':
    for k in sys.argv[1:]:make(int(k))
