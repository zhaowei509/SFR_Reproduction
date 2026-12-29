"""Diagnostic figures extracted from the whole fixed test set. No selection of a representative seed."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from released import data,sha,read
from threadpoolctl import threadpool_limits
import numpy as np
import json
def extract(key):
    cfg=read(H/(key+'.json'));d=cfg['tasks'][0]['dim']
    p=H/'allen'/key
    audit=read(p/'audit.json')
    meta,_,truth=data(d)
    grid=read(H/f'grid{d}.json');model=read(H/f'published{d}.json')['models']['c0']
    assert meta['ref']==grid['reference'] and sha(H/f'grid{d}.npz')==grid['grid']
    src=H/f'pred_ac{d}_c0.npy'
    assert sha(src)==model['prediction']
    ca=np.load(src,mmap_mode='r',allow_pickle=False)
    assert ca.shape==truth.shape
    with np.load(H/f'grid{d}.npz',allow_pickle=False)as f:
        idx=f['inverse'].reshape(truth.shape[1:]);pts=f['pts']
    sub=(slice(None),slice(None))+((64,)if d==3 else ())
    idx=idx[sub]
    frames=[0,(len(truth)-1)//2,len(truth)-1]
    Y=np.stack([truth[i][sub] for i in frames])
    X=np.linspace(-1,1,129);x,y=np.meshgrid(X,X,indexing='ij')
    np.testing.assert_allclose(Y[0],np.cos(np.pi*x)*np.cos(np.pi*y)*(-np.expm1(-x*x-y*y)),atol=2e-12)
    caerr=abs(ca[-1][sub].astype(float)-Y[-1])
    out=dict(reference=Y,ca=caerr)
    hashes={}
    for method in ['Fixed','SFR']:
        jobs=[t for t in cfg['tasks']if t['arm']==method]
        assert len(jobs)==10
        errors=[]
        for task in jobs:
            name=task['id'];f=p/'raw'/(name+'.npz')
            h=sha(f)
            assert h==audit['runs'][name]['raw']
            hashes[name]=h
            with np.load(f,allow_pickle=False)as z:
                assert np.array_equal(z['Z'],pts)
                errors.append(z['U'][-1,idx]-Y[-1])
        out[method]=np.sqrt(np.mean(np.array(errors)**2,axis=0))
    assert all(np.isfinite(z).all() for z in out.values())
    file=H/f'section_{key}.npz';receipt=file.with_suffix('.json')
    if not file.exists():
        with file.open('xb')as f:np.savez_compressed(f,**{k:q.astype('<f4')for k,q in out.items()})
    with np.load(file,allow_pickle=False)as f:
        for k,z in out.items():np.testing.assert_array_equal(z.astype('<f4'),f[k])
    info=dict(key=key,width=cfg['tasks'][0]['width'],frame=frames,dim=d,hashes=hashes,
           network=model['prediction'],reference=meta['ref'],array=sha(file),code=sha(Path(__file__)))
    if not receipt.exists():
        with receipt.open('x')as f:json.dump(info,f,indent=1)
    assert read(receipt)==info
    print(key,file.stat().st_size,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for key in sys.argv[1:]:extract(key)
