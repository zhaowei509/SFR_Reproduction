"""Post-process stored 51/101-frame fields against independent Fourier split meshes.
All original author nodes, including the two periodic endpoints, retain their correct multiplicities."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from ac_split_ref import read,F,put
from parse3 import sha
from threadpoolctl import threadpool_limits
import numpy as np
def mu_norm(U,c):
    return (U*U)@c
def relative(e,n):
    w=np.ones(len(n));w[[0,-1]]=.5
    return [float(np.sqrt((w@e)/(w@n))),float(np.sqrt(e.sum()/n.sum())),float(np.sqrt(e[-1]/n[-1]))]
def build(d):
    ref=read(H/f'grid{d}.json');f=H/f'grid{d}.npz'
    assert sha(f)==ref['grid']
    with np.load(f,allow_pickle=False)as b:
        p=b['pts'];c=b['counts'];base=b['mu'];asym=b['residual'];norm=b['norm']
    assert c.sum()==129**d
    t=read(H/f'published{d}.json')
    assert t['release']['ref']==ref['reference']
    z=np.arange(-64,65);x=np.abs(np.stack(np.meshgrid(*([z]*d),indexing='ij'),axis=-1).reshape(-1,d))
    x.sort(axis=1)
    mapping=np.full(65**d,-1,dtype=np.int64)
    stride=65**np.arange(d)
    mapping[(p*64).astype(int)@stride]=np.arange(len(p))
    ix=mapping[x@stride];assert np.min(ix)>=0 and np.array_equal(np.bincount(ix),c)
    del x
    public=t['models']['c0'];source=H/f'pred_ac{d}_c0.npy'
    assert sha(source)==public['prediction']
    ca=np.load(source,mmap_mode='r',allow_pickle=False)
    assert ca.shape==(len(norm),)+(129,)*d
    y=[];v=[]
    for a in ca:
        s=a.ravel().astype(float);m=np.bincount(ix,weights=s)/c
        y.append(m);v.append(np.sum((s-m[ix])**2))
    y=np.stack(y);v=np.array(v)
    refs={};markers={};scores=[]
    for n in (128,256):
        for N in [200,400]:
            k=f's{d}_{n}_{N}'
            j=read(F/(k+'.json'))
            f=F/(k+'.npz')
            assert sha(f)==j['field']and sha(H/'ac_split_ref.py')==j['code']and j['grid']==ref['grid']
            with np.load(f,allow_pickle=False)as h:
                assert np.array_equal(h['pts'],p)
                U=h['U']
            assert U.shape==base.shape and np.max(abs(U[0]-base[0]))<1.e-11
            nn=mu_norm(U,c)
            err=relative(mu_norm(base-U,c)+asym,nn)
            eca=relative(mu_norm(y-U,c)+v,nn)
            # Full expansion at the last frame, independent of the grouped summation.
            full=ca[-1].ravel().astype(float)-U[-1,ix]
            assert abs(float(np.sum(full*full)/nn[-1])**.5-eca[2])<1.e-11
            refs[k]=(U,nn);markers[k]=j
            scores.append(dict(field=k,author=err,pinn=eca))
    series=[]
    for i,j in [(0,1),(2,3),(0,2),(1,3)]:
        a,b=[list(refs)[l]for l in (i,j)]
        A=refs[a][0];B,D=refs[b]
        series.append(dict(coarse=a,fine=b,error=relative(mu_norm(A-B,c),D)))
    z=dict(dim=d,field_info=markers,values=scores,distances=series,public=public['est'],grid=ref['grid'],
           pred=public['prediction'],source=sha(Path(__file__)),physical=ref['reference'])
    put(F/f'compare{d}.json',z)
    return c,base,asym,norm,refs
def grade(key,db):
    p=H/'allen'/key;cfg=read(p/'manifest.json')['config']
    d=cfg['tasks'][0]['dim']
    x=read(p/'audit.json');lock=read(p/'complete.json')
    assert sha(p/'manifest.json')==lock['manifest']
    c,base,asym,norm,refs=db[d]
    rows=[]
    for task in cfg['tasks']:
        nm=task['id'];f=p/(nm+'.json')
        assert sha(f)==lock['records'][nm]
        a=read(f);assert a['task']==task
        if a['status']!='completed':continue
        b=p/'raw'/(nm+'.npz')
        assert sha(b)==a['raw_sha']==x['runs'][nm]['raw']
        with np.load(b,allow_pickle=False)as t:U=t['U']
        assert U.shape==base.shape
        e0=relative(mu_norm(base-U,c)+asym,norm)
        assert abs(e0[0]/a['est']-1)<1.e-10 and abs(e0[1]/a['public']-1)<1.e-10
        vals={k:relative(mu_norm(U-V,c),den) for k,(V,den) in refs.items()}
        rows.append(dict(id=nm,raw=a['raw_sha'],original=e0,scores=vals))
    assert len(rows)==x['checked']
    put(F/f'rescore_{key}.json',dict(key=key,rows=rows,audit=sha(p/'audit.json'),data=sha(F/f'compare{d}.json'),code=sha(Path(__file__))))
    print(key,len(rows),'checked',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        dims={read(H/(k+'.json'))['tasks'][0]['dim']for k in sys.argv[1:]}
        db={d:build(d)for d in dims}
        for k in sys.argv[1:]:grade(k,db)
