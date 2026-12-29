"""Independent aggregate on all author grid nodes with full multiplicity, including every time layer."""
import sys
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from parse3 import sha
from released import data
from ac_audit import evalnet,ic
from threadpoolctl import threadpool_limits
import numpy as np,json
def read(f):return json.loads(f.read_bytes())
def check(key):
    dest=H/'allen'/key
    desc=read(dest/'manifest.json');lock=read(dest/'complete.json')
    assert lock['manifest']==sha(dest/'manifest.json')
    jobs=desc['config']['tasks'];d=jobs[0]['dim']
    meta,_,truth=data(d)
    out={}
    # Fresh reconstruction of the mapping to each orbit's lexicographic representative.
    a=np.abs(np.arange(129)-64)
    xyz=np.stack(np.meshgrid(*([a]*d),indexing='ij'),axis=-1).reshape(-1,d)
    xyz.sort(1)
    stride=(65**np.arange(d))[::-1]
    keys=xyz@stride
    index=None
    for t in jobs:
        nm=t['id'];f=dest/(nm+'.json')
        assert sha(f)==lock['records'][nm]
        q=read(f)
        if q['status']=='failed':continue
        path=dest/'raw'/(nm+'.npz')
        assert q['raw_sha']==sha(path) and q['reference']==meta['ref']
        with np.load(path,allow_pickle=False) as b:
            Z=b['Z'];X=b['X'];P=b['par'];c=b['c'];U=b['U']
            assert min(abs(X.ravel()*64-np.rint(X.ravel()*64)))>0
            if index is None:
                keysub=(Z*64).astype(int)@stride
                lookup=np.full(65**d,-1)
                lookup[keysub]=np.arange(len(Z));index=lookup[keys]
                assert np.min(index)>=0 and np.array_equal(Z[index],xyz/64.)
                chk=Z
            assert np.array_equal(Z,chk)
            direct=[];w=[];v=[]
            for i,g in enumerate(truth):
                direct.append(np.sum((U[i,index]-g.ravel())**2));w.append(np.sum(g**2))
            a0,dd=np.array(direct),np.array(w)
            E=np.sqrt(np.sum(a0[1:]+a0[:-1])/np.sum(dd[1:]+dd[:-1]))
            pub=np.sqrt(a0.sum()/dd.sum())
            diff=max(abs(E/q['est']-1),abs(pub/q['public']-1))
            assert diff<5e-7
            for j,y in [(0,0),(4,-1)]:
                nz=np.linspace(0,len(Z)-1,min(256,len(Z)),dtype=int)
                alt=evalnet(Z[nz],P[j],c[j],t['mode'])
                v.append(np.max(abs(alt-U[y,nz])))
            assert max(v)<max(1.e-8,5.e-3*q['est']),(v,q['est'])
            assert len(b['loss'])==t['N']+1 and len(U)==len(truth)
            out[nm]=dict(relative_delta=diff,model_gaps=v,raw=q['raw_sha'])
    fn=dest/'audit.json'
    audit=dict(checked=len(out),runs=out,sha=sha(Path(__file__)))
    if not fn.exists():fn.write_text(json.dumps(audit,indent=1))
    assert read(fn)==audit
    print(key,len(out),max((z['relative_delta'] for z in out.values()),default=None))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for key in sys.argv[1:]:check(key)
