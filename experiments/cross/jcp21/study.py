"""Shared checkpoint format and prefix test for the December 20 diagnostics."""
from pathlib import Path
import sys,os,json,hashlib,time,math
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
from threadpoolctl import threadpool_limits
HOME=Path(__file__).resolve().parent
CROSS=HOME.parent
sys.path[:0]=[str(CROSS),str(CROSS/'domain19')]
RESULTS=HOME/'results'
RULES=['sfr','coef','random','fresh']
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stamp(v):
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
def ident(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    if isinstance(v,np.ndarray):return v.tolist()
    raise TypeError(type(v))
def save(p,d):
    tmp=p.with_suffix('.writing')
    tmp.write_text(json.dumps(d,default=ident,allow_nan=False,indent=1),encoding='utf-8')
    tmp.replace(p)
def read(p):return json.loads(p.read_bytes())
def checkstop(folder):
    if any((p/'STOP').exists() for p in (HOME,folder,CROSS)):
        raise InterruptedError('stopped by operator at checkpoint')
def folder(key):
    d=RESULTS/key
    d.mkdir(exist_ok=True,parents=True)
    raw=HOME/'raw'/key
    raw.mkdir(exist_ok=True,parents=True)
    return d,raw
def campaign(key,sources,plan,tests,runner):
    out,raw=folder(key)
    index=out/'manifest.json'
    src={Path(p).relative_to(CROSS.parent).as_posix():digest(p) for p in sources+[__file__]}
    config=dict(source=src,plan=plan)
    if index.exists():
        man=read(index)
        assert all(man[k]==v for k,v in config.items())
    else:
        man=dict(**config,tests=tests,started=time.time(),status='running',runs=[])
        save(index,man)
    for i,t in enumerate(plan):
        checkstop(raw)
        fname=out/(t['id']+'.json')
        if fname.exists():
            a=read(fname)
            assert a['task']==t
            if a.get('raw_sha'):assert digest(raw/(t['id']+'.npz'))==a['raw_sha']
        else:
            print(key,i+1,'begin',t['id'],flush=True)
            a=runner(t,raw)
            a.update(task=t)
            save(fname,a)
        row={k:a[k] for k in ('status','est','seconds','updates','message','mean_p','full') if k in a}
        row.update(id=t['id'],sha=digest(fname))
        if i>=len(man['runs']):
            man['runs'].append(row)
            save(index,man)
            print(i+1,row['status'],t['id'],row.get('est'),round(row.get('seconds',0),2),row.get('updates'),row.get('message',''),flush=True)
        else:assert man['runs'][i]==row
    man.update(status='complete',finished=time.time())
    save(index,man)
def prefix(A,y,limit,order=None):
    """Identical operations to residual_omp.prefix, with optional prescribed order."""
    a=np.asfortranarray(A)
    v=y.copy()
    m=len(y)-1
    assert a.shape==(m+1,m+1) and limit>=0
    norm=np.sqrt(np.einsum('ij,ij->j',a,a))
    assert np.isfinite(y).all() and np.isfinite(norm).all() and np.all(norm>0)
    scale=1/norm
    Z=np.empty_like(a,order='F')
    ids=[]
    index=m
    for j in range(m+1):
        z=a[:,index].copy()
        if j:
            B=Z[:,:j]
            z-=B@(B.T@z)
            z-=B@(B.T@z)
        length=np.sqrt(z@z)
        if not length>np.finfo(float).eps*max(1.,norm[index]):
            raise FloatingPointError('dependent column')
        z/=length
        Z[:,j]=z
        v-=z*(z@v)
        scale[index]=0.
        extra=float(v@v)
        if j==m or (j>0 and extra<=limit):break
        prev=extra
        if order is None:
            scores=np.abs(a.T@v)*scale
            scores[scale==0]=-1
            index=int(np.argmax(scores))
        else:index=int(order[j])
        ids.append(index)
    assert len(ids)==len(set(ids)) and (j==1 or prev>limit) and extra<=limit
    return ids,prev,extra
def select(R,y,j0,rule,c,seed,t,kappa=100.):
    assert j0>0 and kappa>1
    m=len(y)-1
    if rule=='coef':
        assert c.shape==(m,)
        order=np.argsort(-np.abs(c),kind='stable')
    elif rule=='random':order=np.random.default_rng([seed,19,t]).permutation(m)
    else:
        assert rule in ('fresh','sfr')
        order=None
    ids,b,a=prefix(R,y,j0*(kappa**2-1),order)
    log=dict(step=t,p=len(ids),before=math.sqrt(1+b/j0),after=math.sqrt(1+a/j0),j0=j0,
             ids=ids)
    return ids,log
def precheck(native):
    gen=np.random.default_rng(405431)
    A=gen.normal(size=(104,34))
    b=A@gen.normal(size=34)+.0002*gen.normal(size=104)
    Q,R=np.linalg.qr(A,mode='reduced')
    y=Q.T@b
    j0=np.linalg.norm(b-Q@y)**2
    c=np.linalg.solve(R,y)[:-1]
    for kappa in [1.5,100.,3000.,50000.]:
        for rule in RULES:
            ids,L=select(R,y,j0,rule,c,99,7,kappa)
            if rule in ('sfr','fresh'):assert native(R,y,j0*(kappa**2-1))[0]==ids
            for key,s in [('before',ids[:-1]),('after',ids)]:
                U=A[:,[-1]+s]
                test=np.linalg.norm(b-U@np.linalg.lstsq(U,b,rcond=None)[0])/np.sqrt(j0)
                np.testing.assert_allclose(L[key],test,rtol=1.e-10)
    return 'native OMP support and independent original-matrix least-squares test passed'
def blocks(seeds):
    # Balance position and first-order carryover in the first four blocks.
    return [(s,RULES[(a+i)%4]) for i,s in enumerate(seeds) for a in (0,1,3,2)]
def summarize(log,M):
    assert log and all((x['p']==1 or x['before']>100) and x['after']<=100.000000001 for x in log)
    return dict(mean_p=np.mean([a['p'] for a in log]),full=sum(a['p']==M for a in log),
                min_previous=min(a['before'] for a in log),max_retained=max(a['after'] for a in log),
                replacement=sum(M-a['p'] for a in log))
