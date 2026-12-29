"""Read-only independent PINN verification: NumPy dense evaluation, full output-grid metrics, final gradients."""
from pathlib import Path
import sys,os,math
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,json,hashlib
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import periodic_ref as ref
from types import SimpleNamespace as NS
from scipy.stats.qmc import Sobol
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def stamp(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def at(x,z,layers):
    v=np.empty((len(x),1+2*x.shape[1]),dtype=x.dtype)
    v[:,0]=z
    v[:,1::2]=np.sin(np.pi*x)
    v[:,2::2]=np.cos(np.pi*x)
    for i,(w,b) in enumerate(layers):
        v=v@w.T+b
        if i+1!=len(layers):v=np.tanh(v)
    return v[:,0]
def confirm(key):
    jobs=read(H/(key+'.json'))
    truth={};records={}
    for t in jobs:
        d=t['dim'];name=t['name']
        f=H/'ca'/key/name
        conf=read(f/'config.json');a=read(f/'score.json');b=read(f/'learning.json')
        assert conf['task']==a['task']==t and a['complete']
        for nm,dig in conf['source'].items():assert sha(H/nm)==dig
        N=t['steps'];final=b['steps'][-1]
        assert final['step']==N and final['sha']==a['model']
        epochs=[r['step'] for r in b['steps']]
        assert epochs==sorted(set(epochs))
        assert all([abs(r['lr']/(t['lr']*t['gamma']**((r['step']-1)//t['decay_every']))-1.)<1e-6 for r in b['steps']])
        assert all(np.isfinite(r['valid']).all() and np.isfinite(r['train']).all()for r in b['steps'])
        assert all((not k%5000)and k<N for k in b['redraw'])
        for k in t['snapshots']+[N]:
            assert sha(f/f'model{k}.npz')==next(r['sha']for r in b['steps']if r['step']==k)
        v=a['snapshots'][str(N)]
        assert sha(f/'pred.npz')==v['file']
        with np.load(f/'pred.npz',allow_pickle=False)as z:U=z['U'];X=z['Z'];G=z['grad']
        assert stamp(U)==v['prediction'] and stamp(X)==v['grid']
        if d not in truth:
            q=NS(**read(H/('p%d.json'%d))['tasks'][0]);n=q.test
            if d==2:
                x=(-1+(np.arange(n)+.5)*2/n)
                pts=np.stack(np.meshgrid(x,x,indexing='ij'),axis=-1).reshape(-1,2)
            else:pts=Sobol(d,seed=q.point_seed+1,scramble=True).random_base2(13)*2-1
            truth[d]=(pts,np.stack([ref.exact(pts,i/100,q)for i in range(101)]),ref.gradient(pts,1.,q))
        Y,V,D=truth[d]
        np.testing.assert_array_equal(Y,X)
        w=np.ones(101);w[[0,100]]=.5
        norm=lambda y:np.sqrt(np.sum(w[:,None]*y*y))
        e=norm(U-V)/norm(V)
        dg=np.linalg.norm(G-D)/np.linalg.norm(D)
        assert abs(e/v['est']-1)<1.e-10 and abs(dg/v['gradient']-1)<1.e-7
        with np.load(f/f'model{N}.npz',allow_pickle=False)as z:
            layers=[(z[f'{i}.weight'].astype(float),z[f'{i}.bias'].astype(float))for i in range(t['depth']+1)]
            assert len(layers)*2==len(z.files)
        assert all(w.shape[0]==t['width']for w,bias in layers[:-1])
        assert layers[0][0].shape[1]==1+d*2 and layers[-1][0].shape[0]==1
        assert a['parameters']==sum(x.size+y.size for x,y in layers)
        g=np.random.default_rng(5631+t['seed'])
        idx=g.choice(len(X),97,replace=False)
        errs=[]
        for j in [0,7,35,60,89,100]:
            vj=at(X[idx],j*.01,layers)
            errs.append(float(np.max(abs(vj-U[j,idx]))))
        ds=np.stack([at(X[idx]+k*1.e-16j,1.,layers).imag/1.e-16 for k in np.eye(d)],axis=1)
        delta=float(np.linalg.norm(ds-G[idx])/np.linalg.norm(D[idx]))
        assert max(errs)<max(2.e-4,.002*e) and delta<max(3.e-4,.003*dg)
        records[name]=dict(grid=stamp(X),solution=e,derivative=dg,max_sample_gap=max(errs),grad_gap=delta,score=sha(f/'score.json'),steps=sha(f/'learning.json'),model=a['model'])
    p=H/'ca'/key/'validation.json'
    report=dict(code=sha(Path(__file__)),runs=records)
    if not p.exists():p.write_text(json.dumps(report,indent=1))
    assert read(p)==report
    print('verified',key,len(jobs),max(r['max_sample_gap']for r in records.values()),flush=True)
if __name__=='__main__':
    for q in sys.argv[1:]:confirm(q)
