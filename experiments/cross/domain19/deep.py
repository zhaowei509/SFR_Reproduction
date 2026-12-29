"""Multiscale tanh on physical coordinates. Same layer rule as SDTM's MSBlock.
Runs the rotation experiment. The unmodified flower solver supplies the stepper
and the QR, stopping, renewal and refit code. No input skip connections.
"""
from pathlib import Path
from types import SimpleNamespace
import os, sys, argparse, json, time, inspect
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'geometry19'),str(HERE.parent/'flower')]
import flower as f
from flower import np
import batch
from batch import digest,dump
import verify
from functools import lru_cache
def draw(o,r=None):
    rng=np.random.default_rng([o.seed,0])
    s=r if r is not None else o.r
    return np.column_stack((rng.uniform(-s,s,(o.width,16)),rng.normal(size=o.width)))
@lru_cache(None)
def first(seed):
    gen=np.random.default_rng([seed,7])
    a=np.repeat(np.arange(1,5),4).astype(float)
    return gen.uniform(-1.,1.,(16,2)),gen.normal(size=16),a
def tanh_jet(x):
    b=[np.tanh(x[0])]
    for n in range(1,len(x)):
        b.append(sum((i*x[i])*((1. if n==i else 0.)-sum(b[j]*b[n-i-j] for j in range(n-i+1))) for i in range(1,n+1))/n)
    return b
def basis(z,par,o,k=0):
    w,c,a=first(o.seed)
    h=[np.stack((v.real,v.imag),1)@(w.T*a) for v in f.orbit(z,o,k)]
    h[0]+=c
    q=[(v/a)@par[:,:-1].T for v in tanh_jet(h)]
    q[0]+=par[:,-1]
    d=(1-abs(f.disk(z,o))**2)[:,None]
    return [np.column_stack((d*b,d if i==0 else np.zeros_like(d))) for i,b in enumerate(tanh_jet(q))]
def evaluate(z,par,c,o):
    # Independent direct representation with the layer scales on the outputs.
    w,b,a=first(o.seed)
    x=np.column_stack([z.real,z.imag])
    features=np.tanh(x@w.T*a+b)/a
    u=np.tanh(features@par[:,:16].T+par[:,16])@c[:-1]+c[-1]
    return (1-abs(f.disk(z,o))**2)*u
def validate_source():
    import ast
    path=HERE.parent/'residual_omp.py'
    if path.exists():
        tree=ast.parse(path.read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prefix')
        assert ast.dump(function)==ast.dump(ast.parse(inspect.getsource(f.prefix)).body[0])
def run(o,arms,dest,key):
    t0=time.perf_counter()
    checks=f.validate(o)
    z=f.points(o.n,80957,o)
    test=f.points(o.test,4514,o)
    assert not np.intersect1d(z,test).size
    ref=verify.reference(test[None,:],np.arange(101)[:,None]/100.,vars(o))
    assert np.max(np.abs(ref-f.exact(test[None,:],np.arange(101)[:,None]/100.,o)))<3e-14
    obj=dict(args=vars(o),checks=checks,status='running',sha256=digest(HERE/'deep.py'))
    rec={'id':key,'problem':'flower','summary':obj,'reference_energy':(ref**2).sum(1).tolist()}
    save={}
    params={}
    td=dest/key
    td.mkdir()
    try:
        for m in arms:
            obj['current']=m
            if m!='sfr':
                tic=time.perf_counter()
                base=f.Basis(z,test,draw(o,o.tuned_r if m=='tuned' else o.r),o)
                start=base.fit(f.initial(z,o))
                cost=time.perf_counter()-tic
            v=f.solve(m,z,test,o,base,start,cost)
            if m=='sfr':
                assert np.array_equal(save['fixed']['pred'][0],v['pred'][0])
                assert np.array_equal(save['fixed']['saved'][0][0],v['saved'][0][0])
            save[m]=v
            for j,(p,c) in enumerate(v['saved']):
                params[m+'_p'+str(j)]=p
                params[m+'_c'+str(j)]=c
                if j in [0,3]:
                    diff=max(abs(v['pred'][0 if j==0 else -1]-evaluate(test,p,c,o)))
                    assert diff<max(1e-10,80*np.finfo(float).eps*abs(c).sum()),diff
            e=np.sum((ref-v['pred'])**2,1)
            rec[m+'_energy']=e.tolist()
            q=f.metrics(v['pred'],ref)
            den=np.sum(ref**2,1)
            assert abs(q['est']-np.sqrt(np.sum(e[1:]+e[:-1])/np.sum(den[1:]+den[:-1])))<1e-13
            q.update(seconds=v['seconds'],updates=len(v['events']),events=v['events'],coefficient_norm_max=float(max(v['norms'])))
            obj[m]=q
            assert np.isfinite(q['est'])
        data=f.renderdata(save,o)
        for m,v in save.items():
            assert v['boundary_max']<1e-9
            obj[m].update(boundary_max=v['boundary_max'],snapshot_errors=v['snapshot_errors'])
        np.savez_compressed(td/'raw.npz',test=test,train=z,reference=ref,**params,**{m+'_'+k:v[k] for m,v in save.items() for k in ('loss','pred','norms')})
        rec['raw_sha']=digest(td/'raw.npz')
        if o.seed==batch.SEEDS[0]:
            p=dest/'export'/(key+'.npz')
            w,b,a=first(o.seed)
            np.savez_compressed(p,**params,first_w=w,first_b=b,scales=a)
            rec['params_sha']=digest(p)
        obj['status']='ok'
        del obj['current']
    except (FloatingPointError, np.linalg.LinAlgError) as e:
        obj.update(status='failed',error=repr(e))
    rec['elapsed']=time.perf_counter()-t0
    dump(dest/'export'/(key+'.json'),rec)
    print(key,obj['status'],*[f"{obj[m]['est']:.5g}" for m in arms if m in obj],flush=True)
    return obj
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--dev',action='store_true')
    ap.add_argument('--tuned',type=float)
    a=ap.parse_args()
    assert a.dev or a.tuned
    root=a.out
    exp=root/'export'
    exp.mkdir(parents=True)
    f.basis=basis;f.draw=draw
    validate_source()
    def opts(s,al,r=1.,n=4096,tuned=1.):
        return SimpleNamespace(seed=s,net='ms',alpha=al,r=r,test=n,tuned_r=tuned,width=180,grid=81,n=1600,
            steps=300,gap=12,omega=np.pi/2,rate=1.7,ridge=1e-20,tau=1e-10,sigma=.65,kappa=100.,map='physical')
    src=[Path(__file__),Path(f.__file__),Path(verify.__file__),Path(batch.__file__)]
    man=dict(status='running',sha={p.name:digest(p) for p in src},plan=[],passed=[],failed=[])
    fn=exp/'manifest.json'
    tuned=a.tuned
    if a.dev:
        rows=[]
        for scale in [.4,1.,1.5,2.,3.,4.,6.]:
            result=run(opts(20261219,.55,scale,900),['fixed'],root,'scale_'+str(scale))
            if result['status']=='ok':rows.append((result['fixed']['est'],scale))
        tuned=min(rows)[1]
        man['sweep']=rows
        print('selected',tuned,flush=True)
    for seed in ([20261219] if a.dev else batch.SEEDS):
        for al in [0.,.55]:
            key=f"flower_{'disk' if not al else 'star'}_ms_{seed}"
            man['plan'].append(dict(id=key,pde='flower',settings=vars(opts(seed,al,tuned=tuned))))
    dump(fn,man)
    for case in man['plan']:
        if (root/'STOP').exists() or Path('STOP').exists():raise InterruptedError()
        row=run(SimpleNamespace(**case['settings']),batch.ARMS,root,case['id'])
        man['passed' if row['status']=='ok' else 'failed'].append(case['id'])
        dump(fn,man)
        if len(man['failed'])>=2:raise ValueError('recurrent failures')
    man.update(status='complete',export_sha={p.name:digest(p) for p in exp.iterdir() if p!=fn})
    dump(fn,man)
if __name__=='__main__':
    with f.threadpool_limits(limits=1):main()
