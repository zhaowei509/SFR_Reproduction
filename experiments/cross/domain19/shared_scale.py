"""Prospective A/B paired experiment at the dev-selected fixed-basis scale.
SFR's renewal parameters are locked before these ten domain/seed combinations.
This study does not alter the rotation, phase or OMP implementations.
"""
import sys,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rotation_transfer as A, phase_run as B
from phase_run import np, P, f, deep, fem, digest,dump,read
SEEDS=[765013,765023,765037,765047,765059]
CONFIG={'flower':[(3.,.65,100.),(6.,.4,5.),(.4,.4,20.)],
        'phase':[(4.,.65,100.),(6.,.5,10.),(1.5,.25,20.)]}
def design(base):
    assert not set(SEEDS)&set(A.SEEDS+B.SEEDS+B.DEV)
    src=B.source()
    for path in (Path(__file__),Path(A.__file__),Path(A.verify.__file__)):
        src[path.name]=digest(path)
    config={}
    for k,d in zip(CONFIG,('rotateDev19','phase19dev')):
        dev=read(base/d/'export'/'manifest.json')
        assert dev['status']=='complete' and all(src[h]==v for h,v in dev['sha'].items())
        lock=dev['selected']
        for n,c in zip(B.NETS,CONFIG[k]):
            assert tuple(lock[n][i] for i in ('tuned_r','sigma','kappa'))==c
        config[k]=lock
    tasks=[dict(id=f'{p}_{s}_{n}_{int(100*a)}',problem=p,seed=s,net=n,alpha=a,arm='all',
                order=['fixed','sfr'] if (j+i+u)%2==0 else ['sfr','fixed'])
           for p in CONFIG for j,s in enumerate(SEEDS) for i,n in enumerate(B.NETS) for u,a in enumerate(B.ALPHAS)]
    return src,config,tasks
def options(t,config):
    k=t['problem'];choice=config[k]
    o=A.config(t,choice) if k=='flower' else B.cfg(t,choice)
    o.r=o.tuned_r
    assert o.width==180 and o.test==4096 and o.n==1600 and o.steps//25==o.gap
    return o
def preflight(config):
    deep.validate_source()
    checks={}
    for p in CONFIG:
        for n in B.NETS:
            for a in B.ALPHAS:
                t=dict(problem=p,seed=B.DEV[0],net=n,alpha=a,arm='all')
                o=options(t,config)
                f.basis,f.draw=(deep.basis,deep.draw) if p=='flower' and n=='ms' else A.original
                checks[f'{p}_{n}_{a}']=f.validate(o) if p=='flower' else P.preflight(o)
    f.basis,f.draw=A.original
    return checks
def trial(t,config,refs,root):
    o=options(t,config)
    flower=t['problem']=='flower'
    f.basis,f.draw=(deep.basis,deep.draw) if flower and o.net=='ms' else A.original
    if flower:
        z=f.points(o.n,80957,o);w=f.points(o.test,4514,o)
    else:
        z=fem.testpoints(o.n,o.alpha,80957);w=refs[o.alpha]['test']
    assert not np.intersect1d(z,w).size
    rec=dict(id=t['id'],args=vars(o),problem=t['problem'])
    data={};params={};brief={};initial=None
    for m in t['order']:
        try:
            if flower:
                q,v,truth=A.solve(o,m,False)
                assert max(abs(v['pred']).ravel())<5.
                assert max(abs(truth[0]-f.initial(w,o)))<5e-14
            else:
                ref=refs[o.alpha]
                v=P.solve(o,m,z,w)
                q=B.metrics(v,o,ref,m)
                truth=ref['reference']
                q.update(energy=v['energy'],events=v['events'],positive=(v['pred']>0).mean(1).tolist())
            assert truth.shape==v['pred'].shape==(101,o.test)
            assert len(v['loss'])==o.steps+1 and len(v['saved'])==4
            assert np.array_equal(v['saved'][0][0],P.draw(o))
            v0=(*v['saved'][0],v['pred'][0])
            if initial is None:initial=v0
            else:assert all(np.array_equal(a,b) for a,b in zip(v0,initial))
            last=-o.gap
            for e in v['events']:
                assert m=='sfr' and e['step']-last>=o.gap and e['step']>0 and e['pre']>o.tau
                assert e['ratio']<=o.kappa*(1+1e-9) and 0<e['p']<=o.width
                assert v['loss'][e['step']]==e['post']
                last=e['step']
            q['error_energy']=np.sum((v['pred']-truth)**2,axis=1).tolist()
            rec['reference_energy']=np.sum(truth**2,axis=1).tolist()
            for k in ('pred','loss','norms'):data[m+'_'+k]=v[k]
            for j,(p,c) in enumerate(v['saved']):
                params[m+'_p'+str(j)]=p;params[m+'_c'+str(j)]=c
        except (FloatingPointError,np.linalg.LinAlgError) as err:
            q=dict(status='failed',message=repr(err))
        rec[m]=q
        brief[m]={k:q[k] for k in ('est','status','seconds','message','updates') if k in q}
    p=root/(t['id']+'.npz')
    np.savez(p,z=z,w=w,**data)
    rec['raw_sha']=digest(p)
    p=root/'export'/p.name
    np.savez_compressed(p,**params)
    rec['params_sha']=digest(p)
    dump(p.with_suffix('.json'),rec)
    return brief
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=Path('shared19'))
    a=ap.parse_args()
    src,config,plan=design(Path('.'))
    refs=B.prep_ref(Path('fem19'),False)
    checks=preflight(config)
    exp=a.out/'export'
    exp.mkdir(exist_ok=True,parents=True)
    path=exp/'manifest.json'
    header=dict(sha=src,config=config,plan=plan,ref={str(k):r['sha'] for k,r in refs.items()})
    if path.exists():
        man=read(path);assert all(man[k]==v for k,v in header.items()) and man['status']!='complete'
    else:
        man=dict(**header,preflight=checks,rows=[],status='running')
        dump(path,man)
    streak=0
    for t in plan[len(man['rows']):]:
        if Path('STOP').exists() or (a.out/'STOP').exists():raise InterruptedError()
        tic=time.perf_counter()
        row=trial(t,config,refs,a.out)
        man['rows'].append(row);dump(path,man)
        print(t['id'],*(q.get('est',q.get('message')) for q in (row['fixed'],row['sfr'])),flush=True)
        streak=streak+1 if any(r['status']!='ok' for r in row.values()) else 0
        if streak>=2 or time.perf_counter()-tic>240:raise RuntimeError('inspect shared-scale cases')
    man.update(status='complete',export_sha={p.name:digest(p) for p in exp.iterdir() if p!=path})
    dump(path,man)
if __name__=='__main__':
    with f.threadpool_limits(limits=1):main()
