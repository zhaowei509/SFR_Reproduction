"""Fixed-budget transfer of SFR to two-dimensional incompressible shear and diffusion."""
from pathlib import Path
import sys,os,time,json,argparse,statistics
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE)]
import solver as S
from solver import f,F,P,np
from batch import dump,digest
DEV=[20261219,20261220]
SEEDS=[755101,755107,755111,755117,755137]
NETS=['tanh','gaussian','ms']
# Both methods search the same seven scales and share the same features at each r.
SCALES=[.1,.2,.35,.5,.7,1.,1.5]
def params(s,n,r,N=600):
    # Lock the same parameters for all activation functions, allow only r to vary.
    return S.params(s,n,r=r,kappa=10.,sigma=.40,steps=N,gap=N//25)
def source():
    return {Path(m.__file__).name:digest(Path(m.__file__)) for m in [sys.modules[__name__],S,F,P,f]}
def load(p):return json.loads(p.read_text())
def select(cases,rows):
    choices={}
    for n in NETS:
        choices[n]={}
        for m in ['fixed','sfr']:
            candidates=[]
            for r in SCALES:
                scores=[d[m] for c,d in zip(cases,rows) if c['net']==n and c['r']==r]
                assert len(scores)==len(DEV)
                if all(a['status']=='ok' for a in scores):
                    candidates.append((statistics.geometric_mean(a['est'] for a in scores),r))
            err,r=min(candidates)
            choices[n][m]=dict(r=r,est=err)
    return choices
def one(case,ref,choice,dest,dev):
    s,n=case['seed'],case['net']
    r=case['r']
    arm={'fixed':r,'sfr':r}
    if not dev and choice[n]['fixed']['r']!=r:arm['tuned']=choice[n]['fixed']['r']
    result={};data={};coords=ref['test']
    table={}
    for m,scale in arm.items():
        o=params(s,n,scale,case['steps'])
        try:
            a=S.solve(o,m,coords)
        except (FloatingPointError,np.linalg.LinAlgError) as e:
            table[m]=dict(status='failed',message=repr(e));result[m]=table[m];continue
        pred=a['pred']
        err=f.metrics(pred,ref['reference'])
        assert abs(err['est']-P.fem.err(pred,ref['reference'])['est'])<1e-13
        if m=='sfr':
            if 'fixed_pred' in data:assert np.array_equal(pred[0],data['fixed_pred'][0])
            t=-o.gap
            for e in a['events']:
                assert e['step']-t>=o.gap and e['ratio']<=o.kappa*(1+1e-8) and e['pre']>o.tau
                t=e['step']
        err.update(status='ok',seconds=a['seconds'],updates=len(a['events']),r=scale,
            p=float(np.mean([e['p'] for e in a['events']])) if a['events'] else 0.,max_mean=float(np.max(abs(pred.mean(1)))),
            variance_error=float(np.max(abs(np.mean(pred*pred,1)-ref['energy']))))
        table[m]=dict(err)
        data[m+'_pred']=pred
        if dev:continue
        data[m+'_loss']=a['loss']
        err.update(error_energy=((pred-ref['reference'])**2).sum(1).tolist(),mean=pred.mean(1).tolist(),
                   variance=np.var(pred,axis=1).tolist(),events=a['events'],args=vars(o))
        result[m]=err
        for j,(par,c) in enumerate(a['saved']):
            data[f'{m}_p{j}']=par;data[f'{m}_c{j}']=c
            if j in [0,3]:
                v=S.direct(coords[:256],par,o)@c
                assert abs(v-pred[0 if j==0 else -1,:256]).max()<max(1e-10,120*abs(c).sum()*np.finfo(float).eps)
    if not dev:
        key=case['id']
        path=dest/(key+'.npz')
        np.savez(path,**data)
        result['raw_sha']=digest(path)
        exp=dest/'export'
        np.savez_compressed(exp/path.name,**{k:v for k,v in data.items() if k[-1].isdigit()})
        result['params_sha']=digest(exp/path.name)
        dump(exp/(key+'.json'),result)
    return table
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['dev','refine','test'],required=True)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--reference',type=Path,default=Path('refe19'))
    ap.add_argument('--dev',type=Path,default=Path('e19dev'))
    a=ap.parse_args()
    P.deep.validate_source()
    design=a.mode=='dev'
    checks={n:S.validate(params(DEV[0],n,.2)) for n in NETS}
    refmeta=load(a.reference/'checks.json')
    assert refmeta['source']==digest(Path(F.__file__)) and refmeta['arrays']==digest(a.reference/'reference.npz')
    assert max(q['change'] for q in refmeta['diagnostics'][-2:])<1e-8
    with np.load(a.reference/'reference.npz') as data:ref={k:data[k] for k in data.files}
    if design:
        cases=[dict(id=f"{n}_{s}_{i}",seed=s,net=n,r=r,steps=600) for s in DEV for n in NETS for i,r in enumerate(SCALES)]
        selected=None
    else:
        hist=load(a.dev/'export'/'manifest.json')
        assert hist['source']==source() and hist['status']=='complete'
        selected=hist['selected']
        cases=[dict(id=f"{n}_{s}_{N}",seed=s,net=n,r=selected[n]['sfr']['r'],steps=N)
               for n in NETS for s in (SEEDS if a.mode=='test' else [DEV[0]]) for N in ([600] if a.mode=='test' else [600,1200])]
    out=a.out/'export';out.mkdir(exist_ok=True,parents=True)
    fn=out/'manifest.json'
    plan=dict(source=source(),ref=refmeta['arrays'],cases=cases,mode=a.mode,scales=SCALES,base=vars(params(DEV[0],'tanh',.2)))
    if fn.exists():
        man=load(fn)
        assert all(man[k]==v for k,v in plan.items()) and man['status']!='complete'
    else:
        man=dict(**plan,checks=checks,rows=[],selected=selected,status='running')
        dump(fn,man)
    streak=0
    for i in range(len(man['rows']),len(cases)):
        if Path('STOP').exists() or (a.out/'STOP').exists():raise InterruptedError()
        t=time.perf_counter()
        case=cases[i]
        row=one(case,ref,selected,a.out,design)
        man['rows'].append(row);dump(fn,man)
        print(i+1,case['id'],*(f"{m} {q.get('est','failed')}" for m,q in row.items()),round(time.perf_counter()-t,2),flush=True)
        streak=streak+1 if any(q['status']!='ok' for q in row.values()) else 0
        if streak>=2 or time.perf_counter()-t>300:raise RuntimeError('review paired trial')
    if design:man['selected']=select(cases,man['rows'])
    man.update(status='complete',export_sha={p.name:digest(p) for p in out.iterdir() if p!=fn})
    dump(fn,man)
    print(man['selected'],flush=True)
if __name__=='__main__':
    with f.threadpool_limits(limits=1):main()
