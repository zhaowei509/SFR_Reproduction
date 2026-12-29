"""Development, time-step checks and locked trials for physical Allen-Cahn."""
from pathlib import Path
import argparse,time,sys,json,math,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase as P
from phase import np,deep,fem,f,dump,digest
from deep import batch
NETS=['tanh','gaussian','ms']
DEV=[20261219,20261220]
SEEDS=batch.SEEDS
SCALES=[.4,1.,1.5,2.,3.,4.,6.]
POLICIES=[(.25,100.),(.40,100.),(.65,100.),(.25,20.),(.40,20.),(.65,20.),(.50,10.)]
ALPHAS=[0.,.55]
def source():
    return {Path(m.__file__).name:digest(Path(m.__file__)) for m in (sys.modules[__name__],P,deep,fem,f,batch)}
def read(path):return json.loads(path.read_text())
def devplan():
    return [dict(seed=s,alpha=a,net=n,arm=m,index=j) for s in DEV for a in ALPHAS for n in NETS for j in range(len(SCALES)) for m in ('fixed','sfr')]
def best(tasks,out):
    locked={}
    for n in NETS:
        outn=locked[n]={}
        for m in ['fixed','sfr']:
            scores=[]
            for j in range(len(SCALES)):
                rows=[out[i] for i,t in enumerate(tasks) if t['arm']==m and t['net']==n and t['index']==j]
                assert len(rows)==len(ALPHAS)*len(DEV)
                if any('failed'==r['status'] for r in rows):continue
                est=statistics.geometric_mean(r['est'] for r in rows)
                scores.append((est,j))
            score,j=min(scores)
            outn[m+'_score']=score
            if m=='fixed':outn['tuned_r']=SCALES[j]
            else:
                outn['sigma'],outn['kappa']=POLICIES[j]
                cnt=[out[i]['mean_p'] for i,t in enumerate(tasks) if t['net']==n and t['arm']==m and t['index']==j and t['alpha']==.55]
                outn['K']=max(1,int(round(statistics.mean(cnt))))
    return locked
def cfg(t,locked):
    o=P.options(t['seed'],t['alpha'],t['net'])
    if locked is None:
        if t['arm']=='fixed':o.r=SCALES[t['index']]
        else:o.sigma,o.kappa=POLICIES[t['index']]
    else:
        c=locked[o.net]
        o.tuned_r=c['tuned_r'];o.sigma=c['sigma'];o.kappa=c['kappa']
    if t.get('steps'):
        o.steps=t['steps'];o.gap=o.steps//25
    return o
def prep_ref(refdir,dev):
    refs={}
    for a in ALPHAS:
        k,N=(40,600) if dev else (64,1200)
        path=refdir/f"a{int(100*a)}_k{k}_n{N}.npz"
        with np.load(path) as g:
            info=json.loads(str(g['info']))
            assert info['sha']==digest(Path(fem.__file__))
            assert info['alpha']==a and info['eps']==fem.EPS and info['T']==fem.T
            assert np.array_equal(g['test'],fem.testpoints(4096,a))
            assert np.max(abs(g['reference'][0]-fem.initial(g['test'])))<1e-14
            refs[a]={'sha':digest(path),'file':path.name,**{k:g[k] for k in ('test','reference','energy','axis','mask','snaps')}}
    return refs
def verify(v,o,method):
    assert len(v['loss'])==o.steps+1 and v['pred'].shape==(101,o.test) and len(v['saved'])==4
    assert np.array_equal(v['saved'][0][0],P.draw(o,o.tuned_r if method=='tuned' else o.r))
    events=v['events']
    if method!='sfr':
        assert not events and np.array_equal(v['saved'][0][0],v['saved'][-1][0])
    else:
        ev={e['step']:e for e in events}
        last=-o.gap
        for i,mse in enumerate(v['loss']):
            if i in ev:
                e=ev[i]
                assert i>0 and i-last>=o.gap and e['pre']>o.tau and mse==e['post']
                if e['ratio'] is not None:assert e['ratio']<=o.kappa*(1+1e-9)
                last=i
            elif i and i-last>=o.gap:assert mse<=o.tau
    return float(abs(P.fields(v,o,fem.boundary(o.alpha))).max())
def metrics(v,o,r,m):
    pred=v['pred'];ref=r['reference']
    q=f.metrics(pred,ref)
    independent=fem.err(pred,ref)
    assert abs(q['est']-independent['est'])<1e-13
    b=verify(v,o,m)
    assert b<1e-8
    q.update(status='ok',boundary_max=b,seconds=v['seconds'],updates=len(v['events']),
          mean_p=float(np.mean([e['p'] for e in v['events']])) if v['events'] else 0.,
          max_coeff=max(v['norms']),peak_value=float(abs(pred).max()))
    return q
def do_trial(t,locked,r,target,dev=False,save_fields=False):
    o=cfg(t,locked)
    test=r['test']
    z=fem.testpoints(o.n,o.alpha,80957)
    assert not np.intersect1d(z,test).size
    n=t['net'];arm=t['arm']
    key=t.get('id','development')
    if arm=='abl':methods=['omp','coef','random','sfr']
    elif arm=='all':methods=['fixed','sfr','tuned']
    else:methods=[arm]
    rec=dict(id=key,problem='phase',args=vars(o),ref=r['sha'],status='ok')
    raw={}; params={};aux={}
    for i,m in enumerate(methods):
        how=m if m in ['fixed','tuned'] else 'sfr'
        rule=m if m in ['omp','coef','random'] else 'sfr'
        try:
            v=P.solve(o,how,z,test,diag=not dev,trial=rule,K=locked[n]['K'] if locked else None)
        except (FloatingPointError,np.linalg.LinAlgError) as e:
            if dev:return dict(status='failed',message=repr(e))
            rec[m]=dict(status='failed',message=repr(e));rec['status']='incomplete'
            continue
        q=metrics(v,o,r,how)
        if dev:return q
        q.update(events=v['events'],energy=v['energy'],positive_fraction=np.mean(v['pred']>0,axis=1).tolist(),
                 error_energy=np.sum((v['pred']-r['reference'])**2,axis=1).tolist())
        rec[m]=q
        for k in ['pred','loss','norms']:raw[m+'_'+k]=v[k]
        if m!='tuned':
            if 'initial' not in aux:aux['initial']=v['pred'][0]
            else:assert np.array_equal(aux['initial'],v['pred'][0])
        for j,(p,c) in enumerate(v['saved']):
            params[m+'_p'+str(j)]=p;params[m+'_c'+str(j)]=c
        if save_fields:
            zgrid=(r['axis'][None,:]+1j*r['axis'][:,None])[r['mask']]
            snap=P.fields(v,o,zgrid)
            aux[m+'_snaps']=snap
            q['snapshot_errors']=(np.linalg.norm(snap-r['snaps'],axis=1)/np.linalg.norm(r['snaps'],axis=1)).tolist()
    d=target/key
    d.mkdir(exist_ok=True)
    np.savez(d/'raw.npz',train=z,test=test,**raw,**params,**aux)
    rec['raw_sha']=digest(d/'raw.npz')
    exp=target/'export'
    # Store parameters for all four snapshots, so each RMS map can be regenerated locally.
    out=exp/(key+'.npz')
    np.savez_compressed(out,**params)
    rec['params_sha']=digest(out)
    dump(exp/(key+'.json'),rec)
    return {m:rec[m] for m in methods}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--ref',type=Path,default=Path('fem19'))
    ap.add_argument('--dev',type=Path,default=Path('phase19dev'))
    ap.add_argument('--mode',choices=['development','refine','validation','ablation'],required=True)
    args=ap.parse_args()
    dev=args.mode=='development'
    deep.validate_source()
    checks={f'{a}_{n}':P.preflight(P.options(DEV[0],a,n)) for a in ALPHAS for n in NETS}
    refs=prep_ref(args.ref,dev)
    if dev:
        tasks=devplan();locked=None
    else:
        design=read(args.dev/'export'/'manifest.json')
        assert design['status']=='complete' and design['sha']==source()
        locked=design['selected']
        if args.mode=='refine':
            tasks=[dict(id=f"refine_{n}_{a}_{N}",seed=DEV[0],net=n,alpha=a,arm='all',steps=N) for n in NETS for a in ALPHAS for N in (1200,2400)]
        elif args.mode=='validation':
            tasks=[dict(id=f"phase_{'disk' if not a else 'star'}_{n}_{s}",net=n,seed=s,alpha=a,arm='all') for n in NETS for s in SEEDS for a in ALPHAS]
        else:
            tasks=[dict(id=f"abl_star_tanh_{s}",net='tanh',seed=s,alpha=.55,arm='abl') for s in (716011,716017,716023,716041,716063)]
    out=args.out;exp=out/'export';exp.mkdir(parents=True,exist_ok=True)
    path=exp/'manifest.json'
    plan=dict(sha=source(),mode=args.mode,plan=tasks,dev_seeds=DEV,scales=SCALES,policies=[list(v) for v in POLICIES],
              reference={str(a):refs[a]['sha'] for a in ALPHAS},locked=locked,default=vars(P.options(DEV[0],.55,'tanh')))
    if path.exists():
        man=read(path)
        assert all(man[k]==v for k,v in plan.items()) and man['status']!='complete'
    else:
        man={**plan,'preflight':checks,'status':'running','rows':[]}
        dump(path,man)
    streak=0
    for i in range(len(man['rows']),len(tasks)):
        if (out/'STOP').exists() or Path('STOP').exists():raise InterruptedError()
        t=tasks[i];tic=time.perf_counter()
        row=do_trial(t,locked,refs[t['alpha']],out,dev,save_fields=args.mode=='validation' and t['net']=='tanh')
        if not dev:row={k:{c:v[c] for c in ('est','updates','status','seconds','message') if c in v} for k,v in row.items()}
        man['rows'].append(row)
        dump(path,man)
        bad=row['status']!='ok' if dev else any(q['status']!='ok' for q in row.values())
        streak=streak+1 if bad else 0
        if not dev or i%7==0 or bad:print(i+1,t,round(time.perf_counter()-tic,2),row if not dev or bad else row['est'],flush=True)
        if streak>=2 or time.perf_counter()-tic>240:raise RuntimeError('check repeated instability or unexpected duration')
    if dev:
        man['selected']=best(tasks,man['rows'])
        print('selected',man['selected'],flush=True)
    man.update(status='complete',export_sha={p.name:digest(p) for p in exp.iterdir() if p!=path})
    dump(path,man)
if __name__=='__main__':
    with f.threadpool_limits(limits=1):main()
