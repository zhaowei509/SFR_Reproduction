"""Independent check prompted by network transfer on the rotation problem.
Give Fixed and SFR seven development settings each. Freeze one choice of
each per network across both domains. Never pool these new seeds with A.
"""
from pathlib import Path
import sys,time,json,argparse,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase_run as pr
from phase_run import np,deep,f,fem,digest,dump,batch
import verify
SEEDS=[735907,735913,735929,735937,735947]
# Test whether retaining a longer OMP prefix helps when the initial transfer
# measurement selected particularly few columns (Gaussian). No change to SFR.
POLICIES=[(.40,5.),(.65,5.),(.40,10.),(.65,10.),(.4,20.),(.65,20.),(.65,100.)]
original=(f.basis,f.draw)
def config(t,selected):
    o=pr.P.options(t['seed'],t['alpha'],t['net'],steps=300,gap=12,rate=1.7,omega=np.pi/2)
    if selected:
        for k in ['tuned_r','sigma','kappa']:setattr(o,k,selected[o.net][k])
    elif t['arm']=='fixed':o.r=pr.SCALES[t['index']]
    else:o.sigma,o.kappa=POLICIES[t['index']]
    return o
def solve(o,m,dev):
    z=f.points(o.n,80957,o);test=f.points(o.test,4514,o)
    start=time.perf_counter()
    B=f.Basis(z,test,f.draw(o,o.tuned_r if m=='tuned' else o.r),o)
    first=B.fit(f.initial(z,o))
    q=f.solve(m,z,test,o,B,first,time.perf_counter()-start)
    truth=verify.reference(test[None,:],np.arange(101)[:,None]/100.,vars(o))
    v=f.metrics(q['pred'],truth)
    assert abs(fem.err(q['pred'],truth)['est']-v['est'])<5e-14
    v.update(status='ok',updates=len(q['events']),seconds=q['seconds'],
        mean_p=float(np.mean([e['p'] for e in q['events']])) if q['events'] else 0.)
    if not dev:
        b=fem.boundary(o.alpha)
        v.update(events=q['events'],boundary_max=max(float(max(abs(f.basis(b,p,o)[0]@c))) for p,c in q['saved']))
        assert v['boundary_max']<1e-8
    return v,q,truth
def run(t,dev,selected,root):
    o=config(t,selected)
    f.basis,f.draw=(deep.basis,deep.draw) if o.net=='ms' else original
    row=dict(args=vars(o),status='ok')
    data=dict(id=t.get('id'),problem='flower',summary=row)
    raw={};params={}
    for m in [t['arm']] if dev else ['fixed','sfr','tuned']:
        try:
            v,q,y=solve(o,m,dev)
        except (FloatingPointError,np.linalg.LinAlgError) as e:
            if dev:return dict(status='failed',message=repr(e))
            row[m]=dict(status='failed',message=repr(e));row['status']='incomplete'
            continue
        if dev:return v
        row[m]=v
        if m=='sfr':assert np.array_equal(raw['fixed_pred'][0],q['pred'][0])
        data[m+'_energy']=np.sum((q['pred']-y)**2,axis=1).tolist()
        data['reference_energy']=np.sum(y**2,axis=1).tolist()
        for k in ('pred','loss','norms'):raw[m+'_'+k]=q[k]
        if o.seed==SEEDS[0]:
            for j,(p,c) in enumerate(q['saved']):
                params[m+'_p'+str(j)]=p;params[m+'_c'+str(j)]=c
    p=root/(t['id']+'.npz')
    np.savez(p,**params,**raw)
    data['raw_sha']=digest(p)
    if params:
        p=root/'export'/p.name
        np.savez_compressed(p,**params)
        data['params_sha']=digest(p)
    dump(root/'export'/(t['id']+'.json'),data)
    return {m:{k:v for k,v in row[m].items() if k in ('est','status','message')} for m in ['fixed','sfr','tuned']}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--development',action='store_true')
    ap.add_argument('--dev',type=Path,default=Path('rotateDev19'))
    a=ap.parse_args()
    dest=a.out;exp=dest/'export'
    exp.mkdir(exist_ok=True,parents=True)
    dev=a.development
    src=pr.source()
    src[Path(__file__).name]=digest(Path(__file__))
    src['verify.py']=digest(Path(verify.__file__))
    if dev:tasks=pr.devplan();selected=None
    else:
        hist=pr.read(a.dev/'export'/'manifest.json')
        assert hist['status']=='complete' and hist['sha']==src
        selected=hist['selected']
        tasks=[dict(id=f"flower_{'star' if al else 'disk'}_{n}_{s}",seed=s,net=n,alpha=al,arm='all') for n in pr.NETS for s in SEEDS for al in pr.ALPHAS]
    checks={}
    for n in pr.NETS:
        f.basis,f.draw=(deep.basis,deep.draw) if n=='ms' else original
        for al in pr.ALPHAS:
            checks[n+str(al)]=f.validate(config(dict(arm='sfr',seed=pr.DEV[0],net=n,alpha=al,index=0),selected))
    fn=exp/'manifest.json'
    man=dict(status='running',preflight=checks,sha=src,plan=tasks,scales=pr.SCALES,policies=POLICIES,
             selected=selected,rows=[])
    if fn.exists():
        old=pr.read(fn);assert old['sha']==src and old['plan']==tasks and old['status']!='complete'
        man['rows']=old['rows']
    dump(fn,man)
    streak=0
    for i in range(len(man['rows']),len(tasks)):
        if Path('STOP').exists() or (dest/'STOP').exists():raise InterruptedError()
        t=tasks[i]
        result=run(t,dev,selected,dest)
        man['rows'].append(result);dump(fn,man)
        bad=result['status']=='failed' if dev else any(r['status']=='failed' for r in result.values())
        streak=streak+1 if bad else 0
        if streak>=2:raise ValueError('repeated instability')
        if i%7==0 or bad or not dev:print(i+1,t,result if (bad or not dev) else result['est'],flush=True)
    if dev:
        pr.POLICIES=POLICIES
        man['selected']=pr.best(tasks,man['rows'])
        print('selected',man['selected'],flush=True)
    man.update(status='complete',export_sha={p.name:digest(p) for p in exp.iterdir() if p!=fn})
    dump(fn,man)
if __name__=='__main__':
    with f.threadpool_limits(limits=1):main()
