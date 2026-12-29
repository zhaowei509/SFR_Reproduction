"""C and D. The frozen SDTM trainer, FFT-R and SFR are reused verbatim.
Run from cross. 'rough' adds the AC initial condition and evaluation only.
The solver receives no PDE reference data at positive time.
"""
from pathlib import Path
import os,sys,argparse,time,math,json,statistics,gc,hashlib
HOME=Path(__file__).resolve().parent
BASE=HOME.parent
sys.path[:0]=[str(HOME),str(BASE)]
import sdtm_run as D,sdtm_omp as S,residual_omp as O,sdtm_check,rough_ref
from sdtm_run import torch,np,threadpool_limits
from reference import truth
PLAN=json.loads((BASE/'main500.json').read_bytes())
ARMS=('fixed','fft','omp')
DEV=[747041,747053]
TEST=[747061,747073,747083,747097,747109]
COSTDEV=[751027,751039]
COSTTEST=[751061,751073,751081,751099,751103]
GOALS={'burgers':[1e-6,1e-8],'transport':[2e-3,1e-6]}
READ=lambda f:json.loads(Path(f).read_bytes())

def source():
    assert D.sha(BASE/'main500.json')=='312ef6e90525a1069df2e6a070cee25977ab8f2b0b4a184a39ce16360ecf4544'
    assert all(D.sha(BASE/k)==h for k,h in PLAN['source'].items())
    return dict(solver=D.P.verify_solver(),main=D.sha(BASE/'main500.json'),driver=D.sha(Path(__file__)),rough=D.sha(HOME/'rough_ref.py'))
def config(eq,arm,seed,j):
    orig='ac' if eq=='rough' else eq
    template=next(c['config'] for c in PLAN['cases'] if c['config']['problem']==orig and c['config']['arm']==arm)
    p=D.parameters(f"{eq}_{arm}_{seed}_{j}",**dict(template,seed=seed))
    if eq=='rough':
        p.update(steps=10000,gap=100)
        if arm=='fft':p.update(cap=[8,16,32][j],fft_tol=1.e-10)
        if arm=='fixed':p.update(r=[8.,16.,32.,1.][j])
        if arm=='omp':p.update(r=[1.,8.,16.][j])
    elif j==1:
        p.update(width=1000)
        if arm=='fixed':p.update(r=16. if eq=='burgers' else 20.)
        if arm=='fft' and eq=='burgers':p.update(cap=20.,fft_tol=1e-8)
        if arm=='fft' and eq=='transport':p.update(cap=18.,fft_tol=1e-8)
        if arm=='omp':p.update(K=1000)
    return p
def label_case(eq,arm,j):return eq+'_'+arm+'_'+str(j)
def choose(dev,eqs):
    result={}
    for eq in eqs:
        summary={arm:[] for arm in ARMS}
        for arm in ARMS:
            for j in range(3 if eq=='rough' else 2):
                trials=[row for t,row in zip(dev['cases'],dev['rows']) if t['label']==label_case(eq,arm,j)]
                assert len(trials)==2
                if any(row['status']!='completed' for row in trials):continue
                e=[r['metrics']['est'] for r in trials]
                summary[arm].append(dict(index=j,worst=max(e),gm=statistics.geometric_mean(e),seconds=statistics.mean(r['wall'] for r in trials)))
            if not summary[arm]:raise ArithmeticError(('no viable development setting',eq,arm))
            if eq=='rough':
                result[eq,arm]=[dict(index=min(summary[arm],key=lambda r:r['gm'])['index'])]
            else:
                result[eq,arm]=[]
                for tol in GOALS[eq]:
                    good=[r for r in summary[arm] if r['worst']<=tol]
                    win=min(good,key=lambda r:r['seconds']) if good else min(summary[arm],key=lambda r:r['worst'])
                    result[eq,arm].append(dict(goal=tol,index=win['index'],met_dev=bool(good)))
        if eq=='rough':
            sfr_scale=config(eq,'omp',0,result[eq,'omp'][0]['index'])['r']
            idx=[8.,16.,32.,1.].index(sfr_scale)
            if idx!=result[eq,'fixed'][0]['index']:result[eq,'fixed'].append(dict(index=idx,match=True))
    return result
def designs(rough,stage,used,src):
    eqs=['rough'] if rough else ['burgers','transport']
    dev=stage=='dev';smoke=stage=='smoke'
    seeds=(DEV if dev else TEST) if rough else (COSTDEV if dev else COSTTEST)
    if smoke:seeds=[745991]
    selection={}
    if not (dev or smoke):
        hist=READ(used/'export'/'manifest.json')
        assert hist['source']==src and hist['status']=='complete' and hist['stage']=='dev'
        selection=choose(hist,eqs)
    def case(eq,arm,seed,j):
        p=config(eq,arm,seed,j)
        if smoke:p.update(width=72,K=72,gap=3,tau=0.,n=4097)
        return dict(eq=eq,label=label_case(eq,arm,j),index=j,config=p)
    cases=[]
    for i,seed in enumerate(seeds):
        for eq in (eqs[::-1] if i%2 else eqs):
            block=[]
            for arm in ARMS:
                ind=[0] if smoke else list(range(3 if rough else 2)) if dev else sorted(set(r['index'] for r in selection[eq,arm]))
                block.extend(case(eq,arm,seed,j) for j in ind)
            if i%2:block.reverse()
            k=i%len(block)
            cases+=block[k:]+block[:k]
    return cases,{eq+'_'+arm:r for (eq,arm),r in selection.items()}

def ref_rough():
    d=BASE/'refc19'
    info=READ(d/'checks.json')
    assert info['sha']==rough_ref.sha(rough_ref.__file__) and info['data']==D.sha(d/'reference.npz')
    assert max(info['diffs'][k]['maximum'] for k in ['space','time','extrapolated_split'])<1e-9
    with np.load(d/'reference.npz') as handle:g={k:handle[k] for k in handle}
    assert np.allclose(g['t'][:4],np.arange(4)*.0001,rtol=0,atol=2e-15)
    assert np.array_equal(g['x'],-1+2*(np.arange(4096)+.5)/4096)
    assert np.max(abs(g['truth'][0]-g['x']**2*np.cos(np.pi*g['x'])))<3e-15
    return g,info['data']
def summary(v,y):
    assert v.shape==y.shape and np.isfinite(v).all()
    a=np.linalg.norm(v-y,axis=1);b=np.linalg.norm(y,axis=1)
    w=np.ones(len(b));w[[0,-1]]=.5
    r=a/b
    return dict(err_norm=a.tolist(),ref_norm=b.tolist(),est=float(np.sqrt(np.dot(w,a*a)/np.dot(w,b*b))),
        initial=float(r[0]),final=float(r[-1]),peak=float(r.max()),maxabs=float(abs(v-y).max()))
def instrument(g):
    trace={}
    old_setup=D.setup
    def setup(p,d,rec,device='cuda',steps=None):
        tr=old_setup(p,d,rec,device=device,steps=steps)
        assert tr.eq=='ac1d' and abs(tr.nu-1.e-4)<1.e-15
        tr.pde.ic=lambda x:x*x*torch.cos(torch.pi*x)
        trace.clear()
        trace.update(u=[],b=[],dx=[],target=[],index=[])
        old_update=tr.update_model
        @torch.no_grad()
        def update():
            if tr.t<=3:
                trace['index'].append(tr.t)
                v=tr.model(rec.X)
                trace['u'].append(v.detach().cpu().numpy().ravel())
                b=tr.X[[0,-1]]
                trace['b'].append(tr.model(b).detach().cpu().numpy().ravel())
                s=S.hidden(tr.model,b,1)[1]@D.layers(tr.model)[1].weight.T
                trace['dx'].append(s.detach().cpu().numpy().ravel())
                if tr.t==0:
                    true=tr.X.square()*torch.cos(torch.pi*tr.X)
                    assert torch.max(abs(tr.target-true)).item()<1e-13
                    assert abs(tr.X[0].item()+1)<1.e-14 and abs(tr.X[-1].item()-1)<1.e-14
                    trace['initial_err']=float(torch.max(abs(tr.target-true)))
            old_update()
            if tr.t==3:
                d,c,b,a=tr.models
                q=10*a-20*b+15*c-4*d
                rhs=1.e-4*q[:,2]+5*q[:,0]*(1-q[:,0].square())
                check=(214*a[:,0]-234*b[:,0]+122*c[:,0]-25*d[:,0]+12.e-4*rhs)/77
                e=float(abs(tr.next_target[:,0]-check).max())
                assert e<1e-12,e
                trace['bdf']=e
        tr.update_model=update
        return tr
    def score(p,data):
        assert np.allclose(data['states'][:,0],np.linspace(0,1,101),atol=2e-14,rtol=0)
        return summary(data['u'],g['truth'][[0]+list(range(5,105))])
    D.setup=setup
    D.score=score
    return trace
def execute(case,d,smoke,g,trace):
    p=case['config'];name=p['id']
    file=d/(name+'.npz')
    if smoke:
        row,data,tr=D.run(d,p,'cuda',steps=6)
        assert row['step']==6
        if p['arm']=='omp':assert [q[0] for q in row['events']]==[1,4]
    else:
        row=D.run(d,p,'cuda',limit=360.)
        assert D.sha(file)==row['raw_sha']
        data=np.load(file)
    if row['status']=='completed':
        if g is not None:
            assert trace['index']==[0,1,2,3]
            early=np.stack(trace['u'])
            assert np.array_equal(early[0],data['u'][0])
            if smoke:np.testing.assert_allclose(data['u'][:4],early,rtol=0,atol=1e-13)
            a=early-g['truth'][:4];ix=abs(g['x'])>.9
            row['startup_errors']=dict(error=summary(early,g['truth'][:4]),edge_max=abs(a[:,ix]).max(1).tolist(),
                interior_max=abs(a[:,~ix]).max(1).tolist(),value_jump=np.diff(np.stack(trace['b'])).ravel().tolist(),
                derivative_jump=np.diff(np.stack(trace['dx'])).ravel().tolist(),bdf=trace['bdf'],initial_target=trace['initial_err'])
            np.save(d/(name+'_startup.npy'),early,allow_pickle=False)
            y=g['truth'][[0]+list(range(5,105))]
        else:y=truth(case['eq'],4096)
        if not smoke:
            v=data['u']
            q=summary(v,y)
            assert abs(row['metrics']['est']-q['est'])<=max(5e-15,1e-10*q['est'])
            row['metrics']=q
            if g is not None:
                row['late']=summary(v[1:],y[1:])
                row['edge']=summary(v[:,ix],y[:,ix])
                row['inside']=summary(v[:,~ix],y[:,~ix])
            assert row['step']==p['steps']
    D.save(d/(name+'.json'),row)
    return {k:v for k,v in row.items() if k not in ['events','fft_changes']}
def main(args):
    root=BASE/args.out
    dest=root/'export';dest.mkdir(exist_ok=True,parents=True)
    src=source()
    rough=args.problem=='rough';smoke=args.stage=='smoke'
    dev=BASE/(args.problem+'19dev')
    cases,selection=designs(rough,args.stage,dev,src)
    print('design',len(cases),selection,flush=True)
    g=None;trace=None;ref=None
    if rough:
        g,ref=ref_rough()
        trace=instrument(g)
    O.bind()
    path=dest/'manifest.json'
    protocol=dict(problem=args.problem,stage=args.stage,cases=cases,selected=selection,source=src,ref=ref,
                  device=torch.cuda.get_device_name(),torch=str(torch.__version__),goals=GOALS)
    if path.exists():
        man=READ(path)
        assert all(man[k]==v for k,v in protocol.items())
    else:
        man=dict(**protocol,status='running',rows=[],start=time.time())
        D.save(path,man)
    bad=0
    for i in range(len(man['rows']),len(cases)):
        if (root/'STOP').exists() or (BASE/'STOP').exists():raise InterruptedError()
        case=cases[i]
        result=execute(case,root,smoke,g,trace)
        man['rows'].append(result)
        D.save(path,man)
        bad=bad+1 if result['status']!='completed' else 0
        print(i+1,result['id'],result['status'],result.get('metrics',{}).get('est'),round(result['wall'],3),flush=True)
        if bad>=2:raise ArithmeticError('two consecutive failures')
        gc.collect();torch.cuda.empty_cache()
    for c,row in zip(cases,man['rows']):
        assert c['config']==row['config']
        if not smoke:assert D.sha(root/(row['id']+'.npz'))==row['raw_sha']
    man.update(status='complete',end=time.time())
    D.save(path,man)
    D.save(dest/'finished.json',dict(sha=D.sha(path),count=len(cases)))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True)
    ap.add_argument('--problem',required=True,choices=['rough','cost'])
    ap.add_argument('--stage',required=True,choices=['smoke','dev','test'])
    args=ap.parse_args()
    lock=BASE/'in_progress.lock'
    with lock.open('x') as fp:fp.write(str(os.getpid())+' '+args.out)
    try:
        with threadpool_limits(limits=1):main(args)
    finally:lock.unlink()
