"""Burgers trajectories with a shared stopping criterion. Only selection and fresh
completion change. The native time, trigger, local draws and refit are left intact."""
from study import *
from types import SimpleNamespace
import sdtm_run as D, residual_omp as O, reference, sdtm_omp, sdtm_check
from sdtm_run import torch,layers
SEEDS=[365110,134828,988312,226657,347090]
def params(t):
    return D.parameters(t['id'],seed=t['seed'],width=500,gap=20,K=500,keep=1,
                        sigma=.06,backend='relative9999',tau=1.e-21)
def integrate(p,key,raw,smoke=False):
    log=[]
    original=D.setup
    def setup(*a,**kwargs):
        tr=original(*a,**kwargs)
        if key=='native':return O.enable(tr,p,[])
        ev=tr.feature_evolver
        assert ev.parent_temperature==1 and ev.local_ratio==1 and ev.elite_keep_ratio==1
        @torch.no_grad()
        def choose(dictionary,target,n_nonzero,tol=None,normalize_columns=True,initial_support=None):
            mode,Q,R=tr.linear_solver._factor
            m=R.shape[1]-1
            assert mode=='qr' and n_nonzero==m+1 and normalize_columns and initial_support==[m]
            tic=time.perf_counter()
            y=Q.T@target
            j0=float((target-Q@y).square().sum())
            co=ev.dense.detach().cpu().numpy() if key=='coef' else None
            ids,L=select(R.cpu().numpy(),y[:,0].cpu().numpy(),j0,key,co,p['seed'],tr.t)
            log.append(L)
            ev.selector_seconds+=time.perf_counter()-tic
            return SimpleNamespace(support=[m]+ids,residual_norm=None)
        @torch.no_grad()
        def fresh(hidden_layer,elite_indices,elite_scores,current_loss=None):
            w,b=hidden_layer.weight,hidden_layer.bias
            m=len(w);n=len(elite_indices)
            assert elite_indices==log[-1]['ids'] and n<=m
            g=torch.Generator(device=w.device)
            g.manual_seed(int(np.random.SeedSequence([p['seed'],22,tr.t]).generate_state(1)[0]))
            neww=torch.empty_like(w);newb=torch.empty_like(b)
            neww[:n]=w[elite_indices];newb[:n]=b[elite_indices]
            neww[n:].uniform_(-p['r'],p['r'],generator=g)
            newb[n:].normal_(generator=g)
            return neww,newb,dict(exact_keep=n,local=0,shock=0,**{'global':m-n})
        ev.omp_solver=choose
        if key=='fresh':ev._mixed_evolve_hidden_layer=fresh
        return tr
    try:
        D.setup=setup
        v=D.run(raw,p,device='cuda',steps=7 if smoke else None,limit=1500)
    finally:D.setup=original
    return v,log
def verify(p,r,log):
    assert len(r['events'])==len(log)==r['updates']
    last=-p['gap']
    for e,l in zip(r['events'],log):
        assert e[0]==l['step'] and e[3]==l['p'] and e[1]>p['tau'] and e[0]-last>=p['gap']
        last=e[0]
def check(raw):
    info=dict(solver=D.P.verify_solver(),device=torch.cuda.get_device_name(),torch=str(torch.__version__),
              prefix=precheck(O.prefix),reference=reference.audit_truth())
    sdtm_check.here=raw
    info['smoke']=sdtm_check.check('cuda',brief=True)
    p=dict(params(dict(id='short',seed=SEEDS[0])),width=100,K=100,n=513,gap=3,tau=0.)
    (_,ctrl,_),_=integrate(p,'native',raw,True)
    for key in RULES:
        (r,v,tr),log=integrate(p,key,raw,True)
        verify(p,r,log)
        assert [l['step'] for l in log]==[1,4,7]
        if key=='sfr':
            for k in v:np.testing.assert_array_equal(v[k],ctrl[k])
        x=tr.X
        a,b,c,d=reversed(tr.models)
        h=10*a-20*b+15*c-4*d
        F=.01/math.pi*h[:,2:3]-h[:,0:1]*h[:,1:2]
        target=(214*a[:,:1]-234*b[:,:1]+122*c[:,:1]-25*d[:,:1]+12/p['steps']*F)/77
        dif=float(abs(tr.target-target).max())
        assert dif<1.e-11
        info[key]=dict(bdf=dif,p=[e['p'] for e in log])
        np.testing.assert_allclose(v['u'][0],-np.sin(np.pi*(-1+(np.arange(4096)+.5)/2048)),atol=2.e-7,rtol=0.)
    return info
def runner(t,raw):
    p=params(t)
    r,log=integrate(p,t['rule'],raw)
    r.update(seconds=r['wall'],prefixes=log)
    verify(p,r,log)
    if log:r.update(summarize(log,p['width']))
    if r['status']=='completed':
        assert r['step']==p['steps'] and r['solver']['solves']==p['steps']+1+len(log)
        r.update(est=r['metrics']['est'],final=r['metrics']['final'])
        with np.load(raw/(t['id']+'.npz')) as d:
            pred=d['u']
            true=reference.truth('burgers',4096)
            r.update(error2=np.sum((pred-true)**2,axis=1),den2=np.sum(true**2,axis=1))
        if t['rule']=='sfr':
            base=CROSS/'ranking'/('RankB_'+str(t['seed'])+'_omp.json')
            if base.exists():
                b=read(base)
                r['archived']=dict(est=b['metrics']['est'],equal_events=b['events']==r['events'],
                                   equal_raw=b['raw_sha']==r['raw_sha'])
    return r
def main(key):
    out,raw=folder(key)
    checks=check(raw)
    print('preflight passed',checks,flush=True)
    if key=='check':return
    assert key=='burg_equal'
    plan=[dict(id=f'{m}_{s}',seed=s,rule=m) for s,m in blocks(SEEDS)]
    campaign(key,[m.__file__ for m in (D,O,reference,sdtm_omp,sdtm_check)]+[Path(__file__).resolve()],plan,checks,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
