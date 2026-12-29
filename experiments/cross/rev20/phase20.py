"""Same-tolerance phase separation study and separate time budget comparison."""
from study import *
import phase_run as A
from phase_run import P,fem,f,deep
from scipy.linalg import solve_triangular
SEEDS=[716011,716017,716023,716041,716063]
DEV=[827131,827143]
TEST=[851003,851009,851011,851021,851047]
def options(t):
    return P.options(t['seed'],.55,'tanh',r=t['r'],sigma=.65,kappa=100.,width=t['width'])
def trajectory(t,o,z,x):
    old=P.Basis.select
    renew=f.renew
    fit=P.Basis.fit
    rule=t['rule']
    log=[]
    if rule=='fixed':return P.solve(o,'fixed',z,x),[]
    if rule=='timed':return P.solve(o,'sfr',z,x),[]
    def remember(B,g):
        result=fit(B,g)
        B.dense=result[0][:-1]
        return result
    def choose(B,g,y,o):
        # k is not passed here. The permutation stream is indexed by trigger number.
        j0=np.linalg.norm(np.r_[g,np.zeros(len(y))]-B.Q@y)**2
        ids,L=select(B.R,y,j0,rule,B.dense,o.seed,len(log)+1,o.kappa)
        log.append(L)
        return ids,L['after']
    def generate(par,c,ids,k,o):
        log[-1]['step']=k
        if rule!='fresh':return renew(par,c,ids,k,o)
        rng=np.random.default_rng([o.seed,22,k])
        n=o.width-len(ids)
        fresh=np.column_stack([rng.uniform(-o.r,o.r,(n,2)),rng.normal(size=n)])
        return np.vstack((par[ids],fresh))
    try:
        P.Basis.fit=remember
        P.Basis.select=choose
        f.renew=generate
        v=P.solve(o,'sfr',z,x)
    finally:
        P.Basis.fit=fit
        P.Basis.select=old
        f.renew=renew
    assert all((e['step'],e['p'])==(l['step'],l['p']) for e,l in zip(v['events'],log,strict=True))
    return v,log
def runner(t,raw):
    o=options(t)
    tic=time.perf_counter()
    try:v,log=trajectory(t,o,z,ref['test'])
    except (FloatingPointError,np.linalg.LinAlgError) as err:
        return dict(status='failed',message=repr(err),seconds=time.perf_counter()-tic)
    m='fixed' if t['rule']=='fixed' else 'sfr'
    a=A.metrics(v,o,ref,m)
    if log:a.update(summarize(log,o.width))
    pred=v['pred'];truth=ref['reference']
    frac=np.mean(pred>0,axis=1)
    frac0=np.mean(truth>0,axis=1)
    x=np.sum((pred-truth)**2,axis=1)
    y=np.sum(truth**2,axis=1)
    b=raw/(t['id']+'.npz')
    np.savez(b,pred=pred,loss=np.asarray(v['loss']),norms=v['norms'],par=[s[0] for s in v['saved']],co=[s[1] for s in v['saved']])
    a.update(args=vars(o),events=v['events'],prefixes=log,positive=frac,positive_ref=frac0,area_err=abs(frac[-1]-frac0[-1]),
             error2=x,den2=y,initial_sha=stamp(pred[0]),raw_sha=digest(b),ref=ref['sha'])
    return a
def task(s,rule,w=180,r=1.):
    return dict(id=f'{rule}_{s}_w{w}_r{r:g}',seed=s,rule=rule,width=w,r=r)
def budget(dev):
    assert dev['status']=='complete' and all(x['status']=='ok' for x in dev['runs'])
    tab={(t['seed'],t['width'],t['r'],t['rule']):v for t,v in zip(dev['plan'],dev['runs'],strict=True)}
    def score(w,r,rule='fixed'):
        rows=[tab[s,w,r,rule] for s in DEV]
        return np.mean([np.log(x['est']) for x in rows]),np.mean([x['seconds'] for x in rows])
    target=score(180,4.,'timed')[1]
    winners={w:min((3.,4.,6.),key=lambda r:score(w,r)[0]) for w in (240,320,400)}
    times={w:score(w,r)[1] for w,r in winners.items()}
    low=[w for w in times if times[w]<=target]
    high=[w for w in times if times[w]>target]
    widths=[max(low,key=times.get),min(high,key=times.get)] if low and high else sorted(times,key=lambda w:abs(times[w]-target))[:2]
    arms=[('fixed',180,4.),('timed',180,4.)]+[('fixed',w,winners[w]) for w in sorted(widths)]
    print('dev',target,winners,times,arms,flush=True)
    return [task(s,*arms[(i+j)%4]) for i,s in enumerate(TEST) for j in (0,1,3,2)]
def main(mode):
    global z,ref
    assert not set(DEV+SEEDS)&set(TEST)
    deep.validate_source()
    ref=A.prep_ref(CROSS/'fem19',False)[.55]
    z=fem.testpoints(1600,.55,80957)
    assert not np.intersect1d(z,ref['test']).size
    t=task(SEEDS[0],'sfr')
    o=options(t)
    checks={'independent':P.preflight(o),'prefix':precheck(f.prefix),'fem':ref['sha']}
    # A complete paired replay also warms up both the kernels and the test evaluation.
    v=P.solve(o,'sfr',z,ref['test'])
    u,L=trajectory(t,o,z,ref['test'])
    assert np.array_equal(u['pred'],v['pred']) and u['events']==v['events']
    checks['replay']=A.metrics(u,o,ref,'sfr')
    print('checked',checks,flush=True)
    if mode=='phase_equal':plan=[task(s,r) for s,r in blocks(SEEDS)]
    elif mode=='phase_dev':
        plan=[task(s,'timed',180,4.) for s in DEV]
        for s in DEV:
            for w in ([240,320,400] if s==DEV[0] else [400,320,240]):
                for r in (3.,4.,6.):plan.append(task(s,'fixed',w,r))
            plan.append(dict(task(s,'timed',180,4.),id='timed_after_'+str(s)))
        # One SFR reference per seed for matching, measured after the width sweep.
    elif mode=='phase_budget':plan=budget(read(RESULTS/'phase_dev/manifest.json'))
    elif mode=='check':return
    else:raise ValueError(mode)
    campaign(mode,[m.__file__ for m in (A,P,fem,deep,f)]+[Path(__file__).resolve()],plan,checks,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
