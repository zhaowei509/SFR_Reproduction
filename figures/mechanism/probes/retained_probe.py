"""Measure the retained loss of three orderings at the same provisional fits.
Run separately from every timing study. Uses the SDTM state and the reduced QR factor.
"""
import sys,os,json,math,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sdtm_run as D
from sdtm_run import threadpool_limits,torch,np,layers,here
import native_results as IO
base_setup=D.setup

def projected_loss(R,y,order,counts):
    # The component of b perpendicular to Q cancels in J(S)-J(full).
    m=len(y)-1
    assert R.shape==(m+1,m+1) and len(set(order))==len(order)
    q,_=np.linalg.qr(R[:,[m]+list(order)],mode='reduced')
    proj=q.T@y
    vals=[]
    for k in counts:
        diff=y-q[:,:k+1]@proj[:k+1]
        vals.append(float(diff@diff))
    return vals

def instrument(tr,p,events):
    ev=tr.feature_evolver
    run_omp=ev.omp_solver
    advance=tr.maybe_refresh_features
    m=p['width']
    def penalty():
        out=layers(tr.model)[1]
        return 1.e-20*float(out.weight.detach().square().sum()+out.bias.detach().square().sum())

    @torch.no_grad()
    def capture(dictionary,target,n_nonzero,**opts):
        ans=run_omp(dictionary,target,n_nonzero,**opts)
        kind,Q,R=tr.linear_solver._factor
        assert kind=='qr' and ans.support[0]==m
        ids=ans.support[1:]
        K=len(ids)
        w=ev.dense
        kept=round(K*p['keep'])
        counts=sorted({0,round(kept/8),round(kept/4),round(kept/2),round(3*kept/4),kept,K})
        assert 0<kept<=K
        coef=torch.argsort(w.abs(),descending=True,stable=True)[:K].cpu().tolist()
        rng=torch.Generator(device=dictionary.device)
        rng.manual_seed(p['seed']+700001+tr.t)
        rnd=torch.randperm(m,device=dictionary.device,generator=rng)[:K].cpu().tolist()
        y=(Q.T@target)[:,0]
        arr=R.cpu().numpy()
        rhs=y.cpu().numpy()
        gains={k:projected_loss(arr,rhs,s,counts) for k,s in [('omp',ids),('coef',coef),('random',rnd)]}
        # The objective on the full dictionary uses the orthogonal complement.
        test=target[:,0]-Q@y
        item=dict(step=tr.t,K=K,kept=kept,counts=counts,gains=gains,
                  penalty_pre=penalty(),J_qr=float(test@test))
        events.append(item)
        return ans

    def update(*args,**kw):
        before=len(events)
        out=advance(*args,**kw)
        if len(events)>before:
            a=events[-1]
            assert len(events)==before+1 and out['step']==a['step'] and out['elite_count']==a['K']
            a['penalty_post']=penalty()
            a['loss_pre']=out['pre_refresh_loss']
            a['loss_post']=out['post_refresh_loss']
            a['J_pre']=a['penalty_pre']+p['n']*a['loss_pre']
            a['J_post']=a['penalty_post']+p['n']*a['loss_post']
        return out
    ev.omp_solver=capture
    tr.maybe_refresh_features=update
    return tr

def repeat(d,p,device,steps=None):
    assert p['arm']=='omp' and p['backend']=='reduced'
    events=[]
    def setup(*args,**kw):
        return instrument(base_setup(*args,**kw),p,events)
    old=D.setup
    D.setup=setup
    try:
        val=D.run(d,p,device,limit=1350,steps=steps)
    finally:D.setup=old
    row=val[0] if steps else val
    assert row['status']=='completed' and row['updates']==len(events)
    return events,val

def check(device):
    rng=np.random.default_rng(14563)
    A=rng.normal(size=(57,27));b=rng.normal(size=57)
    Q,R=np.linalg.qr(A,mode='reduced');y=Q.T@b
    order=rng.permutation(26).tolist()
    inds=[0,3,8,22,26]
    vals=projected_loss(R,y,order,inds)
    def obj(M):
        r=M@np.linalg.lstsq(M,b,rcond=None)[0]-b
        return float(r@r)
    actual=[obj(A[:,[26]+order[:k]])-obj(A) for k in inds]
    np.testing.assert_allclose(vals,actual,atol=2.e-12,rtol=2.e-12)
    d=here/'short_retain'
    d.mkdir(exist_ok=True)
    p=D.parameters('retain_test',n=513,width=64,K=23,tau=0.,gap=3,seed=510)
    rec,tests=repeat(d,p,device,steps=6)
    _,u,_=tests
    _,v,_=D.run(d,p,device,steps=6)
    assert [e['step']for e in rec]==[1,4]
    for key in ('loss','u','states'):np.testing.assert_array_equal(u[key],v[key])
    for a in rec:
        for k,s in a['gains'].items():
            assert np.all(np.diff(s)<=1.e-18)
        np.testing.assert_allclose(a['J_qr'],a['J_pre'],rtol=.001,atol=1.e-19)
    print(json.dumps(dict(checks=len(rec),matched=True,test_QR=max(abs(np.subtract(actual,vals))))))

def probe(study,ids,device='cuda'):
    assert study.isidentifier()
    spec=IO.load(here/(study+'.json'))
    assert all(D.sha(here/k)==v for k,v in spec['source'].items())
    dest=here/(study+'_retained')
    dest.mkdir(exist_ok=True)
    rows=[]
    for name in ids:
        if (here/'STOP').exists() or (dest/'STOP').exists():raise InterruptedError()
        (item,)=[i for i in spec['cases']if i['id']==name]
        p=D.parameters(name,**item['config'])
        prev=here/study/(name+'.json')
        stem=dest/(name+'.json')
        if stem.exists():
            rows.append(IO.load(stem));continue
        events,row=repeat(dest,p,device)
        result=dict(study=study,case=name,source=IO.sha(Path(__file__)),plan=IO.sha(here/(study+'.json')),
                    raw_sha=row['raw_sha'],est=row['metrics']['est'],measurements=events)
        if prev.exists():
            ref=IO.load(prev)
            assert ref['config']==p
            result['same_sha']=ref['raw_sha']==row['raw_sha']
            result['max_error_delta']=float(np.max(abs(np.array(row['metrics']['errors'])-np.array(ref['metrics']['errors']))))
        D.save(stem,result)
        rows.append(result)
        print(study,name,row['updates'],result.get('same_sha'),result.get('max_error_delta'),flush=True)
    return rows

if __name__=='__main__':
    with threadpool_limits(limits=1):
        args=sys.argv[1:]
        if args[0]=='check':check(args[1])
        else:
            cpu='--cpu' in args
            if cpu:args.remove('--cpu')
            probe(args[0],args[1:],'cpu' if cpu else 'cuda')
