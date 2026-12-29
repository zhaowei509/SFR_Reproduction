"""Conditional SFR resampling on native, frozen SDTM updates. See README.md."""
from pathlib import Path
import sys, os, argparse, json, time
from types import SimpleNamespace
HERE = Path(__file__).resolve().parent
CROSS = HERE.parent
BASE = Path.cwd()  # paired.py changes the working directory when imported
sys.path.insert(0, str(CROSS))
if 'cpu' in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import sdtm_run as D
from sdtm_run import torch, np, layers, threadpool_limits
from src.tools.linear_solve import LeastSquaresSolver
import residual_omp as O

RIDGE = 1.e-20
PHASES = ('first','middle','last')
ARMS = ('weighted','uniform')

def prefix_test(R,y,order,cut):
    """Replay the stopping test for a given ordering with bias always present."""
    m = len(y)-1
    Z = np.empty_like(R, order='F')
    v = y.copy()
    for j,idx in enumerate([m]+list(order)):
        z = R[:,idx].copy()
        if j:
            B = Z[:,:j]
            for _ in range(2):
                z -= B@(B.T@z)
        z /= np.sqrt(z@z)
        Z[:,j] = z
        v -= z*(z@v)
        val = float(v@v)
        if j and (val <= cut or j==m):
            return j,prev,val
        prev = val
    raise ValueError('no accepted prefix')

def trajectory(dest, p, device, smoke):
    """Observe the actual SFR trajectory without altering selection, draws or fitting."""
    original = D.setup
    log, frozen, env = [], [], {}
    def setup(*a, **kw):
        tr = O.enable(original(*a, **kw),p,log)
        ev = tr.feature_evolver
        assert ev.parent_temperature==1 and ev.local_ratio==1 and ev.elite_keep_ratio==1
        env['ev'] = ev
        choose = ev.omp_solver
        @torch.no_grad()
        def capture(dictionary,target,n_nonzero,**opts):
            ans = choose(dictionary,target,n_nonzero,**opts)
            m = p['width']
            assert ans.support[0]==m and tr.linear_solver._factor[0]=='qr'
            hid,out = layers(tr.model)
            if 'z' not in env:
                env['z'] = tr.model.ffn(tr.X).detach().clone()
            Q,R = tr.linear_solver._factor[1:]
            t,k,j0,g = log[-1]
            assert k==len(ans.support)-1 and t==tr.t and j0>0
            assert target.shape==(p['n']+m+1,1)
            if not frozen:
                assert torch.equal(dictionary[p['n']:],torch.eye(m+1,dtype=target.dtype,device=device)*RIDGE**0.5)
            def arr(x):
                return x.detach().cpu().numpy().copy()
            frozen.append(dict(step=int(t),Jqr=j0,extra=g,ids=ans.support[1:],
                w=arr(hid.weight),a=arr(hid.bias),c=arr(out.weight).ravel(),bias=float(out.bias.item()),
                target=arr(target[:p['n']]),R=arr(R),y=arr(Q.T@target).ravel()))
            return ans
        ev.omp_solver = capture
        return tr
    try:
        D.setup = setup
        result = D.run(dest,p,device,steps=7 if smoke else None,limit=1800.)
    finally:
        D.setup = original
    if smoke:
        row,raw,tr = result
        D.setup = lambda *a,**kw: O.enable(original(*a,**kw),p,[])
        try:
            _,ctrl,_ = D.run(dest,p,device,steps=7)
        finally:
            D.setup = original
        for name in ('loss','u','states'):
            np.testing.assert_array_equal(ctrl[name],raw[name])
    else:
        row = result
    assert row['status']=='completed' and row['updates']==len(frozen)>=3
    assert [f['step'] for f in frozen]==[e[0] for e in row['events']]
    indices=[0,len(frozen)//2,len(frozen)-1]
    return row,[frozen[i] for i in indices],env

def stats(x):
    x=np.asarray(x,dtype=float)
    assert len(x)>=2 and np.isfinite(x).all()
    return dict(mean=float(x.mean()),se=float(x.std(ddof=1)/np.sqrt(len(x))),
                q05=float(np.quantile(x,.05)),median=float(np.median(x)),q95=float(np.quantile(x,.95)))

@torch.no_grad()
def study_state(dest,p,ev,z,f,event,phase,draws):
    s = f['ids']
    t = f['step']
    m,k = p['width'],len(s)
    assert event[0]==t and event[3]==k and k==len(set(s)) and 0<k<=m
    w,a,c,target = (torch.as_tensor(f[j], device=z.device) for j in ('w','a','c','target'))
    H = SimpleNamespace(weight=w,bias=a)
    assert z.dtype==w.dtype==torch.float64
    assert p['net']=='tanh' and p['backend']=='relative9999'
    cutoff = f['Jqr']*9999.
    R,y = np.asfortranarray(f['R']),f['y']
    ids,extra = O.prefix(R,y,cutoff)
    assert ids==s and extra==f['extra']
    count,prev,cur = prefix_test(R,y,s,cutoff)
    assert count==k and (k==1 or prev>cutoff) and (k==m or cur<=cutoff)
    assert np.isclose(cur,extra,rtol=1e-7,atol=1e-30)
    state_seed = int(np.random.SeedSequence([20261219,p['seed'],dict(ac=1,burgers=2,transport=3)[p['problem']],t]).generate_state(1)[0])
    ko = np.argsort(-np.abs(f['c']),kind='stable')
    ro = np.random.default_rng(state_seed).permutation(m)
    coef_count = prefix_test(R,y,ko,cutoff)[0]
    rand_count = prefix_test(R,y,ro,cutoff)[0]
    solver = LeastSquaresSolver(cache=True)
    def fit(W,B):
        h = torch.nn.functional.linear(z,W,B).tanh()
        A = torch.cat((h,torch.ones_like(target)),1)
        co,_,_ = solver.solve(A,target,weight=RIDGE)
        assert solver._factor[0]=='qr'
        e = torch.nn.functional.linear(h,co[:-1].T,co[-1])-target
        ss = e.square().sum()
        values = torch.stack((ss+RIDGE*co.square().sum(),ss/len(target))).cpu().tolist()
        return values
    J0 = float(event[1]*p['n'] + RIDGE*(f['c']@f['c'] + f['bias']**2))
    Jcheck,Mcheck = fit(w,a)
    assert np.isclose(J0,Jcheck,rtol=.002,atol=1.e-29),(J0,Jcheck)
    Jret,_ = fit(w[s],a[s])
    Jp = f['Jqr']+cur
    # QR residual and actual ridge objective may differ near the round-off floor.
    state = dict(case=p['id'],problem=p['problem'],seed=p['seed'],step=t,t=t/p['steps'],phase=phase,
        width=m,kept=k,new=m-k,J_pre=J0,J_refit=Jcheck,J_qr=f['Jqr'],J_retained=Jret,
        pre_mse=event[1],refit_mse=Mcheck,original_post_mse=event[2],
        residual_prev=float(np.sqrt(1+prev/f['Jqr'])),residual_p=float(np.sqrt(Jp/f['Jqr'])),
        retained_qr=Jp,coef_count=coef_count,random_count=rand_count,stream=state_seed,draws=draws)
    stem=dest/(p['id']+'_'+phase)
    np.savez_compressed(stem.with_suffix('.npz'), **{j:f[j] for j in ('w','a','c','bias','ids','target')},
                        z=z.cpu().numpy())
    state['frozen_sha']=D.sha(stem.with_suffix('.npz'))
    scores=c[s].abs()
    result = {a:[] for a in ARMS}
    # Same native categorical and Gaussian random variates for both arms.
    # Using a fresh private state per pair avoids any effect on the PDE path.
    cuda = z.is_cuda
    gen = torch.cuda.default_generators[z.device.index] if cuda else torch.default_generator
    with torch.random.fork_rng(devices=[z.device.index] if cuda else []):
        for i in range(draws):
            if (dest/'STOP').exists() or (CROSS/'STOP').exists():
                raise InterruptedError('STOP')
            states=[]
            for key,score in zip(ARMS,(scores,torch.ones_like(scores))):
                gen.manual_seed(state_seed*(2**20)+i)
                W,B,plan = ev._mixed_evolve_hidden_layer(H,s,score)
                states.append(gen.get_state())
                assert plan['exact_keep']==k and plan['local']==m-k
                assert torch.equal(W[:k],w[s]) and torch.equal(B[:k],a[s])
                result[key].append(fit(W,B))
            assert torch.equal(*states)
    W,U = (np.array(result[x]) for x in ARMS)
    for name,arr in zip(ARMS,(W,U)):
        rel = arr[:,0]/J0
        state[name] = dict(J=stats(arr[:,0]),relative_J=stats(rel),
            relative_mse=stats(arr[:,1]/event[1]),improved=float(np.mean(rel<1)))
    state['paired'] = dict(relative_J_difference=stats((W[:,0]-U[:,0])/J0),
        relative_mse_difference=stats((W[:,1]-U[:,1])/event[1]),
        weighted_wins=int(np.sum(W[:,0]<U[:,0])),ties=int(np.sum(W[:,0]==U[:,0])))
    D.save(stem.with_suffix('.json'),dict(**state,columns=['J','mse'],outcomes=result))
    print(p['id'],phase,t,k,state['weighted']['relative_J']['mean'],state['uniform']['relative_J']['mean'],flush=True)
    return state

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    ap.add_argument('--draws',type=int,default=64)
    ap.add_argument('--seeds',type=int,default=1)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    dest=(BASE/args.out).resolve()
    dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'manifest.json').exists(),'Use an unused output directory'
    plan=CROSS/'main500.json'
    spec=json.loads(plan.read_bytes())
    expected=json.loads((HERE/'expected.json').read_bytes())
    for file,sha in spec['source'].items():
        assert D.sha(CROSS/file)==sha, file
    assert 2<=args.draws<2**20 and 1<=args.seeds<=len(spec['seeds'])
    cases=[i for i in spec['cases'] if i['config']['arm']=='omp' and i['config']['seed'] in spec['seeds'][:args.seeds]]
    if args.smoke: cases=cases[:1]
    n=3 if args.smoke else args.draws
    manifest=dict(source=D.sha(Path(__file__)),plan=D.sha(plan),expected=D.sha(HERE/'expected.json'),
        device=args.device,solver=D.P.verify_solver(),case_ids=[c['id'] for c in cases],draws=n,
        smoke=args.smoke,torch=str(torch.__version__),numpy=np.__version__,start=time.time())
    D.save(dest/'manifest.json',manifest)
    states=[]
    for item in cases:
        p=D.parameters(item['id'],**item['config'])
        if args.smoke:
            p.update(n=513,width=80,K=80,eval_n=256,tau=0.,gap=3)
        print('begin',p['id'],flush=True)
        row,selected,env=trajectory(dest,p,args.device,args.smoke)
        ref=expected[p['id']]
        match=not args.smoke and row['raw_sha']==ref['raw_sha']
        steps_match=not args.smoke and [e[0] for e in row['events']]==ref['steps_updated']
        if match:
            assert steps_match
        print('trajectory',p['id'],row['updates'],'archive_match',match,steps_match,flush=True)
        D.save(dest/(p['id']+'.json'),dict(**row,archive_match=match,steps_match=steps_match))
        by_step={e[0]:e for e in row['events']}
        for phase,f in zip(PHASES,selected):
            state=study_state(dest,p,env['ev'],env['z'],f,by_step[f['step']],phase,n)
            states.append(dict(**state,archive_match=match,steps_match=steps_match))
        D.save(dest/'summary.json',dict(states=states,finished=len(states)==3*len(cases),elapsed=time.time()-manifest['start']))
        del env,selected
    print('completed',len(states),'states',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
