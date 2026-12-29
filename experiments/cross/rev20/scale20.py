"""A global-scale control in the identical SDTM model. It uses a finite scale
grid, not the optimization, integrator or trigger of AD-RaNN. All scales share
the initial hidden directions and offsets. Every comparison is on one target."""
from study import *
import sdtm_run as D, residual_omp as O, sdtm_omp as S
from sdtm_run import torch,layers
from src.tools.linear_solve import LeastSquaresSolver
SEEDS=[869011,869023,869029,869039,869053]
GRID=[1.,1.5,2.,3.,4.,6.,8.,10.,12.,16.,20.]
def parameters(t):
    b=t['problem']=='burgers'
    return D.parameters(t['id'],problem=t['problem'],width=500,seed=t['seed'],tau=1e-21 if b else 1e-20,
                        gap=20 if b else 40,keep=1,K=500,sigma=.06 if b else .08,backend='relative9999')
def bank(tr,log,smoke):
    ev=tr.feature_evolver
    state={}
    @torch.no_grad()
    def refresh(model,A,b,current_loss=None,step=None):
        tic=tr.sync()
        w,out=layers(model)
        m,n=w.weight.shape[0],len(tr.X)
        assert A.shape==(m+n+1,m+1) and b.shape==(m+n+1,1)
        if not state:
            init=w.weight.detach().clone()
            bias=w.bias.detach().clone()
            z=model.ffn(tr.X)
            q=[]
            # Cache projection bases only. The accepted fit still uses the SDTM solver.
            for r in GRID:
                hidden=torch.nn.functional.linear(z,init*r,bias).tanh()
                X=torch.cat([hidden,torch.ones_like(tr.X)],1)
                tmp=LeastSquaresSolver(cache=True)
                co,B,f=tmp.solve(X,b[:n],weight=tr.weight)
                mode,Q,R=tmp._factor
                assert mode=='qr' and torch.equal(f,b)
                if r==1:assert torch.equal(B,A)
                if smoke:
                    v=float((B@co-b).square().sum())
                    p=float((b-Q@(Q.T@b)).square().sum())
                    assert abs(v-p)<1.e-3*p+1.e-21
                q.append(Q)
            state.update(q=q,w=init,b=bias,index=0)
        assert torch.equal(w.bias,state['b'])
        i=state['index']
        assert torch.equal(w.weight,state['w']*GRID[i])
        vals=torch.stack([(b-Q@(Q.T@b)).square().sum() for Q in state['q']]).cpu().tolist()
        j=int(np.argmin(vals))
        assert vals[j]<=vals[i] and min(vals)>=0
        if j!=i:
            w.weight.copy_(state['w']*GRID[j])
            model.jacobian=None
            if hasattr(model,'x'):delattr(model,'x')
        state['index']=j
        ev._last_refresh_step=int(step)
        ev._last_refresh_loss=float(current_loss)
        log.append(dict(step=int(step),initial_index=i,index=j,J=vals))
        return dict(step=step,elite_count=m if i==j else 0,scale=GRID[j],changed=i!=j,
                    selection_and_completion_s=tr.sync()-tic)
    ev.refresh=refresh
    advance=tr.update_model
    @torch.no_grad()
    def check():
        if log and tr.t==log[-1]['step']:
            a=log[-1]
            h=layers(tr.model)[1]
            jval=(tr.value-tr.target).square().sum()+tr.weight*(h.weight.square().sum()+h.bias.square().sum())
            a['accepted']=float(jval)
            assert abs(a['accepted']-min(a['J']))<.002*min(a['J'])+1.e-24,(a,tr.t)
        advance()
    tr.update_model=check
    return tr
def integrate(p,raw,rule,smoke=False):
    old=D.setup;log=[]
    def setup(*a,**kw):
        tr=old(*a,**kw)
        assert tr.weight==1.e-20 and p['r']==1
        if rule=='sfr':return O.enable(tr,p,log)
        return bank(tr,log,smoke)
    try:
        D.setup=setup
        result=D.run(raw,p,steps=7 if smoke else None,limit=900)
    finally:D.setup=old
    return result,log
def runner(t,raw):
    p=parameters(t)
    r,l=integrate(p,raw,t['arm'])
    r.update(seconds=r['wall'],search=l)
    if r['status']=='completed':
        assert len(l)==r['updates'] and r['solver']['solves']==p['steps']+1+len(l)
        changes=len(l) if t['arm']=='sfr' else sum(v['index']!=v['initial_index'] for v in l)
        assert r['solver']['factorizations']==1+changes
        r.update(est=r['metrics']['est'],final=r['metrics']['final'],changes=changes)
        with np.load(raw/(t['id']+'.npz')) as f:
            u=f['u'];ref=D.truth(t['problem'],p['eval_n'])
            r.update(error2=np.sum((u-ref)**2,1),den2=np.sum(ref**2,1))
    return r
def main(mode):
    checks=dict(digest=D.P.verify_solver(),grid=GRID,device=torch.cuda.get_device_name())
    out,raw=folder(mode)
    plan=[]
    for i,s in enumerate(SEEDS):
        for j,q in enumerate(('burgers','transport')):
            for arm in (['sfr','scale'] if (i+j)%2==0 else ['scale','sfr']):
                plan.append(dict(id=f'{q}_{s}_{arm}',seed=s,problem=q,arm=arm))
    for q in ['burgers','transport']:
        p=dict(parameters(dict(id='short_'+q,seed=971193,problem=q)),n=513,width=100,K=100,tau=0.,gap=3)
        (r,v,tr),log=integrate(p,raw,'scale',True)
        (a,u,_),_=integrate(p,raw,'sfr',True)
        assert r['initial_u']==a['initial_u'] and [e['step'] for e in log]==[1,4,7]
        assert v['states'][1,0]==u['states'][1,0]
        assert np.array_equal(v['u'][0],u['u'][0]) and log[0]['J'][0]>0
        assert r['solver']['factorizations']==1+sum(e['index']!=e['initial_index'] for e in log)
        checks[q]=log
    if mode=='check':return
    assert mode=='scale'
    campaign(mode,[m.__file__ for m in (D,S,O)]+[Path(__file__).resolve()],plan,checks,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
