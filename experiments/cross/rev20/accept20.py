"""Does rejecting an update when J increases help the trajectory?
Diagnostic only. Both methods spend an update opportunity on each proposal.
All timings include intrusive checks and are not used in efficiency comparisons."""
from study import *
from sdtm_run import torch,layers
import sdtm_run as D,sdtm_omp as S,residual_omp as O,reference
import extra_run as E,extra_truth as F
SEEDS=[910081,910099,910109,910121,910141]
def params(t):
    return D.parameters(t['id'],seed=t['seed'],problem=t['problem'],width=500,K=500,keep=1,
                        gap=20 if t['problem']=='front' else 40,tau=1.e-20,sigma=.08,backend='relative9999')
def exact(eq,n):
    x=-1+(np.arange(n)+.5)*2/n
    t=np.arange(101)[:,None]/100
    if eq=='transport':
        y=np.pi*x/2
        h=np.exp(-1.5*np.pi*t)
        sn,cs=np.sin(y),np.cos(y)
        dx=np.pi*h*(cs**2-(h*sn)**2)/(cs**2+(h*sn)**2)**2
        u=reference.truth(eq,n)
        def fun(x,t):
            q=np.pi*x/2;w=np.exp(-1.5*np.pi*t)
            return w*np.sin(2*q)/(np.cos(q)**2+(w*np.sin(q))**2)
        rhs=-1.5*np.sin(np.pi*x)*dx
    else:
        assert eq=='front'
        u,dx=F.fields(eq,n)
        def fun(x,t):
            q=np.pi*(x-.5*t)
            return np.sin(q)/np.sqrt(np.sin(q)**2+np.exp(-8*t)*np.cos(q)**2)
        rhs=-.5*dx+4*u*(1-u**2)
    h=1.e-22
    for a,b in ((fun(x,t),u),(fun(x+1j*h,t).imag/h,dx),(fun(x,t+1j*h).imag/h,rhs)):
        np.testing.assert_allclose(a,b,rtol=3.e-11,atol=3.e-11)
    return u,dx
def measures(x,y):
    assert x.shape==y.shape==(101,4096) and np.isfinite(x).all()
    wt=np.ones(101);wt[0]=wt[-1]=.5
    er=np.sum((x-y)**2,axis=1)
    den=np.sum(y*y,axis=1)
    return dict(est=np.sqrt((wt@er)/(wt@den)),final=np.sqrt(er[-1]/den[-1]),error2=er,den2=den)
def observe(tr,p,rule,log):
    base=tr.maybe_refresh_features
    def cost():
        out=layers(tr.model)[1]
        e=(tr.value-tr.target).square().sum()+tr.weight*(out.weight.square().sum()+out.bias.square().sum())
        Q=tr.linear_solver._factor[1]
        b=torch.cat((tr.target,tr.target.new_zeros((p['width']+1,1))),0)
        proj=(b-Q@(Q.T@b)).square().sum()
        return float(e),float(proj)
    @torch.no_grad()
    def record(*a,**kw):
        if not tr.feature_evolver.should_refresh(tr.t,current_loss=tr.trainloss[-1]):
            return base(*a,**kw)
        h,o=layers(tr.model)
        assert tr.weight==1.e-20 and tr.linear_solver._factor[0]=='qr'
        saved=[x.clone() for x in (h.weight,h.bias,o.weight,o.bias,tr.value,tr.target)]
        a0,q0=cost()
        res=base(*a,**kw)
        assert res['step']==tr.t and torch.equal(tr.target,saved[-1])
        a1,q1=cost()
        reject=rule=='reject' or (rule=='gate' and a1>a0)
        if reject:
            # Rebuild every cache for the old basis, then demand exact equality
            # with the saved provisional coefficients, values and target.
            h.weight.copy_(saved[0]);h.bias.copy_(saved[1])
            tr.model.jacobian=None
            if hasattr(tr.model,'x'):delattr(tr.model,'x')
            tr._lstsq(log=False)
            restored=tr.compute_loss()
            for x,y in zip((h.weight,h.bias,o.weight,o.bias,tr.value,tr.target),saved):
                assert torch.equal(x,y)
            assert (a0,q0)==cost() and float(restored)==res['pre_refresh_loss']
        log.append(dict(step=tr.t,before=a0,after=a1,pre_proj=q0,post_proj=q1,rejected=reject,
                        accepted=a0 if reject else a1,p=res['elite_count']))
        return res
    tr.maybe_refresh_features=record
    return tr
def solve(p,rule,d,smoke=False):
    old=D.setup
    events=[];log=[];history=[];deriv=[]
    def setup(*a,**kw):
        tr=old(*a,**kw)
        if rule!='fixed':
            tr=O.enable(tr,p,events)
            if rule!='native':tr=observe(tr,p,rule,log)
        if p['problem']=='transport':
            # Observe the current network only once per output time.
            after=tr.update_model
            @torch.no_grad()
            def advance():
                if tr.t%tr.evalgap==0:
                    x=tr.X.new_tensor(-1+(np.arange(p['eval_n'])+.5)*2/p['eval_n'])[:,None]
                    v=S.hidden(tr.model,x,1)[1]@layers(tr.model)[1].weight.T
                    deriv.append(v.cpu().numpy().ravel())
                after()
            tr.update_model=advance
        if smoke:
            act=tr.update_model
            def collect():
                history.append((stamp(tr.target.detach().cpu().numpy()),stamp(tr.value.detach().cpu().numpy())))
                act()
            tr.update_model=collect
        return tr
    try:
        D.setup=setup
        r=D.run(d,p,'cuda',steps=7 if smoke else None,limit=1800)
    finally:D.setup=old
    if p['problem']=='front':deriv=list(E.dx)
    return r,log,events,history,np.array(deriv)
def smoke(eq,folder):
    p=dict(params(dict(id='test_accept',seed=203011,problem=eq)),tau=0.,gap=3,n=513,width=120,K=120,eval_n=512)
    for ctrl,rule in [('native','sfr'),('fixed','reject')]:
        a=solve(dict(p,arm='fixed') if ctrl=='fixed' else p,ctrl,folder,True)
        b=solve(p,rule,folder,True)
        assert [r['step'] for r in b[1]]==[1,4,7]
        assert a[3]==b[3] and len(b[3])==8
        np.testing.assert_array_equal(a[4],b[4])
        for k,v in a[0][1].items():np.testing.assert_array_equal(v,b[0][1][k])
    return 'RK4/BDF4-2 targets, values, loss, test fields and derivatives identical for accept-all versus native and reject-all versus Fixed'
def runner(t,raw):
    p=params(t)
    r,decisions,ev,_,dx=solve(p,t['rule'],raw)
    r.update(seconds=r['wall'],proposals=decisions)
    if r['status']!='completed':return r
    assert r['step']==p['steps'] and len(decisions)==len(ev)==len(r['events'])>0
    assert not r['solver']['svd_fallbacks']
    last=-p['gap']
    for event,(idx,num,J0,g),v in zip(r['events'],ev,decisions):
        assert event[0]==idx==v['step'] and event[3]==num==v['p']
        assert event[1]>p['tau'] and g<=9999*J0 and J0==v['pre_proj']
        assert idx-last>=p['gap']
        last=idx
    r.update(rejected=sum(v['rejected'] for v in decisions))
    assert r['solver']['solves']==p['steps']+1+len(decisions)+r['rejected']
    uref,refdx=exact(p['problem'],p['eval_n'])
    with np.load(raw/(p['id']+'.npz')) as f:
        s=measures(f['u'],uref)
    np.testing.assert_allclose(s['est'],r['metrics']['est'],rtol=1.e-11,atol=0)
    r.update(**s,dx=measures(dx,refdx))
    f=raw/(p['id']+'_dx.npy')
    if 'dx_sha' not in r:
        np.save(f,dx,allow_pickle=False)
        r.update(dx_sha=digest(f))
    else:
        assert digest(f)==r['dx_sha']
        np.testing.assert_allclose(r['dx']['est'],r['dx_est'],rtol=1.e-11,atol=0)
    return r
def main(key):
    assert key in ('accept_front','accept_transport')
    eq=key.split('_')[1]
    if eq=='front':E.bind()
    out,raw=folder(key)
    u,dx=exact(eq,4096)
    checks=dict(smoke=smoke(eq,raw),solver=D.P.verify_solver(),solution=stamp(u),derivative=stamp(dx))
    print(checks['smoke'],flush=True)
    plan=[dict(id=f'{eq}_{seed}_{rule}',seed=seed,problem=eq,rule=rule) for i,seed in enumerate(SEEDS)
          for rule in (['sfr','gate'] if i%2==0 else ['gate','sfr'])]
    campaign(key,[m.__file__ for m in (D,S,O,reference,E,F)]+[Path(__file__).resolve()],plan,checks,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
