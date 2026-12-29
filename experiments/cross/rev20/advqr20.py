"""Activation, resolution and propagation. Diagnostics observe accepted states only."""
from study import *
import modes20 as F
import sdtm_run as D, sdtm_omp as S, residual_omp as O
from sdtm_run import torch,layers
SEEDS=[823001,823013,823027,823033,823051]
def config(s,N,arm):
    assert arm in ('base','scaled','wide','fine')
    return dict(id=f'a{s}_{N}_{arm}',arm=arm,seed=s,steps=N,width=750 if arm=='wide' else 500,
                n=8193 if arm=='fine' else 4097,tau=1e-20*((1000/N)**2 if arm=='scaled' else 1.))
def params(t):
    N=t['steps']
    return D.parameters(t['id'],problem='advection',width=t['width'],seed=t['seed'],steps=N,gap=N//200,
                        n=t['n'],tau=t['tau'],sigma=.08,keep=1,K=t['width'],backend='relative9999')
def integrate(raw,p,smoke=False,observe=True):
    log=[]
    u=[];g=[];d=[];loss=[];obs=[];dx=[];snaps=[];xdata=[]
    base=D.setup
    def setup(*a,**kw):
        tr=O.enable(base(*a,**kw),p,log)
        assert tr.linear_solver.rcond==0. and tr.weight==1.e-20
        if not observe:return tr
        advance=tr.update_model
        x=tr.X.cpu().detach().numpy().ravel()
        np.testing.assert_array_equal(x,np.linspace(-1,1,p['n']))
        xdata.append(x)
        xt=tr.X.new_tensor(-1+(np.arange(p['eval_n'])+.5)*2/p['eval_n'])[:,None]
        @torch.no_grad()
        def collect():
            assert tr.t==len(u)
            v=tr.value.detach().cpu().numpy().ravel()
            b=tr.target.detach().cpu().numpy().ravel()
            assert v.shape==b.shape==x.shape
            if not tr.t:np.testing.assert_allclose(b,F.exact(x),rtol=0,atol=3.e-14)
            a,bh,dh=F.modes(np.stack([v[:-1],b[:-1],(v-b)[:-1]]))
            u.append(a);g.append(bh);d.append(dh)
            loss.append(np.mean((v-b)**2))
            if tr.t%tr.evalgap==0:
                obs.append(v[:-1].copy())
                out=layers(tr.model)[1]
                dx.append((S.hidden(tr.model,xt,1)[1]@out.weight.T).cpu().numpy().ravel())
            if tr.t in (0,p['steps']//2,p['steps']):
                layer,out=layers(tr.model)
                get=lambda a:a.detach().cpu().numpy().copy()
                snaps.append(np.column_stack((get(layer.weight),get(layer.bias),get(out.weight).ravel(),
                                               np.ones(p['width'])*float(out.bias))))
            advance()
        tr.update_model=collect
        return tr
    try:
        D.setup=setup
        data=D.run(raw,p,device='cuda',steps=7 if smoke else None,limit=1000.)
    finally:D.setup=base
    return data,log,{k:np.array(a) for k,a in [('u',u),('g',g),('d',d),('mse',loss)]},np.asarray(obs),np.array(dx),np.array(snaps)
def smoke(raw):
    p=dict(params(config(909069,1000,'base')),width=120,K=120,tau=0.,gap=3,n=513)
    (_,v,_),*_=integrate(raw,p,True,False)
    (r,w,tr),log,d,obs,dx,_=integrate(raw,p,True)
    assert [e[0] for e in log]==[1,4,7]
    for k in v:np.testing.assert_array_equal(v[k],w[k])
    a,b,c,h=reversed(tr.models)
    ux=(10*a-20*b+15*c-4*h)[:,1:2]
    val=(214*a[:,0:1]-234*b[:,0:1]+122*c[:,0:1]-25*h[:,0:1]-12/p['steps']*ux)/77
    bdf=float(abs(val-tr.target).max())
    x=tr.X.new_tensor(-1+(np.arange(p['eval_n'])+.5)*2/p['eval_n'])[:,None].requires_grad_(True)
    ref=torch.autograd.grad(tr.model(x).sum(),x)[0].detach().cpu().numpy().ravel()
    grad=abs(ref-dx[-1]).max()/(1+abs(ref).max())
    assert grad<2.e-8 and bdf<1.e-12
    # Check the sampled RK4 and BDF targets by differentiating the stored
    # low modes with the Fourier multiplier. The difference includes aliasing.
    z,T=F.propagator(p['steps'])
    mismatch=[np.linalg.norm(d['g'][i]-T(d['u'],i)) for i in range(1,8)]
    assert max(mismatch)<1.e-8,mismatch
    return dict(solver=D.P.verify_solver(),device=torch.cuda.get_device_name(),
                grad=grad,bdf=bdf,modal=mismatch,response=F.test())
def runner(t,raw):
    p=params(t)
    r,log,d,obs,dx,params_saved=integrate(raw,p)
    r['seconds']=r['wall']
    assert not r['solver']['svd_fallbacks']
    old=RESULTS/'advection'/(t['id']+'.json')
    if old.exists():
        archived=read(old)
        assert r['raw_sha']==archived['raw_sha'] and archived['events']==r['events']
        r['default_match']=True
    if r['status']!='completed':return r
    assert r['step']==p['steps'] and len(log)==len(r['events'])
    assert all(e[0]==q[0] and e[3]==q[1] for e,q in zip(r['events'],log))
    assert all(q[3]<=q[2]*9999 for q in log)
    assert dx.shape==(101,p['eval_n'])
    stats,bundle=F.explain(p,r['events'],d,obs)
    x=-1+(np.arange(p['eval_n'])+.5)*2/p['eval_n']
    times=np.arange(101)[:,None]/100
    wt=np.ones(101);wt[0]=wt[-1]=.5
    def score(y,v):
        err=np.sum((y-v)**2,axis=1)
        den=np.sum(v**2,axis=1)
        return dict(error2=err,den2=den,est=np.sqrt(wt@err/(wt@den)),final=np.sqrt(err[-1]/den[-1]))
    grad=score(dx,F.derivative(x,times))
    with np.load(raw/(t['id']+'.npz')) as file:
        val=score(file['u'],F.exact(x,times))
        assert abs(val['est']-r['metrics']['est'])<1.e-15
        # Compare the entire low-frequency error vector on a second, shifted grid.
        a=F.modes(file['u']-F.exact(x,times))*np.exp(-1j*np.pi*np.arange(F.K+1)/len(x))
        e=bundle['signed'].sum(1)
        diff=np.sqrt(F.energy(a-e))
    f=raw/(t['id']+'_modes.npz')
    np.savez(f,**bundle,dx=dx,obs=obs,params=params_saved)
    compact=RESULTS/'advection_qr'/(t['id']+'_end.npz')
    np.savez_compressed(compact,signed=bundle['signed'][-1],other=a[-1])
    r.update(**val,dx=grad,propagation=stats,grid_max=diff.max(),modes_sha=digest(f),
             end_sha=digest(compact),replacement=sum(p['width']-q[1] for q in log),
             full=sum(q[1]==p['width'] for q in log),max_ratio=max([math.sqrt(1+q[3]/q[2]) for q in log],default=None))
    return r
def diagnose(raw):
    # Reproduce the first fallback on a separate, unmodified solve.
    p=params(config(SEEDS[0],4000,'fine'))
    original=D.setup
    info={}
    class Observed(Exception):pass
    def inspect(*a,**kw):
        tr=O.enable(original(*a,**kw),p,[])
        ev=tr.feature_evolver
        choose=ev.omp_solver
        @torch.no_grad()
        def call(dictionary,target,n_nonzero,**opts):
            mode=tr.linear_solver._factor[0]
            if mode=='svd':
                R=torch.linalg.qr(dictionary,mode='r').R
                info.update(mode=mode,step=tr.t,min_diag=float(abs(R.diagonal()).min()),
                    cutoff=float(torch.finfo(R.dtype).eps*max(dictionary.shape)*abs(R).max()),
                    m=p['width'],n=p['n'],fallbacks=tr.linear_solver.stats['svd_fallbacks'])
                assert info['min_diag']<=info['cutoff']
                raise Observed()
            return choose(dictionary,target,n_nonzero,**opts)
        ev.omp_solver=call
        return tr
    try:
        D.setup=inspect
        D.run(raw,p,device='cuda')
    except Observed:pass
    finally:D.setup=original
    assert info and info['mode']=='svd'
    print('default QR cutoff reproduced',info,flush=True)
    return info
def main(key):
    out,raw=folder(key)
    fallback=diagnose(raw)
    original=S.configure
    def configure(*a,**kw):
        cfg=original(*a,**kw)
        cfg.set("optim.linear_solver.rcond",0.)
        return cfg
    S.configure=configure
    checks=smoke(raw)
    checks.update(default_fallback=fallback,rcond=0.)
    print('verified',checks,flush=True)
    if key=='check':return
    assert key=='advection_qr'
    plan=[]
    for j,s in enumerate(SEEDS):
        for N in (1000,2000,4000,8000):
            variants=['base']+(['scaled'] if N>1000 else [])+(['wide','fine'] if N>=4000 else [])
            for arm in variants[::1 if j%2==0 else -1]:plan.append(config(s,N,arm))
    assert len(plan)==55
    campaign(key,[m.__file__ for m in (D,S,O,F)]+[Path(__file__).resolve()],plan,checks,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
