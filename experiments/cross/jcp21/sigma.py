"""Paired perturbation study with two replay gates and archived control runs."""
from study import *
import sdtm_run as D,sdtm_omp as S,residual_omp as O,sdtm_check,reference
import extra_run as E,extra_truth as F
from sdtm_run import torch
import csv
SEEDS=[365110,134828,988312,226657,347090]
TASKS=list(csv.DictReader((HOME/'sigma_plan.csv').open(encoding='utf-8-sig')))
def original(eq,seed):
    label='Burgers' if eq=='burgers' else 'Moving layers'
    rows=[r for r in TASKS if r['problem']==label and int(r['seed'])==seed and float(r['sigma_factor'])==1]
    assert len(rows)==1
    item=rows[0]
    folder=CROSS/('ranking' if eq=='burgers' else 'cost_front')
    file=folder/(item['base_id']+'.json')
    old=read(file)
    assert old['raw_sha']==item['base_sha']==digest(file.with_suffix('.npz'))
    assert old['metrics']['est']==float(item['E_st']) and old['step']==int(item['N'])
    if eq=='front':
        assert old['dx_sha']==digest(folder/(item['base_id']+'_dx.npy'))
        assert old['dx_est']==float(item['E_st_x'])
    return old
def params(name,eq,seed,factor):
    a=original(eq,seed)
    p=D.parameters(name,problem=eq,seed=seed,width=500,K=500,keep=1.,backend='relative9999',
        tau=1.e-21 if eq=='burgers' else 1.e-20,gap=20,sigma=.06 if eq=='burgers' else .08)
    assert p==dict(a['config'],id=name)
    p.update(sigma=p['sigma']*factor)
    return p,a
def verify_fields(eq):
    if eq=='burgers':
        return reference.audit_truth()
    t=np.arange(101)[:,None]/100.
    x=-1+2*(np.arange(4096)+.5)/4096.
    def U(X,T):
        phase=np.pi*(X-.5*T)
        return np.sin(phase)/np.sqrt(np.sin(phase)**2+np.exp(-8*T)*np.cos(phase)**2)
    step=1.e-19
    u=U(x,t)
    ux=U(x+step*1j,t).imag/step
    ut=U(x,t+step*1j).imag/step
    exact,dx=F.fields('front',4096)
    np.testing.assert_allclose(u,exact,atol=2.e-13,rtol=0.)
    np.testing.assert_allclose(ux,dx,atol=2.e-11,rtol=2.e-11)
    err=float(abs(ut+.5*ux-4*u*(1-u**2)).max())
    assert err<1.e-10
    return dict(front_resid=err,derivative=float(abs(ux-dx).max()))
def tests(eq,raw):
    # No persistent modification of earlier test folders.
    original_here=sdtm_check.here
    sdtm_check.here=E.here=raw
    try:checks=sdtm_check.check(device='cuda',brief=True)
    finally:sdtm_check.here=E.here=original_here
    f=verify_fields(eq)
    # Confirm tolerance-based prefix selection and updates after a short startup.
    p,_=params('brief',eq,SEEDS[0],1)
    p.update(n=513,K=68,width=68,gap=3,tau=0.,seed=293151)
    row,u,tr=D.run(raw,p,'cuda',steps=7)
    assert [a[0] for a in row['events']]==[1,4,7] and tr.weight==1.e-20
    assert row['solver']['solves']==11 and row['step']==7
    assert tr.pde.stepper.method=='bdf4-2'
    a,b,c,d=reversed(tr.models)
    v=10*a-20*b+15*c-4*d
    val=v[:,:1]
    rhs=-val*v[:,1:2]+(.01/np.pi)*v[:,2:3] if eq=='burgers' else -.5*v[:,1:2]+4*val*(1-val*val)
    expected=(214*a[:,:1]-234*b[:,:1]+122*c[:,:1]-25*d[:,:1]+12/p['steps']*rhs)/77
    err=float((expected-tr.target).abs().max())
    assert err<1.e-10
    return dict(original=checks,truth=f,bdf=err,solver=D.P.verify_solver(),cuda=torch.cuda.get_device_name())
def independent(u,y):
    assert u.shape==y.shape==(101,4096)
    err=((u-y)**2).sum(axis=1)
    den=(y**2).sum(axis=1)
    w=np.ones(101);w[0]=w[-1]=.5
    return float(np.sqrt((w@err)/(w@den))),err,den
def runner(t,raw):
    p,a=params(t['id'],t['eq'],t['seed'],t['factor'])
    r=D.run(raw,p,'cuda',limit=900)
    r.update(seconds=r['wall'],control_sha=a['raw_sha'],control_id=a['id'])
    assert a['initial']==r['initial'] and a['initial_u']==r['initial_u']
    if r['status']!='completed':
        if t['factor']==1.:raise RuntimeError(r['error'])
        return r
    assert r['step']==p['steps'] and not r['solver']['svd_fallbacks']
    assert r['solver']['solves']==p['steps']+1+len(r['events'])
    assert r['updates']==len(r['events'])
    last=-p['gap']
    for step,loss,after,k in r['events']:
        assert loss>p['tau'] and 1<=k<=p['width'] and step-last>=p['gap'] and math.isfinite(after)
        last=step
    r['replaced']=sum(p['width']-q[3] for q in r['events'])
    if t['factor']==1:
        for k in ('events','initial','initial_u','raw_sha','metrics','dx_sha','dx_est','step','updates'):
            assert r.get(k)==a.get(k),(p['id'],k,'replay failed')
        r['matched_control']=True
    with np.load(raw/(p['id']+'.npz')) as d:
        u=d['u']
        np.testing.assert_allclose(d['states'][:,0],np.arange(101)/100.,atol=1.e-13,rtol=0.)
    if t['eq']=='burgers': y=reference.truth('burgers',4096)
    else:
        y,dx=F.fields('front',4096)
        v=np.load(raw/(p['id']+'_dx.npy'))
        dxest,err,den=independent(v,dx)
        assert abs(dxest/r['dx_est']-1)<1.e-10
        r.update(dxerr2=err,dxden2=den)
    est,err,den=independent(u,y)
    assert abs(est/r['metrics']['est']-1)<1.e-11
    r.update(est=est,final=r['metrics']['final'],err2=err,den2=den)
    return r
def main(key):
    phase,eq=key.split('_')
    assert phase in ('probe','sigma') and eq in ('burgers','front')
    assert read(RESULTS/'retain'/'manifest.json')['status']=='complete'
    if phase=='sigma':
        for e in ['burgers','front']:
            assert read(RESULTS/('probe_'+e)/'manifest.json')['status']=='complete'
    if eq=='front': E.bind()
    O.bind()
    out,raw=folder(key)
    report=tests(eq,raw)
    ts=[]
    for j,seed in enumerate(SEEDS):
        for factor in ([1.] if phase=='probe' else ([.5,2.] if j%2==0 else [2.,.5])):
            name=eq+'_'+str(seed)+'_'+{1.:'ref',.5:'half',2.:'double'}[factor]
            p,a=params(name,eq,seed,factor)
            ts.append(dict(id=name,eq=eq,seed=seed,factor=factor,sigma=p['sigma']))
        if phase=='probe':break
    print('tested',eq,report['bdf'],report['truth'],flush=True)
    campaign(key,[m.__file__ for m in (D,S,O,sdtm_check,reference,E,F)]+[__file__,HOME/'sigma_plan.csv'],ts,report,runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
