"""Offline approximation of analytical profiles by the bases on both sides of an update.

The two projection residuals use the same target, nodes, coefficient penalty and
width. Only an untimed replay reads the analytical profiles. All trajectories
are compared byte for byte to the independent time integration.
"""
import sys,os,json,math
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import native_results as io
from native_results import np
offset=np.arange(-10,11,dtype=np.float64)*.01

def values(eq,x,t):
    a=np.pi*x[:,None]
    if eq=='transport':
        h=np.exp(-1.5*np.pi*t)
        sn,cs=np.sin(a/2),np.cos(a/2)
        return 2*h*sn*cs/(cs**2+(h*sn)**2)
    assert eq=='front'
    phi=a-np.pi*.5*t
    return np.sin(phi)/np.sqrt(np.sin(phi)**2+np.exp(-8*t)*np.cos(phi)**2)

def capture(tr,p,obs,short):
    import torch
    call=tr.maybe_refresh_features
    @torch.no_grad()
    def wrapped(*args,**kw):
        before=tr.linear_solver._factor
        count=len(tr.refresh_history)
        out=call(*args,**kw)
        if len(tr.refresh_history)==count:return out
        assert len(tr.refresh_history)==count+1
        n=tr.t;N=p['steps']
        if short:time=.5
        else:
            if n*10<N or n*10>9*N:return out
            time=n/N
        after=tr.linear_solver._factor
        assert before[0]==after[0]=='qr' and before[1] is not after[1]
        X=tr.X.detach().cpu().numpy().ravel()
        F=values(p['problem'],X,time+offset)
        b=tr.X.new_zeros((len(X)+p['width']+1,len(offset)))
        b[:len(X)]=torch.as_tensor(F,device=b.device,dtype=b.dtype)
        norm=b.square().sum(0)
        def residual(factor):
            _,Q,R=factor
            y=Q.T@b
            r=b-Q@y
            rel=(r.square().sum(0)/norm).sqrt()
            assert torch.isfinite(rel).all() and (rel>0).all()
            if short:
                # A direct solve for the coefficients on highly correlated columns
                # may amplify roundoff. Check the projection in orthonormal coordinates.
                q0=Q.detach().cpu().numpy()
                b0=b.detach().cpu().numpy()
                fit=q0@np.linalg.lstsq(q0,b0,rcond=None)[0]
                comp=np.linalg.norm(b0-fit,axis=0)/np.linalg.norm(b0,axis=0)
                np.testing.assert_allclose(comp,rel.cpu().numpy(),rtol=5e-12,atol=5e-15)
                assert float(torch.linalg.matrix_norm(Q.T@r)/torch.linalg.matrix_norm(b))<5e-14
                # A smaller, well conditioned problem can also be solved directly.
                A=q0@R.detach().cpu().numpy()
                A=A[:,np.r_[0:8,-1]]
                coef=np.linalg.lstsq(A,b0,rcond=None)[0]
                z=np.linalg.qr(A,mode='reduced')[0]
                np.testing.assert_allclose(np.linalg.norm(b0-A@coef,axis=0),
                    np.linalg.norm(b0-z@(z.T@b0),axis=0),rtol=5e-11,atol=2e-13)
            return rel.cpu().numpy().tolist()
        obs.append(dict(step=n,before=residual(before),after=residual(after),
                   loss0=out['pre_refresh_loss'],loss1=out['post_refresh_loss']))
        return out
    tr.maybe_refresh_features=wrapped
    return tr

def run(study,device='cuda',test=False):
    import sdtm_run as D,residual_omp
    from threadpoolctl import threadpool_limits
    assert study in ('main500','grad500')
    if study=='grad500':
        import extra_run
        extra_run.bind()
    eq='front' if study=='grad500'else 'transport'
    residual_omp.bind()
    if not test:
        plan=here/(study+'.json')
        spec=io.load(plan)
        assert all(io.sha(here/k)==h for k,h in spec['source'].items())
        assert D.P.verify_solver()==io.load(here/study/'live.json')['sdtm']
        chosen=[a for a in spec['cases'] if a['config']['arm']=='omp'and a['config']['problem']==eq]
        assert [a['config']['seed']for a in chosen]==spec['seeds']
    root=here/(study+'_profile')
    root.mkdir(exist_ok=True)
    old=D.setup
    def setup(*a,**kw):return capture(old(*a,**kw),p,events,test)
    with threadpool_limits(limits=1):
        if test:
            events=[]
            p=D.parameters('profiles',problem=eq,n=513,width=72,tau=0.,keep=1.,K=72,
                           gap=3,backend='relative9999',sigma=.08)
            _,first,_=D.run(root,p,device,steps=6)
            D.setup=setup
            try:_,again,_=D.run(root,p,device,steps=6)
            finally:D.setup=old
            assert [v['step']for v in events]==[1,4]
            for k in ('u','states','loss'):np.testing.assert_array_equal(first[k],again[k])
            print('tested',eq)
            return
        for item in chosen:
            if (here/'STOP').exists()or(root/'STOP').exists():raise InterruptedError(study)
            events=[]
            name=item['id']
            p=D.parameters(name,**item['config'])
            ref=io.load(here/study/(name+'.json'))
            dest=root/(name+'.json')
            assert p==ref['config'] and ref['status']=='completed'
            if dest.exists():
                assert io.load(dest)['code']==io.sha(Path(__file__))
                continue
            D.setup=setup
            try:r=D.run(root,p,device,limit=1400)
            finally:D.setup=old
            assert r['status']=='completed' and r['raw_sha']==ref['raw_sha']
            assert r['events']==ref['events'] and r.get('dx_sha')==ref.get('dx_sha')
            D.save(dest,dict(code=io.sha(Path(__file__)),plan=io.sha(plan),case=name,
                raw=r['raw_sha'],grad=r.get('dx_sha'),rows=events))
            print('matched',name,len(events),flush=True)
    print('done',study,flush=True)

def export(study):
    assert study in ('main500','grad500')
    items=[io.load(p)for p in sorted((here/(study+'_profile')).glob('*.json'))if p.name!='active.json']
    assert len(items)==len(io.load(here/(study+'.json'))['seeds'])
    io.send(dict(study=study,offset=offset.tolist(),items=items))

def analyse(study,save=True):
    from native_analysis import dest,csv_file
    a=io.unpack(dest/('profile_'+study+'.z'))
    assert a['study']==study and np.array_equal(offset,a['offset'])
    src=io.unpack(io.out/(study+'.z'))
    ids={r['id']:r for r in src['rows']}
    seeds=io.load(here/(study+'.json'))['seeds']
    seen=set()
    per_run=[];summary=[];ratios=[];better=[];n=0;raised=0
    for item in a['items']:
        row=ids[item['case']]
        assert row['raw_sha']==item['raw'] and row.get('dx_sha')==item['grad']
        assert item['plan']==src['plan'] and item['code']==io.sha(Path(__file__))
        seed=row['config']['seed'];N=row['config']['steps']
        assert seed not in seen
        seen.add(seed)
        ev=item['rows']
        steps=[i for i in row['steps_updated'] if N<=10*i<=9*N]
        assert [v['step']for v in ev]==steps and steps
        n+=len(ev)
        raised+=sum(v['loss1']>v['loss0'] for v in ev)
        left,right=[np.array([v[k]for v in ev])for k in ('before','after')]
        assert left.shape==right.shape==(len(steps),len(offset))
        assert np.isfinite(left+right).all() and min(left.min(),right.min())>0
        med=np.median(right/left,axis=0)
        frac=(right<left).mean(0)
        ratios.append(med);better.append(frac)
        for t,v,z in zip(offset,med,frac):
            per_run.append(dict(seed=seed,offset=t,updates=len(steps),median=v,lower=z))
    assert seen==set(seeds)
    for i,t in enumerate(offset):
        q=np.quantile(np.asarray(ratios)[:,i],[.25,.5,.75])
        summary.append(dict(offset=t,q25=q[0],median=q[1],q75=q[2],
                      frac=np.mean(better,axis=0)[i],events=n,raised=raised))
    if save:
        csv_file(dest/('profile_'+study+'_seeds.csv'),per_run)
        csv_file(dest/('profile_'+study+'_summary.csv'),summary)
    print(study,'updates',n,'training loss increased',raised,'median ratio',np.median(ratios,axis=0)[::5])
    return summary

if __name__=='__main__':
    cmd,name=sys.argv[1:3]
    assert name in ('main500','grad500')
    if cmd=='check':run(name,sys.argv[3],test=True)
    elif cmd=='cuda':
        assert not any((here/f).exists()for f in ('cpu1.lock','cpu2.lock','STOP'))
        lock=here/'in_progress.lock'
        with lock.open('x')as f:f.write(str(os.getpid())+' profiles')
        try:run(name)
        finally:lock.unlink()
    elif cmd=='export':export(name)
    elif cmd=='analyse':analyse(name)
    else:raise ValueError(cmd)
