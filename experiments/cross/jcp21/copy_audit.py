"""Independent Householder audit of the original 865 trajectory refits. Not a new comparison."""
from study import *
import sdtm_run as D,sdtm_omp as S,residual_omp as O,extra_run as E
from sdtm_run import torch
from retain import check_qr
import retain
seeds=[987745,902468,142378]
def instrument(tr,log,raw):
    ev=tr.feature_evolver
    choose=ev.omp_solver
    advance=tr.maybe_refresh_features
    assert tr.weight==1.e-20 and tr.linear_solver.cache
    @torch.no_grad()
    def intercept(dictionary,target,n_nonzero,**kw):
        checkstop(raw)
        ans=choose(dictionary,target,n_nonzero,**kw)
        assert ans.support[0]==500
        idx=ans.support[1:]
        n=len(idx)
        assert len(set(idx))==n and 0<n<=500
        assert tuple(dictionary.shape)==(4598,501) and tuple(target.shape)==(4598,1)
        np.testing.assert_array_equal(target[4097:].cpu().numpy(),np.zeros((501,1)))
        x=dictionary[:4097].cpu().numpy()
        y=target[:4097].cpu().numpy()
        j0=check_qr(x,y)
        keep=x[:,idx+[500]]
        jr=check_qr(keep,y)
        log.append(dict(step=tr.t,p=n,j0=j0,jr=jr,keep=stamp(keep),target=stamp(y)))
        return ans
    def check(*a,**kw):
        before=len(log)
        v=advance(*a,**kw)
        if len(log)!=before:
            row=log[-1]
            assert len(log)==before+1 and v['step']==row['step'] and v['elite_count']==row['p']
            c=tr.model.jacobian.detach().cpu().numpy()
            y=tr.target.detach().cpu().numpy()
            p=row['p']
            assert row['target']==stamp(y) and row['keep']==stamp(c[:,list(range(p))+[500]])
            jp=check_qr(c,y)
            row.update(jp=jp,lower_ratio=row['jr']/((501-p)*jp),gain=jp<row['j0'],
                       pass_ratio=(row['jr']/row['j0'])**.5)
        return v
    ev.omp_solver=intercept
    tr.maybe_refresh_features=check
    return tr
def runner(t,raw):
    folder=CROSS/t['batch']
    name=t['source_id']
    prev=read(folder/(name+'.json'))
    assert prev['raw_sha']==digest(folder/(name+'.npz'))
    p=dict(prev['config'],id=t['id'])
    assert p['K']==500 and p['backend']=='relative9999' and p['keep']==1
    base=D.setup
    log=[]
    def patched(*a,**kw):return instrument(base(*a,**kw),log,raw)
    D.setup=patched
    try:row=D.run(raw,p,'cuda',limit=1200)
    finally:D.setup=base
    assert row['status']=='completed' and len(log)==row['updates']==prev['updates']
    for k in ['events','step','metrics','raw_sha','dx_sha','initial','initial_u']:
        assert row.get(k)==prev.get(k),k
    assert all(q['step']==p[0] and q['p']==p[3] for q,p in zip(log,row['events']))
    return dict(status='completed',raw_sha=row['raw_sha'],source=digest(folder/(name+'.json')),
        est=row['metrics']['est'],updates=len(log),seconds=row['wall'],records=log,
        beats=sum(q['lower_ratio']>1 for q in log),max_ratio=max(q['pass_ratio'] for q in log))
if __name__=='__main__':
    key=sys.argv[1]
    assert key in ['copy_main','copy_extra']
    if key=='copy_extra':E.bind()
    O.bind()
    files='BATHF'
    plan=[dict(id='audit_'+name,source_id=name,batch=study) for tag in (files[:3] if key=='copy_main' else files[3:])
        for seed in seeds for name in [f'{tag}t500_{seed}_omp'] for study in [('main500' if tag in 'BAT' else 'grad500')]]
    tests=dict(solver=D.P.verify_solver(),device=torch.cuda.get_device_name())
    with threadpool_limits(limits=1):campaign(key,[m.__file__ for m in [D,S,O,E,retain]]+[__file__],plan,tests,runner)
