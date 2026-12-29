"""Evaluate every advection trajectory on the same 8192 off-grid midpoints.
The former 4096 midpoints overlap the 8193-point training grid. Preserve those
runs as a trajectory control and require equality for all accepted steps."""
from study import *
import advqr20 as A
import modes20 as F
from functools import partial
def main(key):
    assert key=='independent'
    out,raw=folder(key)
    refs={d:read(RESULTS/d/'manifest.json') for d in ('advection_qr','gap')}
    assert all(v['status']=='complete' and v['tests']['rcond']==0 for v in refs.values())
    xt=-1+(np.arange(8192)+.5)/4096
    for n in (4097,8193):
        assert not np.intersect1d(xt,np.linspace(-1,1,n)).size
    init=A.S.configure
    def configure(*a,**kw):
        cfg=init(*a,**kw)
        cfg.set('optim.linear_solver.rcond',0.)
        return cfg
    A.S.configure=configure
    params=A.params
    def tested(t):
        p=params(t)
        if 'gap' in t:p['gap']=t['gap']
        p['eval_n']=8192
        return p
    A.params=tested
    checks=A.smoke(raw)
    checks.update(rcond=0.,test=8192,common_points=0,
                  parents={d:digest(RESULTS/d/'manifest.json') for d in refs})
    # A.runner uses module-level output locations. Supply this batch's output
    # directory for the extra independent-grid arrays, without changing its code.
    class Locations:
        def __truediv__(self,name):return out if name=='advection_qr' else RESULTS/name
    A.RESULTS=Locations()
    def rerun(t,sub):
        src=t['source'];rid=t['previous']
        control=read(RESULTS/src/(rid+'.json'))
        file=HOME/'raw'/src/(rid+'.npz')
        details=HOME/'raw'/src/(rid+'_modes.npz')
        assert digest(file)==control['raw_sha'] and digest(details)==control['modes_sha']
        r=A.runner(t,sub)
        assert r['status']=='completed' and r['events']==control['events']
        a,b=[q['config'] for q in (control,r)]
        assert {k for k in a if a[k]!=b[k]}=={'id','eval_n'}
        assert r['initial']==control['initial'] and r['solver']==control['solver']
        with np.load(file) as x,np.load(sub/(t['id']+'.npz')) as y:
            assert y['u'].shape==(101,8192) and x['u'].shape==(101,4096)
            for f in ('states','loss'):assert np.array_equal(x[f],y[f]),f
        with np.load(details) as x,np.load(sub/(t['id']+'_modes.npz')) as y:
            for f in ('u','d','g','group','mse','obs','params','signed'):
                assert np.array_equal(x[f],y[f]),f
        r['control']=dict(sha=digest(RESULTS/src/(rid+'.json')),trajectory_match=True,
                          change=r['est']-control['est'],dx_change=r['dx']['est']-control['dx']['est'])
        return r
    plan=[dict(t,id='test_'+t['id'],previous=t['id'],source=d) for d,v in refs.items() for t in v['plan']]
    assert len(plan)==65
    campaign(key,[m.__file__ for m in (A,A.D,A.S,A.O,F)]+[Path(__file__).resolve()],plan,checks,rerun)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
