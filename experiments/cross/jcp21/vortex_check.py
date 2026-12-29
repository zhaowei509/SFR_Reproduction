"""Resolve the change seen under time refinement without tuning against test seeds.

For development seeds only, repeat the coarse and fine adaptive paths. Record
all renewed dictionaries, then halve dt again at fixed dictionaries and
switch times. The resulting path is a diagnostic, not another SFR run.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import *
import vortex as V
F=V.F
def replay(t,raw):
    o=V.NS(**V.PARAM,**t)
    req=V.task(o.seed,o.N,o.r,'sfr')
    old=read(RESULTS/'vortex_mesh'/(req['id']+'.json'))
    assert old['task']==req and old['status']=='completed'
    events={}
    renew=F.renew
    def trace(params,c,ids,step,opt):
        r=renew(params,c,ids,step,opt)
        events[step]=r.copy()
        return r
    F.renew=trace
    try:rec,base=V.solve(o,raw)
    finally:F.renew=renew
    assert old['events']==rec['events'] and old['est']==rec['est'] and len(events)==len(old['events'])
    assert list(events)==[e['step'] for e in old['events']]
    z,test=V.grids(o)
    n=2*o.N;h=1./n
    B=F.Basis(z,test,F.draw(o),o)
    history=[];pred=[]
    refit=[]
    for k in range(n+1):
        if k%200==0:checkstop(raw)
        if k==0:g=F.initial(z,o)
        elif k<4:g=V.rk4(np.stack([A@c for A in F.basis(z,B.par,o,4)]),(k-1)*h,h)
        else:g=V.bdf(history,k*h,h)
        if k%2==0 and k//2 in events:
            B=F.Basis(z,test,events[k//2],o)
            refit.append(k)
        c,u,mse,y=B.fit(g)
        history=(history+[np.stack((u,B.V@c))])[-4:]
        assert np.isfinite(u).all() and np.max(abs(u))<5
        if k%(n//100)==0:pred.append(B.test@c)
    assert all(k==2*j for k,j in zip(refit,events)) and len(refit)==len(events)
    arr=np.stack(pred)
    true=V.exact(test,np.arange(101)[:,None]/100.)
    met=F.metrics(arr,true)
    delta=F.metrics(arr-base['u']+true,true)
    return dict(status='completed',est=met['est'],adaptive_est=rec['est'],difference=delta['est'],
                time_n=n,adapt_n=o.N,updates=len(events),relative_change=met['est']/rec['est']-1,
                dictionaries=[(s,stamp(a)) for s,a in events.items()],source_hash=old['raw_sha'])
if __name__=='__main__':
    with threadpool_limits(limits=1):
        r=V.select_scale()
        assert r==3 and V.resolution(r)==2400 and sys.argv[1]=='vortex_check'
        plan=[V.task(seed,N,r,'sfr') for seed in V.DEV for N in [1200,2400]]
        campaign('vortex_check',[__file__,V.__file__,F.__file__],plan,V.tests(),replay)
