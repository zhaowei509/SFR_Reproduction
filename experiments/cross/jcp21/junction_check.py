"""Development-only control. Replay a prescribed dictionary sequence on a twice finer temporal grid."""
from study import *
import junction as H
from junction import NS,torch,gpu
def run(t,raw):
    o=NS(**H.PARAM,**t)
    old=read(RESULTS/'junction_mesh'/(o.id+'.json'))
    assert old['status']=='completed' and o.method=='sfr'
    ev={}
    gen=H.F.renew
    def keep(p,c,ids,k,o):
        P=gen(p,c,ids,k,o)
        ev[k]=P.copy()
        return P
    H.F.renew=keep
    try:q,ar=H.solve(o,raw)
    finally:H.F.renew=gen
    assert q['events']==old['events'] and list(ev)==[v['step'] for v in q['events']]
    est=H.score(ar['u'][:,0],truth[:,0])['est']
    assert est==old['est']
    n=2*o.N
    h=1/n
    X,Z=H.samples(o)
    tr,te=gpu(X),gpu(Z)
    B=H.Basis(tr,te,H.draw(o),o)
    y=[];history=[];used=[]
    for k in range(n+1):
        if k%100==0:checkstop(raw)
        if k==0:g=gpu(H.init(X))
        elif k<4:g=torch.cat([H.rk4(H.jet(x,B.params,c),h) for x in tr.split(512)])
        else:g=H.bdf(history,h)
        if k%2==0 and k//2 in ev:
            B=H.Basis(tr,te,ev[k//2],o)
            used.append(k)
        c,state,e,_=B.fit(g)
        assert np.isfinite(e) and float(state[0].abs().max())<5
        history=(history+[state])[-4:]
        if k%(n//100)==0:y.append(B.evaluate(c))
    assert all(k==2*j for k,j in zip(used,ev)) and len(used)==len(ev)
    U=np.stack(y)
    a,b=H.score(U[:,0],truth[:,0]),H.score(U[:,1:],truth[:,1:])
    return dict(status='completed',updates=len(ev),adaptive_est=est,est=a['est'],gradient=b['est'],
           relative_change=a['est']/est-1,gradient_change=b['est']/old['grad']['est']-1,
           step_count=n,original_steps=o.N,dictionaries=[(j,stamp(p))for j,p in ev.items()],
           source_hash=old['raw_sha'])
if __name__=='__main__':
    with threadpool_limits(limits=1),torch.no_grad():
        assert sys.argv[1]=='junction_check'
        r=H.select()
        assert r==1.2 and H.resolution(r)==2000
        truth,control=H.J.checked(H.PARAM['test'])
        ts=[H.task(seed,n,r,'sfr') for seed in H.DEV for n in (1000,2000)]
        campaign('junction_check',[__file__,H.__file__,H.J.__file__,H.F.__file__],ts,control,run)
