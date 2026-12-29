"""Probe how changing only the parent scores or mutation covariance affects SFR.
The extra input is the residual of the retained fit, obtained from the existing QR.
No true solution, future target, or time derivatives are used in the proposal.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np,torch,math
from retain_vector import prefix_res
def scales(P,K):
    w=K.std(axis=0)
    fallback=np.maximum(P.std(axis=0),1.e-3)
    w=np.where(w==0,fallback,w)
    w[-1]=max(w[-1],fallback[-1])
    return w
def tangent(A,Z,res,ids,scale):
    # Each data column equals d*tanh(Z @ params_j); the last column contains d.
    sel=torch.as_tensor(ids,device=A.device,dtype=torch.long)
    h=A.index_select(1,sel)
    d=A[:,-1:]
    da=d-h.square()/torch.where(d==0,torch.ones_like(d),d)
    G=da.T@(res[:,None]*Z)
    return G.cpu().numpy()*scale[None,:]
def sample(P,c,ids,step,o,sensitivity):
    K=P[ids]
    n=len(P)-len(ids);u=K.shape[1]
    D=scales(P,K)
    prob=abs(c[ids])
    rng=np.random.default_rng([o.seed,1,step])
    sn=np.linalg.norm(sensitivity,axis=1)
    if o.parent=='corr':prob=sn
    elif o.parent=='joint':prob=sn*prob
    else:assert o.parent=='coeff'
    i=rng.choice(len(K),size=n,p=prob/prob.sum()if prob.sum()>0 else None)
    xi=rng.normal(size=(n,u))
    if o.tilt:
        # Preserve total variance in standardized coordinates and full support.
        eta=np.random.default_rng([o.seed,391,step]).normal(size=(n,1))
        direction=sensitivity[i]/np.maximum(sn[i,None],1.e-250)
        xi=np.where(sn[i,None]>1.e-250,(xi+math.sqrt(u)*eta*direction)/math.sqrt(2),xi)
    trial=np.vstack((K,K[i]+o.sigma*D*xi))
    assert np.isfinite(trial).all()and np.array_equal(trial[:len(K)],K)
    return trial
def verify(pc):
    rnd=np.random.default_rng(60173);n=97;M=16
    for h in (3,4,5,7):
        w=rnd.normal(size=(M,h));x=rnd.normal(size=(n,h));x[:,-1]=1
        t=rnd.normal(size=n)
        d=rnd.uniform(.1,1.,size=(n,1))if h==4 else np.ones((n,1))
        d[-1]=0.
        A=d*np.c_[np.tanh(x@w.T),np.ones(n)]
        B=np.r_[A,.01*np.eye(M+1)]; z=np.r_[t,np.zeros(M+1)]
        Q,R=np.linalg.qr(B);y=Q.T@z
        for lim in (1.e-5,3.,10.,1.e4):
            ids,extra,v=prefix_res(R,y,lim)
            assert (ids,extra)==pc.F.prefix(R,y,lim)
            h0=Q@(y-v);g=t-h0[:n]
            short=B[:,ids+[M]]
            c=np.linalg.lstsq(short,z,rcond=None)[0]
            np.testing.assert_allclose(g,t-short[:n]@c,atol=1.e-12,rtol=1.e-12)
            D=scales(w,w[ids])
            sens=tangent(torch.from_numpy(A),torch.from_numpy(x),torch.from_numpy(g),ids,D)
            true=[]
            for j in range(h):
                b=np.zeros(h,dtype=complex);b[j]=D[j]*1.e-17j
                true.append(g@(d*np.tanh(x@(w[ids]+b).T)).imag/1.e-17)
            np.testing.assert_allclose(sens,np.stack(true,axis=1),rtol=1.e-10,atol=2.e-12)
            p=rnd.normal(size=M+1);o=NS(seed=79,sigma=.33,parent='coeff',tilt=False)
            np.testing.assert_array_equal(sample(w,p,ids,1,o,sens),pc.F.renew(w,p,ids,1,o))
            for o.tilt in [False,True]:
                for o.parent in ('corr','joint','coeff'):
                    assert sample(w,p,ids,1,o,sens).shape==w.shape
    return 16
def check(cfg):
    global pc,base,rule
    if cfg['adapter']=='tangent_cpu':
        import periodic_cpu as pc,renewal_cpu as rule
        assert cfg['underlying']=='periodic'
    else:
        import periodic as pc,renewal_rules as rule
        assert cfg['adapter']=='tangent_rules'
    if cfg['underlying']=='cuda_ball':
        import cuda_ball as base
    else:base=pc
    tests,files=base.check(cfg)
    assert rule.pc is pc
    assert all(t['dilate']==0 and t['parent'] in ['corr','joint','coeff'] and isinstance(t['tilt'],bool) for t in cfg['tasks'])
    tests['tangent_checks']=verify(pc)
    return tests,[pc.__file__,base.__file__,rule.__file__,Path(__file__),Path(__file__).parent/'retain_vector.py']+files
def solve(t,raw):
    items=[];work={}
    old=pc.Basis.__init__;pick=pc.Basis.select;draw=pc.F.renew
    def init(b,X,Z,par,o):
        old(b,X,Z,par,o)
        if not work:work['X']=X
    def select(b,g,y,o):
        residual=torch.cat([g,torch.zeros_like(y)])-b.Q@y
        best=float(residual@residual)
        limit=rule.budget(o.rule,best,len(g),o.tau,o.kappa)
        ids,extra,v=prefix_res(b.R.cpu().numpy(),y.cpu().numpy(),limit)
        info=dict(best=best,extra=extra,limit=limit,retain=len(ids))
        if o.parent=='coeff'and not o.tilt:
            work['s']=np.zeros_like(b.par[ids])
        else:
            if 'Z' not in work:
                x=work['X']
                if o.case=='compress':x=pc.periodic_pair(math.pi*x)
                else:assert o.case in ('focus','twist','saddle')
                work['Z']=torch.cat([x,torch.ones_like(x[:,:1])],dim=1)
            r=residual[:len(g)]+b.Q[:len(g)]@torch.as_tensor(v,device=g.device)
            work['s']=tangent(b.A,work['Z'],r,ids,scales(b.par,b.par[ids]))
            assert np.isfinite(work['s']).all()
            info['max_score']=float(np.linalg.norm(work['s'],axis=1).max())
        items.append(info)
        return ids,math.sqrt(1+extra/best)
    def renew(P,c,ids,step,o):
        return sample(P,c,ids,step,o,work.pop('s'))
    pc.Basis.__init__=init;pc.Basis.select=select;pc.F.renew=renew
    try:z,a=base.solve(t,raw)
    finally:pc.Basis.__init__=old;pc.Basis.select=pick;pc.F.renew=draw
    if a is not None:
        assert len(z['events'])==len(items)
        for event,s in zip(z['events'],items):
            assert event['p']==s['retain']
            event.update(s)
    return z,a
