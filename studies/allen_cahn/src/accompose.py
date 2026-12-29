"""Algebraic reordering of spatial Taylor coefficients in the original three RK4 startup steps.
Sum over the feature index first, then compose the derivatives with the fixed 3-D input map.
Only the evaluation order changes, not the time integrator or its number of steps."""
from pathlib import Path
import sys,math
from functools import lru_cache
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/'jcp21')]
import numpy as np,torch
import acjet as base
import acbend as bend

@lru_cache(None)
def plan(d,n):
    zero=(0,)*d
    ks=base.keys(d,n)
    xx=[k for k in ks if sum(k)+sum(i%2 for i in k)<=n]
    pos={a:i for i,a in enumerate(ks)}
    shift={k:[] for k in range(1,n+1)}
    levels=[]
    pow_id=[]
    for j in range(n+1):
        levels.append([a for a in ks if sum(a)==j])
    for a in ks[1:]:
        axis=next(i for i,u in enumerate(a)if u)
        pow_id.append((pos[base.add(a,axis,-1)],axis))
    for order in shift:
        valid=[a for a in ks if sum(a)<=n-order]
        shift[order]=[[pos[base.add(a,i,1)]for a in valid]for i in range(d)]
    factors={}
    for k in xx[1:]:
        i=max(range(d),key=k.__getitem__)
        factors[k]=[(b,r,b[i]/k[i])for b,r in base.parts(k) if b[i]]
        assert all(r in xx and sum(r)<sum(k) for b,r,v in factors[k])
    return zero,levels,pow_id,shift,factors

@lru_cache(None)
def indices(d,n,device):
    shift=plan(d,n)[3]
    return {k:tuple(torch.tensor(v,dtype=torch.long,device=device) for v in w)for k,w in shift.items()}

def derivative_weights(P,c,n):
    """Rows c_i w_i^alpha. Ordering by total degree agrees with the chain-rule recurrence."""
    d=P.shape[1]-1
    _,levels,powers,_,_=plan(d,n)
    W=P[:,:-1].T.contiguous()
    weights=[c[:-1].contiguous()]
    for pred,axis in powers:weights.append(weights[pred]*W[axis])
    return torch.stack(weights).split([len(g)for g in levels])

def embedded_derivatives(Z,P,c,n,V):
    """Unnormalized mixed derivatives of F(z)=sum c_i tanh(w_i dot z + b_i)+c_0."""
    f=torch.tanh(Z@P[:,:-1].T+P[:,-1])
    out=[(f@c[:-1]+c[-1])[None,:]]
    derivatives=[f]
    for j in range(n):
        # tanh'=1-tanh^2, followed by j differentiations and symmetry of the product.
        a=torch.full_like(f,1. if j==0 else 0.)
        for i in range(j//2+1):
            a.addcmul_(derivatives[i],derivatives[j-i],value=-math.comb(j,i)*(1 if 2*i==j else 2))
        derivatives.append(a)
        out.append(V[j+1]@a.T)
    return torch.cat(out,dim=0)

def compose(X,P,c,eps,n=8,V=None):
    d=X.shape[1];assert d==P.shape[1]-1 and n in (2,4,6,8)
    zero,levels,_,_,factors=plan(d,n)
    shift=indices(d,n,X.device)
    z=bend.expansion(X,eps,n)
    if V is None:V=derivative_weights(P,c,n)
    # G[k][alpha] = coefficient of dx^k in (D_z^alpha F)(z(X+dx)).
    G={zero:embedded_derivatives(z[zero],P,c,n,V)}
    for k,pairs in factors.items():
        ix=shift[sum(k)]
        output=X.new_zeros((len(ix[0]),len(X)))
        for b,r,mul in pairs:
            for j,lookup in enumerate(ix):
                output.addcmul_(G[r].index_select(0,lookup),z[b][:,j][None,:],value=mul)
        G[k]=output
    return {k:t[0].clone()for k,t in G.items()}

def step(t,B,X,c,h):
    assert t.mode=='sym'and t.dim==3
    V=derivative_weights(B.params,c,8)
    return torch.cat([base.rk4(compose(x,B.params,c,t.eps,V=V),h,t.dim) for x in X.split(8192)])

@torch.no_grad()
def verify(device='cpu',full=False):
    gen=np.random.default_rng(15268);put=lambda q:torch.as_tensor(q,device=device,dtype=torch.float64)
    old=base.argument
    checks=[]
    try:
        for d,eps in ((2,.01),(3,.02)):
            base.argument=lambda X,mode,n=8:bend.expansion(X,eps,n)
            x=gen.uniform(-1.,1.,(20,d))
            x[-5:,0]=[0.,.999,-1.,1.,-.99]
            X=put(x);w=17
            for scale in [2.,4.]:
                par=put(np.c_[gen.uniform(-scale,scale,(w,d)),gen.normal(size=w)])
                c=put(gen.normal(size=w+1))
                a=base.jet(X,par,c,'sym')
                b=compose(X,par,c,eps)
                assert a.keys()==b.keys()
                worst=max(float((a[k]-b[k]).abs().max()/(1+a[k].abs().max()))for k in a)
                err=float((base.rk4(a,.002,d)-base.rk4(b,.002,d)).abs().max())
                assert worst<3e-10 and err<1e-10,(d,worst,err)
                checks.append((d,w,scale,len(a),worst,err))
        if full:
            # Reuse only already completed initial coefficients to test the actual near-singular fits.
            for key in ('bend3w800','bend3w1200'):
                if not (H/'allen'/key/'audit.json').exists():continue
                for v in ('S0','S1'):
                    with np.load(H/'allen'/key/'raw'/(v+'_975014.npz'),allow_pickle=False) as f:
                        p=put(f['par'][0]);c=put(f['c'][0]);X=put(f['X'][::257])
                    assert X.shape[1]==3
                    a=base.jet(X,p,c,'sym');b=compose(X,p,c,.02)
                    err=float((base.rk4(a,.002,3)-base.rk4(b,.002,3)).abs().max())
                    worst=max(float((a[k]-b[k]).abs().max()/(1+a[k].abs().max()))for k in a)
                    print(key,v,'max relative jet discrepancy',worst,'target',err,flush=True)
                    assert err<1.e-8 and worst<2.e-6
                    checks.append((3,len(p),v,len(a),worst,err))
    finally:base.argument=old
    return checks
if __name__=='__main__':
    torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):print(verify(sys.argv[1],len(sys.argv)>2),flush=True)
