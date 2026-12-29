"""Exact spatial Taylor jets through the degree needed for three RK4 starts.
Only initial data, the equation and the current fitted network enter this module."""
from functools import lru_cache
from itertools import product,combinations
import math,torch
from math import factorial,pi
def add(k,i,r=2):
    return tuple(v+r*(j==i)for j,v in enumerate(k))
@lru_cache(None)
def keys(d,n):
    return sorted([k for k in product(range(n+1),repeat=d) if sum(k)<=n],key=sum)
@lru_cache(None)
def parts(k):
    return [(q,tuple(a-b for a,b in zip(k,q))) for q in product(*(range(i+1)for i in k))]
def prod(a,b,k):return sum(a[i]*b[j]for i,j in parts(k))
@lru_cache(None)
def basissets(d,mode):
    if mode=='cosine':return [[(i,)] for i in range(d)]
    assert mode=='sym'
    return [list(combinations(range(d),i))for i in range(1,d+1)]
def argument(X,mode,n=8):
    d=X.shape[1]
    v,b=torch.cos(pi*X),torch.sin(pi*X)
    seq=[(v if r%2==0 else -b)*((-1)**(r//2)*pi**r/factorial(r)) for r in range(n+1)]
    lists=basissets(d,mode)
    res={}
    for alpha in keys(d,n):
        active={j for j,q in enumerate(alpha) if q}
        forms=[]
        for group in lists:
            terms=[math.prod(seq[alpha[i]][:,i] for i in subset) for subset in group if active.issubset(subset)]
            forms.append(sum(terms)/len(group) if terms else torch.zeros_like(v[:,0]))
        res[alpha]=torch.stack(forms,1)
    return res
def cols(X,par,mode,train=True):
    d=X.shape[1]
    z=argument(X,mode,2 if train else 0)
    zero=(0,)*d
    H=torch.tanh(z[zero]@par[:,:-1].T+par[:,-1])
    A=torch.cat([H,torch.ones_like(H[:,:1])],1)
    if not train:return A
    D=sum((z[add(zero,j,1)]@par[:,:-1].T).square()for j in range(d))
    Lap=(1-H.square())*((2*sum(z[add(zero,j)]for j in range(d)))@par[:,:-1].T-2*H*D)
    return torch.stack([A,torch.cat([Lap,torch.zeros_like(H[:,:1])],1)])
def jet(X,par,c,mode,n=8):
    """d/dx_i tanh(v)=(1-tanh(v)^2) d/dx_i v. Coefficients contain inverse factorials."""
    d=X.shape[1];zero=(0,)*d
    z=argument(X,mode,n)
    args={};val={};slope={}
    # Keep only high even derivatives needed by the repeated Laplacian.
    indices=[k for k in keys(d,n)if sum(k)+sum(v%2 for v in k)<=n]
    needed=set(j for k in indices for j,_ in parts(k))
    for k in sorted(needed,key=sum):
        args[k]=z[k]@par[:,:-1].T
        if k==zero:val[k]=torch.tanh(args[k]+par[:,-1])
        else:
            i=max(range(d),key=k.__getitem__)
            val[k]=sum(j[i]*args[j]*slope[r] for j,r in parts(k) if j[i])/k[i]
        if sum(k)<n:slope[k]=int(k==zero)-prod(val,val,k)
    out={k:val[k]@c[:-1]for k in indices}
    out[zero]+=c[-1]
    return out
def rhs(U,d,n):
    K=[k for k in keys(d,n) if sum(k)+sum(v%2 for v in k)<=n]
    sq={k:prod(U,U,k)for k in K}
    lap=lambda k:sum((k[j]+1)*(k[j]+2)*U[add(k,j)]for j in range(d))
    return {k:.0001*lap(k)+5*(U[k]-prod(sq,U,k))for k in K}
def rk4(U,h,d):
    addstage=lambda u,m:{k:U[k]+m*h*v for k,v in u.items()}
    a=rhs(U,d,6)
    b=rhs(addstage(a,.5),d,4)
    c=rhs(addstage(b,.5),d,2)
    g=rhs(addstage(c,1),d,0)
    z=(0,)*d
    return U[z]+h/6*(a[z]+2*b[z]+2*c[z]+g[z])
def bdf(history,h):
    d,c,b,a=history
    u,lap=10*a-20*b+15*c-4*d
    return (214*a[0]-234*b[0]+122*c[0]-25*d[0]+12*h*(.0001*lap+5*u*(1-u*u)))/77.
