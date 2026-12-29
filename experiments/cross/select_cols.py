"""OMP on the reduced QR problem, and controls using the same sampling and refit."""
import numpy as np
import torch

def select(A,rhs,k,trace=False):
    """Twice orthogonalize. Use r_j = r_{j-1} - q_j (q_j^T r_{j-1}) without normal equations."""
    a=np.asfortranarray(A,dtype=np.float64)
    res=np.array(rhs,dtype=np.float64,copy=True)
    m=a.shape[1]-1
    assert k<=m and res.shape==(a.shape[0],)
    norms=np.sqrt(np.einsum('ij,ij->j',a,a))
    if not (np.isfinite(norms).all() and np.isfinite(res).all()):raise FloatingPointError('nonfinite selector')
    if (norms<=0).any():raise FloatingPointError('zero column')
    q=np.empty((len(res),k+1),order='F')
    inv=1/norms
    history=[]
    picked=[]
    index=m
    eps=np.finfo(float).eps
    for j in range(k+1):
        v=a[:,index].copy()
        if j:
            Q=q[:,:j]
            v-=Q@(Q.T@v)
            v-=Q@(Q.T@v)
        length=np.sqrt(v@v)
        if not (length>eps*max(1.,norms[index])):raise FloatingPointError('dependent selected column')
        v/=length
        q[:,j]=v
        res-=v*(v@res)
        inv[index]=0
        if trace:history.append(res@res)
        if j==k:break
        scores=np.abs(a.T@res)*inv
        index=int(np.argmax(scores))
        if scores[index]<=eps:break
        picked.append(index)
    ids=np.array(picked,dtype=np.int64)
    return (ids,np.array(history)) if trace else ids

def ordering(factor,b,c,proj,conf,step):
    k,seed=conf['K'],conf['seed']
    order=conf['arm']
    if order=='random':
        ids=np.random.default_rng([seed,2,step]).permutation(len(c)-1)[:k]
    elif order=='coef':
        ids=np.argsort(-abs(c[:-1]),kind='stable')[:k]
    elif order=='omp':
        if conf.get('selector','reduced')=='reduced':
            ids=select(factor.R.cpu().numpy(),proj.cpu().numpy(),k)
        else:
            rhs=np.r_[b.cpu().numpy(),np.zeros(len(c))]
            ids=select(factor.A.cpu().numpy(),rhs,k)
    else:raise ValueError(order)
    if len(ids)==0:raise FloatingPointError('empty selection')
    return ids

def offspring(old,c,ids,conf,step,extra=False):
    """Always use dense coefficients on the original dictionary. Copy in order."""
    assert len(set(ids))==len(ids) and np.min(ids)>=0 and np.max(ids)<len(old)
    selected=old[ids]
    ncopy=round(conf['keep']*len(ids))
    new_count=len(old)-ncopy
    score=np.abs(c[ids])
    if conf.get('weights','dense')=='uniform' or score.sum()==0:score=np.ones(len(ids))
    rng=np.random.default_rng([conf['seed'],1,step])
    j=rng.choice(len(ids),size=new_count,p=score/score.sum())
    parent=selected[j]
    sigma=conf['sigma']
    mutation=conf.get('mutation','normal')
    if mutation=='normal':
        scale=selected.std(0)
        fallback=np.maximum(1.e-3,old.std(0))
        scale=np.where(scale==0,fallback,scale)
        scale[-1]=max(scale[-1],fallback[-1])
        children=parent+sigma*rng.normal(size=parent.shape)*scale
    elif mutation=='dilate':
        # z' = s z + delta. All coordinates of a ridge share a single dilation.
        s=np.exp(sigma*rng.uniform(-1,1,size=(new_count,1)))
        children=parent*s
        children[:,-1]+=sigma*rng.normal(size=new_count)
    else:raise ValueError(mutation)
    result=np.vstack((selected[:ncopy],children))
    if not np.isfinite(result).all():raise FloatingPointError('nonfinite dictionary')
    return (result,j) if extra else result

def spectrum(b,tol,cap,dim,n):
    if dim==1:
        y=b[:-1]
        amp=2*torch.fft.rfft(y).abs()/len(y)
        amp[0]*=.5
        ix=torch.arange(len(amp),device=y.device)
    else:
        assert b.numel()==n*n and n%2==0
        amp=(2/(n*n))*torch.fft.fft2(b.reshape(n,n)).abs()
        a=torch.arange(n,device=b.device)
        a=torch.minimum(a,n-a)
        self_conj=((2*a)%n)==0
        amp*=1-.5*(self_conj[:,None]&self_conj[None,:]).to(b.dtype)
        ix=torch.maximum(a[:,None],a[None,:])
    high=int(torch.where(amp>tol,ix,0).amax())
    return min(cap,max(1.,high/(4*np.pi)))
