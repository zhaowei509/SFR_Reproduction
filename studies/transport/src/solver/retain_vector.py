"""Original reduced OMP with the already computed residual also returned."""
import numpy as np
def prefix_res(A,y,limit):
    a=np.asfortranarray(A)
    v=y.copy()
    m=len(y)-1
    assert a.shape==(m+1,m+1) and limit>=0
    norm=np.sqrt(np.einsum('ij,ij->j',a,a))
    if not (np.isfinite(y).all() and np.isfinite(norm).all() and np.all(norm>0)):
        raise FloatingPointError('invalid reduced system')
    scale=1/norm
    Z=np.empty_like(a,order='F')
    order=[]
    index=m
    for j in range(m+1):
        z=a[:,index].copy()
        if j:
            B=Z[:,:j]
            z-=B@(B.T@z)
            z-=B@(B.T@z)
        length=np.sqrt(z@z)
        if not length>np.finfo(float).eps*max(1.,norm[index]):
            raise FloatingPointError('dependent column')
        z/=length
        Z[:,j]=z
        v-=z*(z@v)
        scale[index]=0.
        extra=float(v@v)
        if j==m or (j>0 and extra<=limit):break
        scores=np.abs(a.T@v)*scale
        scores[scale==0]=-1
        index=int(np.argmax(scores))
        order.append(index)
    return order,extra,v

