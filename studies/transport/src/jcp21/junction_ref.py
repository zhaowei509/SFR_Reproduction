"""Independent periodic heat-kernel quadrature, CPU double. Never imported to build time-stepping targets."""
from study import *
V=.015
G=.35
pi=np.pi
def grids(n,offset):
    ds=-1.+(np.arange(n)+offset)*2/n
    return np.stack(np.meshgrid(ds,ds,indexing='ij'),axis=-1).reshape(-1,2)
def initial(X):
    x,y=X.T*pi
    h=(np.cos(x)+np.cos(y)+G*np.cos(x+y))/(2*pi)
    hx=-(np.sin(x)+G*np.sin(x+y))/2
    hy=-(np.sin(y)+G*np.sin(x+y))/2
    return np.stack((h,hx,hy))
def kernel(grid,samples,t):
    z=grid[:,None]-samples[None,:]
    s=4*V*t
    val=np.zeros_like(z)
    dx=val.copy()
    for k in range(-2,3):
        d=z+2*k
        q=2/len(samples)*np.exp(-d*d/s)/np.sqrt(s*pi)
        val+=q;dx+=(-2*d/s)*q
    return val,dx
def heat(n,q,cross=False):
    S=grids(q,0.)
    T=grids(n,.5)
    h,hx,hy=initial(S).reshape(3,q,q)
    P=np.exp(-h/(2*V))
    field=[initial(T)]
    mass=grad=0.
    for k in range(1,101):
        K,D=kernel(T[::n,0],S[::q,0],k/100)
        mass=max(mass,float(max(abs(K.sum(1)-1.))))
        A=K@P
        W=A@K.T
        assert W.min()>0 and np.isfinite(W).all()
        a=-2*V*np.log(W)
        gx=K@(P*hx)@K.T/W
        gy=K@(P*hy)@K.T/W
        if cross:
            grad=max(grad,np.max(abs(gx+2*V*(D@P@K.T)/W)),np.max(abs(gy+2*V*(A@D.T)/W)))
        field.append(np.stack([a,gx,gy]).reshape(3,-1))
    return np.stack(field),float(mass),float(grad)
def checked(n=96):
    A,mass,_=heat(n,192)
    B,mass2,grad=heat(n,384,True)
    gap=np.max(abs(A-B),axis=(0,2))
    assert max(gap)<1e-11 and max(mass,mass2,grad)<1e-11
    a,gx,gy=B.reshape(101,3,n,n).transpose(1,0,2,3)
    assert max(np.max(abs(u-v.transpose(0,2,1))) for u,v in [(a,a),(gx,gy)])<1.e-12
    return B,dict(q=384,coarse=192,mass=max(mass,mass2),derivative=grad,grid_error=gap.tolist(),truth_sha=stamp(B))
if __name__=='__main__':
    with threadpool_limits(limits=1):print(checked()[1])
