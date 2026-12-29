"""Equation, initial data, spatial derivatives, integrator and symmetry checks."""
import math,itertools
import numpy as np
import torch
import acjet as jet
pi=math.pi
def ic(X):
    return np.prod(np.cos(pi*X),axis=1)*(-np.expm1(-np.sum(X**2,axis=1)))
def sym(X,mode):
    z=np.cos(np.pi*X)
    if mode=='cosine':return z
    if X.shape[1]==2:return np.c_[np.mean(z,axis=1),np.prod(z,axis=1)]
    p,q,r=z.T
    return np.column_stack([(p+q+r)/3,(p*q+p*r+q*r)/3,p*q*r])
def evalnet(X,P,c,mode):return np.tanh(sym(X,mode)@P[:,:-1].T+P[:,-1])@c[:-1]+c[-1]
def exact_scalar(u,t):
    return u*np.exp(5*t)/np.sqrt(1+u*u*np.expm1(10*t))
def preflight(d,mode,device='cpu'):
    gen=np.random.default_rng([88572,d])
    X=gen.uniform(-.85,.85,(9,d))
    P=gen.uniform(-.8,.8,(11,d+1));c=gen.normal(size=12)
    p=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    A=jet.cols(p(X),p(P),mode)
    val,lap=(A@p(c)).cpu().numpy()
    U=jet.jet(p(X),p(P),p(c),mode)
    zero=(0,)*d
    diff=np.max(abs(val-evalnet(X,P,c,mode)))
    assert diff<5.e-13
    # Compare with separate directional automatic differentiation.
    z=p(X).requires_grad_()
    co=torch.cos(pi*z)
    if mode=='cosine':f=co
    else:
        f=[co.mean(1),co.prod(1)]
        if d==3:f.insert(1,(co*co.roll(1,1)).mean(1))
        f=torch.stack(f,1)
    fn=torch.tanh(f@p(P[:,:-1].T)+p(P[:,-1]))@p(c[:-1])+p(c[-1])
    grad=torch.autograd.grad(fn.sum(),z,create_graph=True)[0]
    lap2=sum(torch.autograd.grad(grad[:,i].sum(),z,retain_graph=True)[0][:,i] for i in range(d))
    gap=max(abs(lap-lap2.detach().cpu().numpy()))
    assert gap<1.e-11
    torch.testing.assert_close(sum(2*U[jet.add(zero,i)]for i in range(d)),p(lap),rtol=1e-11,atol=1.e-10)
    # Complex-circle Taylor series with unrelated evaluation, including degree eight.
    # Each homogeneous polynomial is evaluated along three arbitrary lines.
    serieserr=0.
    for _ in range(3):
        v=gen.uniform(-1,1,X.shape)
        z=.045*np.exp(2j*pi*np.arange(48)/48.)
        coeff=np.fft.fft(np.array([evalnet(X+e*v,P,c,mode)for e in z]),axis=0)/len(z)
        for order in range(5):
            r=sum(q.cpu().numpy()*np.prod(v**k,axis=1) for k,q in U.items() if sum(k)==order)
            serieserr=max(serieserr,max(abs(coeff[order]-r*.045**order)))
        for j in range(d):
            e=np.eye(d)[j]
            z=.045*np.exp(2j*pi*np.arange(48)/48.)
            b=np.fft.fft(np.array([evalnet(X+u*e,P,c,mode)for u in z]),axis=0)/len(z)
            for s in range(9):
                serieserr=max(serieserr,max(abs(b[s]-U[jet.add(zero,j,s)].cpu().numpy()*.045**s)))
    assert serieserr<5.e-13
    # Independent constant-field test. RK4 and BDF local errors scale as h^5.
    u0=p(np.array([.13,-.28,.7]))
    rk=[];bdf=[]
    for h in [.02,.01,.005]:
        tmp={k:(u0 if sum(k)==0 else 0*u0) for k in U}
        sol=lambda t:u0*math.exp(5*t)/torch.sqrt(1+u0**2*math.expm1(10*t))
        run=jet.rk4(tmp,h,d)
        rk.append(float((run-sol(h)).abs().max()))
        history=[torch.stack([sol(j*h),0*u0]) for j in (-3,-2,-1,0)]
        bdf.append(float((jet.bdf(history,h)-sol(h)).abs().max()))
    assert min(rk[0]/rk[1],rk[1]/rk[2],bdf[0]/bdf[1],bdf[1]/bdf[2])>19,(rk,bdf)
    # Check both terms for the nonconstant network.
    eq=.0001*lap+5*(val-val**3)
    np.testing.assert_allclose(jet.rhs(U,d,6)[zero].cpu().numpy(),eq,rtol=0,atol=1.e-10)
    return dict(lap=gap,output=diff,series=serieserr,rk=rk,bdf=bdf)
if __name__=='__main__':
    torch.set_num_threads(1)
    for d in (2,3):
        for mode in ('sym','cosine'):print(d,mode,preflight(d,mode))
