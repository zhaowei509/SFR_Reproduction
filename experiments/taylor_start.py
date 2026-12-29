"""A numerical RK4 start for one-dimensional periodic tanh features.

Represent a scalar function by the coefficients u^(j)(x)/j! for j <= 8.
A second-order differential operator consumes two orders in each RK stage.
This module knows neither reference data nor the selector.
"""
import math
import torch

@torch.no_grad()
def feature_jet(x,omega,w,b,c,d,order=8):
    """Return (order+1,nx,1). x is (nx,1), omega=(1,number of harmonics)."""
    theta=x@omega
    s,co=theta.sin(),theta.cos()
    z=torch.cat((s,co),dim=1)
    dz=torch.cat((co*omega,-s*omega),dim=1)
    omega2=torch.cat([omega,omega],dim=1)**2
    g=[z,dz]
    for k in range(2,order+1):
        g.append(-g[k-2]*omega2/((k-1)*k))
    pars=[p@w.T for p in g[:order+1]]
    pars[0]+=b
    h=[pars[0].tanh()]
    slopes=[1-h[0]*h[0]]
    for k in range(1,order+1):
        # h'=g'(1-h^2). Division by k converts h'_{k-1} into h_k.
        rhs=pars[1]*slopes[k-1]
        for i in range(2,k+1):
            rhs=rhs+(i*pars[i])*slopes[k-i]
        h.append(rhs/k)
        if k<order:
            slope=-2*h[0]*h[k]
            for i in range(1,k):
                slope=slope-h[i]*h[k-i]
            slopes.append(slope)
    out=torch.stack([v@c.reshape(-1,1) for v in h])
    out[0]+=d
    return out

def multiply(a,b,n):
    return torch.stack([(a[:k+1]*b[:k+1].flip(0)).sum(dim=0) for k in range(n)])

def operator_jet(a,eq,nu):
    n=len(a)-2
    f=torch.stack([(nu*(j+1)*(j+2))*a[j+2] for j in range(n)])
    if eq=='bur1d':
        ux=torch.stack([(j+1)*a[j+1] for j in range(n)])
        return f-multiply(a,ux,n)
    if eq=='ac1d':
        return f+5*(a[:n]-multiply(a,multiply(a,a,n),n))
    if eq=='adv1d':
        return -torch.stack([(j+1)*a[j+1] for j in range(n)])
    raise ValueError(eq)

@torch.no_grad()
def rk_step(u,dt,eq,nu):
    if len(u)!=9: raise ValueError('an eighth-order spatial Taylor expansion is required')
    k1=operator_jet(u,eq,nu)
    k2=operator_jet(u[:7]+dt/2*k1,eq,nu)
    k3=operator_jet(u[:5]+dt/2*k2,eq,nu)
    k4=operator_jet(u[:3]+dt*k3,eq,nu)
    return u[0]+(dt/6)*(k1[0]+2*k2[0]+2*k3[0]+k4[0])

@torch.no_grad()
def rk_model(data,model,dt,eq,nu,chunk=512):
    omega=model.ffn.lin.weight.T
    h=model.nets.nets[0]; o=model.nets.outlayer
    return torch.cat([rk_step(feature_jet(x,omega,h.weight,h.bias,o.weight,o.bias),dt,eq,nu)
                      for x in data.split(chunk)])

def test(device):
    import json
    torch.set_num_threads(1)
    torch.manual_seed(130129)
    spec=dict(device=device,dtype=torch.float64)
    reports=[]
    def grad(u):
        return torch.autograd.grad(u,x,torch.ones_like(u),create_graph=True)[0]
    for r in (1.,8.,20.):
        omega=torch.tensor([[math.pi,2*math.pi]],**spec)
        x=torch.linspace(-1,1,13,**spec)[:,None].requires_grad_()
        w=(2*torch.rand(23,4,**spec)-1)*r
        b=torch.randn(23,**spec)
        c=torch.randn(1,23,**spec)/23
        d=torch.randn(1,**spec)/23
        q=x@omega; z=torch.cat([q.sin(),q.cos()],1)
        u=(z@w.T+b).tanh()@c.T+d
        exact=[u]
        for k in range(1,9): exact.append(grad(exact[-1])/k)
        exact=torch.stack([v.detach() for v in exact])
        a=feature_jet(x,omega,w,b,c,d)
        rel=[float(torch.linalg.vector_norm(a[j]-exact[j])/torch.linalg.vector_norm(exact[j])) for j in range(9)]
        if max(rel)>2e-11: raise AssertionError(rel)
        for eq,nu,dt in [('bur1d',.01/math.pi,1.e-4),('ac1d',1.e-4,.001),('adv1d',0.,.001)]:
            def f(v):
                ux=grad(v)
                if eq=='bur1d': return nu*grad(ux)-v*ux
                if eq=='ac1d': return nu*grad(ux)+5*v-5*v**3
                return -ux
            k1=f(u); k2=f(u+dt/2*k1); k3=f(u+dt/2*k2); k4=f(u+dt*k3)
            ad=(u+(dt/6)*(k1+2*k2+2*k3+k4)).detach()
            y=rk_step(a,dt,eq,nu)
            err=float(torch.max(abs(y-ad)))
            torch.testing.assert_close(y,ad,rtol=2.e-12,atol=2.e-14)
            reports.append(dict(equation=eq,scale=r,jet_rel=rel,rk_max_abs=err))
    print(json.dumps(dict(torch=torch.__version__,device=device,tests=reports),indent=1))

if __name__=='__main__':
    import sys
    test('cuda' if '--cuda' in sys.argv else 'cpu')
