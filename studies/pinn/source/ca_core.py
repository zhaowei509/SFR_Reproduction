"""Causal Attention on the periodic transport benchmarks, plain fully connected tanh.
Zhao, Xie & Chen, JCP 563, 115071. Method-of-lines targets and reference profiles
are never supplied to this solver. Transport tangent propagation is exact by the chain rule.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
pi=math.pi
def model(d,w,depth,typ,device):
    dims=[2*d+1]+[w]*depth+[1]
    net=nn.ModuleList([nn.Linear(p,q,device=device,dtype=typ) for p,q in zip(dims,dims[1:])])
    # Xavier normal initialization, all linear-layer parameters trainable.
    for l in net:
        nn.init.xavier_normal_(l.weight)
        nn.init.zeros_(l.bias)
    return net
def embed(X):
    return torch.cat([X[:,0:1],torch.stack([torch.sin(pi*X[:,1:]),torch.cos(pi*X[:,1:])],2).flatten(1)],dim=1)
def vel(X):
    s=torch.sin(pi*X[:,2])
    if X.shape[1]==4:s=s*torch.cos(pi*X[:,3])
    v=(.8+.25*s)*torch.sin(pi*X[:,1])
    y=torch.full_like(v,.35)
    return torch.stack([v,y]+([torch.full_like(y,-.25)] if X.shape[1]==4 else []),dim=1)
def flow(X):
    a=embed(X);v=vel(X)*pi
    b=torch.stack([a[:,2::2]*v,-a[:,1::2]*v],2).flatten(1)
    return a,torch.cat([torch.ones_like(X[:,:1]),b],dim=1)
def field(net,h):
    for i in range(len(net)-1):h=torch.tanh(net[i](h))
    return net[-1](h)[:,0]
def advect(net,a,b):
    for i in range(len(net)-1):
        a=torch.tanh(net[i](a))
        b=F.linear(b,net[i].weight)*(1-a*a)
    return F.linear(b,net[-1].weight)[:,0]
def initial(X):return torch.sin(pi*X[:,1])
def data(X,Y):
    return (embed(X),initial(X),*flow(Y))
def losses(err,ref,res,tr,eps=1000.,scale=1000.):
    loss0=torch.mean(err.square())
    rel0=torch.sqrt(loss0.detach()/torch.mean(ref.square()))
    wt=torch.exp(-eps*rel0*tr).detach()
    r=res.square()
    capital=torch.mean(wt*r)+scale*loss0
    return capital,torch.stack((capital.detach(),loss0.detach(),rel0,r.detach().mean(),torch.exp(-eps*rel0)))
def objective(net,batch,eps=1000.,scale=1000.):
    x,ref,a,b=batch
    err=field(net,x)-ref
    res=advect(net,a,b)
    return losses(err,ref,res,a[:,0],eps,scale)
def sample(d,seed,idraw,dev,typ,n0=0,nr=0):
    rng=np.random.default_rng([seed,8422,idraw])
    n=64 if d==2 else 32
    if not n0:
        g=np.linspace(-1.,1.,n)
        X=np.stack(np.meshgrid(*([g]*d),indexing='ij'),-1).reshape(-1,d)
        X=np.vstack([X,rng.uniform(-1.,1.,size=({2:10000,3:20000}[d],d))])
    else:X=rng.uniform(-1.,1.,size=(n0,d))
    Y=rng.uniform(-1.,1.,size=(nr or {2:51200,3:76800}[d],d+1))
    Y[:,0]=(1+Y[:,0])*.5
    return torch.as_tensor(np.column_stack([np.zeros(len(X)),X]),device=dev,dtype=typ),torch.as_tensor(Y,device=dev,dtype=typ)
def minibatch(pool,sizes):
    a,b,c,d=pool
    i=torch.randint(len(a),(sizes[0],),device=a.device)
    j=torch.randint(len(c),(sizes[1],),device=a.device)
    return tuple(z.index_select(0,w) for z,w in [(a,i),(b,i),(c,j),(d,j)])
def autograd_res(net,Y):
    T=Y.detach().clone().requires_grad_()
    u=field(net,embed(T))
    der=torch.autograd.grad(u.sum(),T,create_graph=True)[0]
    return der[:,0]+(der[:,1:]*vel(T)).sum(1)
def check(d,depth,device='cuda'):
    torch.manual_seed(3244)
    X,Y=sample(d,61242,0,device,torch.float64,68,151)
    net=model(d,35,depth,torch.float64,device)
    x,target,a,b=data(X,Y)
    r=advect(net,a,b)
    v=autograd_res(net,Y)
    np.testing.assert_allclose(r.detach().cpu(),v.detach().cpu(),rtol=0,atol=1e-12)
    batch=x,target,a,b
    # Scale epsilon only for this random-initialization test to exercise nonzero residual weights.
    val,sta=objective(net,batch,1.5,2.5)
    err=field(net,embed(X))-initial(X)
    weights=torch.exp(-1.5*(err.detach().norm()/initial(X).norm())*Y[:,0])
    cost=2.5*err.square().mean()+(weights*v*v).mean()
    torch.testing.assert_close(val,cost,atol=2.e-13,rtol=2.e-13)
    grad1=torch.autograd.grad(val,tuple(net.parameters()))
    grad2=torch.autograd.grad(cost,tuple(net.parameters()))
    gap=max(float((p-q).abs().max())for p,q in zip(grad1,grad2))
    assert gap<1.e-11
    u=field(net,embed(Y))
    Yb=Y.clone();Yb[:,1:]+=2
    assert float((field(net,embed(Yb))-u).abs().max())<1e-12
    x=Y.detach().cpu().numpy()
    s=np.sin(pi*x[:,2])*(np.cos(pi*x[:,3]) if d==3 else 1.)
    vals=np.column_stack([(.8+.25*s)*np.sin(pi*x[:,1]),np.full(len(x),.35)]+([np.full(len(x),-.25)]if d==3 else []))
    np.testing.assert_allclose(vel(Y).cpu().numpy(),vals,atol=3.e-15,rtol=0)
    return dict(gradient=gap,tangent=float((r.detach()-v.detach()).abs().max()))
