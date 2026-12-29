"""Scaled Taylor coefficients on a periodic domain. The last hidden layer is mutable."""
import math
import numpy as np
import torch

def activate(g,kind):
    if kind=='tanh':
        return g.tanh()
    if kind=='gauss':
        return (-.5*g.square()).exp()
    raise ValueError(kind)

def nonlinear(a, kind):
    """List of arrays of Taylor coefficients. No automatic differentiation in the solver."""
    z=[activate(a[0],kind)]
    if len(a)<2:return z
    if kind=='tanh':
        # z' = a'(1-z^2)
        slope=[1-z[0].square()]
        for k in range(1,len(a)):
            z.append(sum((j*a[j])*slope[k-j] for j in range(1,k+1))/k)
            if k+1<len(a):slope.append(-sum(z[i]*z[k-i] for i in range(k+1)))
    else:
        # z' = -a' a z
        prod=[a[0]*z[0]]
        for k in range(1,len(a)):
            z.append(-sum((j*a[j])*prod[k-j] for j in range(1,k+1))/k)
            if k+1<len(a):prod.append(sum(a[i]*z[k-i] for i in range(k+1)))
    return z

def fourier(x,order):
    """For a pair (x,y), differentiation is with respect to x only."""
    if x.ndim==1:
        freq=x.new_tensor([math.pi,2*math.pi])
        theta=x[:,None]*freq
    else:
        assert x.ndim==2 and x.shape[1]==2
        freq=x.new_tensor([math.pi,0.])
        theta=x*math.pi
    s,c=theta.sin(),theta.cos()
    f=[torch.cat((s,c),1)]
    if order:
        f.append(torch.cat((c*freq,-s*freq),1))
        f2=-freq.repeat(2)**2
        for k in range(2,order+1):f.append(f[k-2]*f2/(k*(k-1)))
    return f

def affine(z,P):
    w=P[:,:-1].T
    return [z[0]@w+P[:,-1]]+[f@w for f in z[1:]]

class Map:
    def __init__(self,net,seed,device):
        assert net in ('tanh','gauss','skip')
        self.net=net
        self.kind='tanh' if net=='skip' else net
        self.d=4
        self.first=None
        if net=='skip':
            self.d+=8
            self.first=draw(8,4,1.,seed,0,device,stream=7)

    def inputs(self,x,order):
        f=fourier(x,order)
        if self.first is None:return f
        h=nonlinear(affine(f,self.first),'tanh')
        return [torch.cat((a,.5*b),dim=1) for a,b in zip(f,h)]

    def matrices(self,f,P):
        """Feature values and first two ordinary derivatives, excluding the constant."""
        a,v,w=affine(f[:3],P)
        z=activate(a,self.kind)
        if self.kind=='tanh':
            s=1-z*z
            return z,s*v,s*(2*w-2*z*v*v)
        return z,-a*z*v,z*((a*a-1)*v*v-2*a*w)

    def evaluate(self,f,P,c):
        return activate(affine(f[:1],P)[0],self.kind)@c[:-1]+c[-1]

    def jet(self,x,P,c,block=1024):
        order=8
        out=[]
        for xx in x.split(block):
            z=nonlinear(affine(self.inputs(xx,order),P),self.kind)
            rows=[zz@c[:-1] for zz in z]
            rows[0]+=c[-1]
            out.append(torch.stack(rows))
        return torch.cat(out,1)

def draw(m,d,r,seed,step,device,stream=0):
    gen=np.random.default_rng([seed,stream,step])
    p=np.column_stack((gen.uniform(-r,r,(m,d)),gen.normal(size=m)))
    return torch.as_tensor(p,dtype=torch.float64,device=device)

class Problem:
    def __init__(self,name):
        assert name in ('burgers','ac','transport','shear')
        self.name=name
        self.steps={'burgers':10000,'ac':1000,'transport':2000,'shear':800}[name]
        self.nu={'burgers':.01/math.pi,'ac':.0001}.get(name,0.)
        self.dim=2 if name=='shear' else 1

    def grid(self,n,device,cell=False):
        if self.dim==1 and not cell:
            return torch.linspace(-1.,1.,n,dtype=torch.float64,device=device)
        a=-1+(torch.arange(n,dtype=torch.float64,device=device)+(.5 if cell else 0))*2/n
        return a if self.dim==1 else torch.cartesian_prod(a,a)

    def init(self,x):
        if self.name=='shear':return (math.pi*x[:,0]).sin()
        a=math.pi*x
        if self.name=='burgers':return -a.sin()
        if self.name=='ac':return .5*a.sin()+.15*(2*a).sin()
        return a.sin()

    def velocity(self,x,order):
        if self.name=='shear':
            v=2*(math.pi*x[:,1]).sin()
            return [v]+[torch.zeros_like(v)]*order
        if self.name=='transport':
            a=math.pi*x
            return [(1.5*math.pi**k/math.factorial(k))*(a+k*math.pi/2).sin() for k in range(order+1)]
        return None

    def rhs(self,u,ux,uxx,velocity):
        if self.name=='burgers':return self.nu*uxx-u*ux
        if self.name=='ac':return self.nu*uxx+5*(u-u*u*u)
        return -velocity[0]*ux

    def rhs_jet(self,y,velocity):
        n=len(y)-2
        def mul(a,b):
            return torch.stack([sum(a[i]*b[j-i] for i in range(j+1)) for j in range(n)])
        ix=torch.arange(1,n+1,device=y.device,dtype=y.dtype)[:,None]
        u=y[:n];ux=ix*y[1:n+1];uxx=ix*(ix+1)*y[2:n+2]
        if self.name=='burgers':return self.nu*uxx-mul(u,ux)
        if self.name=='ac':return self.nu*uxx+5*(u-mul(mul(u,u),u))
        return -mul(velocity,ux)

    def rk(self,y,dt,velocity):
        assert len(y)==9
        k1=self.rhs_jet(y,velocity)
        k2=self.rhs_jet(y[:7]+(.5*dt)*k1,velocity)
        k3=self.rhs_jet(y[:5]+(.5*dt)*k2,velocity)
        k4=self.rhs_jet(y[:3]+dt*k3,velocity)
        return y[0]+(dt/6)*(k1[0]+2*k2[0]+2*k3[0]+k4[0])

    def bdf(self,h,dt,velocity):
        a,b,c,d=h
        v=10*a-20*b+15*c-4*d
        return (214*a[0]-234*b[0]+122*c[0]-25*d[0]+(12*dt)*self.rhs(*v,velocity))/77
