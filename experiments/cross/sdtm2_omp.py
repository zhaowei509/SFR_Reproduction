"""2D Allen--Cahn example (4.7) of SDTM on its own LHS dataset and periodic networks.

We cache the two quantities needed by the four-step method, u and its Laplacian.
For RK4 startup only, compute the bivariate Taylor expansion through order 8.
"""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sdtm_omp import Cached,P,LastLayer,PeriodicMSDNN,configure,layers,torch,np,example

def fourier(f,x):
    """Basis and its first derivatives, in the order in PeriodicFFNN."""
    a,b,c,d=f(x).chunk(4,1)
    h=f.lin1.weight.T
    k=f.lin2.weight.T
    return {(0,0):torch.cat((a,b,c,d),1),
            (1,0):torch.cat((-c,-d,a,b),1)*h.repeat(1,4),
            (0,1):torch.cat((-b,a,-d,c),1)*k.repeat(1,4),
            (1,1):torch.cat((d,-c,-b,a),1)*(h*k).repeat(1,4)}

def stack(model):
    return model.nets.nets if isinstance(model,PeriodicMSDNN) else model.nets.nets[::2]

def spatial(model,x):
    f=model.ffn
    q=fourier(f,x)
    u,ux,uy=q[0,0],q[1,0],q[0,1]
    lap=-u*(f.lin1.weight.T.square()+f.lin2.weight.T.square()).repeat(1,4)
    for i,layer in enumerate(stack(model)):
        scale=model.nets.a if i==0 and isinstance(model,PeriodicMSDNN) else 1.
        W=layer.weight.T
        a=(u@W)*scale+layer.bias
        ax,ay,la=[(z@W)*scale for z in (ux,uy,lap)]
        y=model.act(a)
        if isinstance(model.act,torch.nn.Tanh):
            p=1-y*y
            pp=-2*y*p
        else:
            p=-a*y
            pp=(a*a-1)*y
        u,ux,uy=y/scale,(p*ax)/scale,(p*ay)/scale
        lap=(p*la+pp*(ax*ax+ay*ay))/scale
    return u,lap

def orders(n):
    for k in range(n+1):
        for i in range(k+1):yield i,k-i
def parts(i,j):
    for a in range(i+1):
        for b in range(j+1):yield (a,b),(i-a,j-b)
def product(u,v,i,j):
    return sum(u[a]*v[b]for a,b in parts(i,j))

def jet(model,x,n=8):
    base=fourier(model.ffn,x)
    wx=-model.ffn.lin1.weight.T.square().repeat(1,4)
    wy=-model.ffn.lin2.weight.T.square().repeat(1,4)
    # z_ij is the spatial derivative divided by i!j!.
    z={(i,j):base[i%2,j%2]*wx**(i//2)*wy**(j//2)/(math.factorial(i)*math.factorial(j))
       for i,j in orders(n)}
    for depth,layer in enumerate(stack(model)):
        scale=model.nets.a if depth==0 and isinstance(model,PeriodicMSDNN) else 1.
        a={ij:(v@layer.weight.T)*scale for ij,v in z.items()}
        a[0,0]+=layer.bias
        y={(0,0):model.act(a[0,0])}
        slope={}
        for i,j in orders(n):
            if i+j:
                # Apply the Euler derivative x*d_x+y*d_y to y=psi(a).
                y[i,j]=sum((p[0]+p[1])*a[p]*slope[q] for p,q in parts(i,j)if p!=(0,0))/(i+j)
            if i+j<n:
                if isinstance(model.act,torch.nn.Tanh):
                    slope[i,j]=(1. if i+j==0 else 0.)-product(y,y,i,j)
                else:slope[i,j]=-product(a,y,i,j)
        z={ij:v/scale for ij,v in y.items()}
    out=layers(model)[1]
    v={ij:z[ij]@out.weight.T for ij in orders(n)}
    v[0,0]+=out.bias
    return torch.stack(list(v.values()))

def ac_jet(v,eps,order=8):
    r=dict(zip(orders(order),v))
    sq={ij:product(r,r,*ij) for ij in orders(order-2)}
    terms=[]
    for i,j in orders(order-2):
        lap=(i+2)*(i+1)*r[i+2,j]+(j+2)*(j+1)*r[i,j+2]
        terms.append(eps**2*lap+r[i,j]-product(r,sq,i,j))
    result=torch.zeros_like(v)
    result[:len(terms)]=torch.stack(terms)
    return result

class Plane(Cached):
    @torch.no_grad()
    def gen_CoefMatrix(self,loss_fn=None,model=None,**kw):
        assert model is self.model and loss_fn is None
        if model.jacobian is None or self._basis is not model.jacobian:
            start=self.sync()
            self.basis=spatial(model,self.X)
            model.jacobian=torch.cat((self.basis[0],torch.ones_like(self.X[:,:1])),1)
            self._basis=model.jacobian
            self.timer['basis']+=self.sync()-start
        self.target=self.pde.label(self.X,model)
        return model.jacobian,self.target

    @torch.no_grad()
    def _rk(self):
        y=torch.cat([jet(self.model,x) for x in self.X.split(500)],1)
        du=lambda x,m,prev:ac_jet(prev,self.pde.eq.epsilon)
        return self.pde.stepper._rk4_step(self.X,lambda x:None,lambda x:y,du)[0]

    @torch.no_grad()
    def _bdf(self):
        a,b,c,d=reversed(self.models)
        v=self.temp(None,a,u_former2=b,u_former3=c,u_former4=d)
        u,lap=v.split(1,1)
        du=self.pde.eq.epsilon**2*lap-u**3+u
        return self.pde.stepper.step(self.X,lambda x:None,lambda x:a[:,:1],lambda x:b[:,:1],
            lambda x:c[:,:1],lambda x:d[:,:1],lambda *a,**kw:du)

    @torch.no_grad()
    def update_model(self):
        if self.t>=self.expected_steps:return
        W=layers(self.model)[1].weight.T
        self.models.append(torch.cat((self.value,self.basis[1]@W),1))
        if self.t<3:
            tic=self.sync()
            self.next_target=self._rk()
            self.timer['startup']+=self.sync()-tic
        else:self.next_target=self._bdf()

def no_reference(pdecoef,t_init=0,spatial_dis=None):
    # Use the example function, initial data, operator and BC in the original source.
    # Avoid loading an interpolation table. The separate callback evaluates at cell centers.
    _,bc,pde=example.ac2d(pdecoef,t_init=t_init,spatial_dis=spatial_dis)
    return lambda x:x[...,0:0],bc,pde

def setup(p,out,rec,device='cuda',steps=None):
    seed=p['seed'];arm=p['arm'];net=p['net'];width=p['width']
    assert arm in ('omp','fixed','coef','random') and p['problem']=='ac2'
    dt=10./p['steps'];T=10. if steps is None else dt*steps
    cfg=configure(arm,seed,p['id'],out,width=width,n=p['n'],dt=dt,T=T,
        gap=1 if steps is not None else p['steps']//100,K=p['K'],keep=p['keep'],sigma=p['sigma'],
        min_gap=p['gap'],r=p['r'],tau=p['tau'])
    example.ac2_nomesh=no_reference
    cfg.set('pde.type','ac2_nomesh')
    cfg.set('pde.domain',[-1.,1.,-1.,1.,0.,T])
    cfg.set('pde.ac2d',dict(epsilon=.1))
    cfg.set('data.type','s2')
    cfg.set('data.method','lhs')
    cfg.set('data.mesh_test',9)
    cfg.set('common.device','cuda:0' if device=='cuda' else device)
    cfg.set('model.act','gaussian'if net=='gaussian'else 'tanh')
    head=[2,4*p['harmonics']]
    cfg.set('model.layers',head+([16]if net=='ms'else [])+[width,1])
    if net=='ms':
        cfg.set('model.type','periodicmsdnn')
        cfg.set('model.aux_kw.ms.n',4)
    P.set_seed(seed)
    tr=P.get_trainer(cfg,Trainer=Plane,callbacks=P.CallbackList([rec]))
    assert tr.pde.pdetype=='ac2d' and tr.pde.eq.epsilon==.1 and tr.X.shape==(p['n'],2)
    tr.variable=False
    if arm!='fixed':
        tr.feature_evolver=LastLayer(dict(cfg.optim.adapt_kw.omp),arm,seed,tr.linear_solver,p['backend'])
    return tr
