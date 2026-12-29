"""SDTM extension. Inherit the training loop, FFT branch, linear solver and refit.
Only the representation cache and the OMP column ordering are specialized here.
"""
from pathlib import Path
import sys,os,time,math,logging
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent)]
from types import SimpleNamespace
import numpy as np
import torch
from fast_trainer import configure,P
from src.models.model import PeriodicMSDNN,PeriodicDNN
from src.core.sdtm.temporal_dis import TemporalEST
from src.core.sdtm.pde import example
from src.core.sdtm.pde.pde import PDE
from taylor_start import operator_jet
from features import nonlinear
from select_cols import select

def layers(model):
    net=model.nets
    if isinstance(model,PeriodicMSDNN):
        assert len(net.nets)==2
        return net.nets[-1],net.out
    return net.nets[-2],net.outlayer

def hidden(model,x,order):
    """Chain rule on SDTM's own parameters. Return Taylor coefficients of last hidden units."""
    f=model.ffn
    w=f.lin.weight.T
    u=f(x);s,c=u.chunk(2,dim=1)
    z=[u,torch.cat((w*c,-w*s),1)]
    w2=-w.repeat(1,2).square()
    for i in range(2,order+1):z.append(z[i-2]*w2/((i-1)*i))
    ms=isinstance(model,PeriodicMSDNN)
    net=model.nets
    stack=net.nets if ms else net.nets[::2]
    kind='tanh' if isinstance(model.act,torch.nn.Tanh) else 'gauss'
    for j,layer in enumerate(stack):
        if ms and j==0:
            a=[(v@layer.weight.T)*net.a for v in z]
            a[0]+=layer.bias
        else:a=[layer(z[0])]+[v@layer.weight.T for v in z[1:]]
        z=nonlinear(a,kind)
        if ms and j==0:z=[v/net.a for v in z]
    return z

class LastLayer(P.PairedSelector):
    """SDTM's ImprovedFeaturePoolEvolverFused, acting on the final hidden layer."""
    def __init__(self,kw,arm,seed,solver,backend):
        super().__init__(kw,arm,seed)
        self.solver=solver
        self.native=self.omp_solver
        self.selector_seconds=0.
        if arm=='omp' and backend=='reduced':self.omp_solver=self.compressed

    def _extract_single_hidden_layer(self,model):
        return layers(model)

    def compressed(self,dictionary,target,n_nonzero,tol=None,normalize_columns=True,initial_support=None):
        kind,Q,R=self.solver._factor
        if kind!='qr':
            return self.native(dictionary,target,n_nonzero,tol=tol,normalize_columns=normalize_columns,
                               initial_support=initial_support)
        m=R.shape[1]-1
        assert dictionary is self.solver._augmented and normalize_columns and initial_support==[m]
        t=time.perf_counter()
        y=Q.T@target
        ids=select(R.cpu().numpy(),y[:,0].cpu().numpy(),n_nonzero-1)
        self.selector_seconds+=time.perf_counter()-t
        return SimpleNamespace(support=[m]+ids.tolist(),residual_norm=None)

def rhs(eq,j,velocity,nu):
    if eq=='bur1d':return nu*j[:,2:3]-j[:,0:1]*j[:,1:2]
    if eq=='ac1d':return nu*j[:,2:3]-5*j[:,0:1]**3+5*j[:,0:1]
    if eq=='adv1d':return -velocity*j[:,1:2]
    raise ValueError(eq)

class Cached(P.OptimizedTrainer):
    """Point values, unit interior weights and periodic encoding. Fixed sampling grid."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        assert self.pde.stepper.method=='bdf4-2' and self.pde.spatial_dis=='ex-bdf4-2'
        assert self.startup_kw['method']=='rk4' and not self.loss_fn.adapt_scale
        assert list(self.loss_fn.scale)==[1,0] and self.linear_solver.cache and self.epoches==1
        self.X=self.traindata.data['in'].detach().clone().requires_grad_(True)
        self.eq=self.pde.pdetype
        op=self.pde.eq
        self.nu=float(getattr(op,'nu',getattr(op,'epsilon',0.)))
        self.speed=getattr(op,'v',1.)
        self.temp=TemporalEST(method=self.pde.stepper.method)
        self.diagnostics_kw['refresh']=False
        self.timer=dict(startup=0.,basis=0.,refresh=0.)
        self.changes=[];self.fft_checks=0
        self._basis=None

    def sync(self):
        if self.X.is_cuda:torch.cuda.synchronize(self.X.device)
        return time.perf_counter()

    @torch.no_grad()
    def gen_CoefMatrix(self,loss_fn=None,model=None,**kw):
        # SDTM supervision is linear in the output layer. Zero-weight boundary rows vanish.
        assert loss_fn is None and model is self.model
        if model.jacobian is None or model.jacobian is not self._basis:
            start=self.sync()
            h,hx,hxx=hidden(model,self.X,2)
            self.basis=h,hx,2*hxx
            model.jacobian=torch.cat((h,torch.ones_like(self.X)),1)
            self._basis=model.jacobian
            self.timer['basis']+=self.sync()-start
        self.target=self.pde.label(self.X,model)
        return model.jacobian,self.target

    @torch.no_grad()
    def compute_loss(self,loss_fn=None):
        self.value=layers(self.model)[1](self.basis[0])
        return self.loss_fn.criterion(self.value,self.target)

    def iteration(self,*a,**kw):
        freq=self.adapt_kw.get('adapt')=='freq' and self.t>0
        if freq and self.trainloss[-1]>(self.tol/100)**2:self.fft_checks+=1
        previous=getattr(self,'coef_init',1)
        super().iteration(*a,**kw)
        if freq and self.coef_init!=previous:self.changes.append((self.t,float(self.coef_init)))

    def maybe_refresh_features(self,log=True):
        if not self.feature_evolver.should_refresh(self.t,current_loss=self.trainloss[-1]):
            return super().maybe_refresh_features(log=log)
        tic=self.sync()
        info=super().maybe_refresh_features(log=log)
        self.timer['refresh']+=self.sync()-tic
        return info

    @torch.no_grad()
    def _rk(self):
        """The SDTM RK4 stepper acts on Taylor coefficients, with two orders consumed per stage."""
        m=self.model;out=layers(m)[1]
        u=[]
        for x in self.X.split(512):
            z=hidden(m,x,8)
            u.append(torch.stack([out(z[0])]+[v@out.weight.T for v in z[1:]]))
        jet=torch.cat(u,1)
        def stage(x,unused,y):
            k=operator_jet(y,self.eq,self.nu)
            if self.eq=='adv1d':
                if self.variable:
                    k=torch.stack([sum(self.vel[i]*k[j-i]for i in range(j+1))for j in range(len(k))])
                else:k=k*self.speed
            return torch.cat((k,torch.zeros_like(y[-2:])))
        return self.pde.stepper._rk4_step(self.X,lambda x:None,lambda x:jet,stage)[0]

    @torch.no_grad()
    def _bdf(self):
        a,b,c,d=reversed(self.models)
        v=self.temp(None,a,u_former2=b,u_former3=c,u_former4=d)
        du=rhs(self.eq,v,self.speed,self.nu)
        return self.pde.stepper.step(self.X,lambda x:None,lambda x:a[:,:1],lambda x:b[:,:1],
            lambda x:c[:,:1],lambda x:d[:,:1],lambda *a,**kw:du)

    @torch.no_grad()
    def update_model(self):
        if self.t>=self.expected_steps:return
        c=layers(self.model)[1].weight.T
        self.models.append(torch.cat((self.value,self.basis[1]@c,self.basis[2]@c),1))
        if self.t<3:
            tic=self.sync()
            self.next_target=self._rk()
            self.timer['startup']+=self.sync()-tic
        else:
            self.next_target=self._bdf()

    def multi_step(self,method='lstsq',**kw):
        # The frequency branch requests a separate 4097-point grid. For all FFT cases
        # this coincides with the training grid, so both fits see one identical target.
        self.pde.label=lambda *a,**kw:self.next_target
        self.iteration(method=method,**kw)

def transport_example(pdecoef,t_init=0,spatial_dis=None):
    ic=lambda x:torch.sin(torch.pi*x[...,0:1])
    pde=PDE('adv1d',pdecoef,ic=ic,spatial_dis=spatial_dis)
    return lambda x:x[...,0:0],{'bc':'periodic'},pde

def setup(p,out,rec,device='cuda',steps=None):
    eq=p['problem'];seed=p['seed'];arm=p['arm'];net=p['net'];width=p['width']
    dt=1./p['steps'];T=1. if steps is None else steps*dt
    cfg=configure(arm,seed,p['id'],out,problem='smooth_ac'if eq=='ac' else 'burgers',
                  width=width,n=p['n'],dt=dt,T=T,gap=1 if steps is not None else p['steps']//100,
                  K=p['K'],keep=p['keep'],sigma=p['sigma'],min_gap=p['gap'],r=p['r'],
                  tau=p['tau'],fft_tol=p['fft_tol'])
    if eq=='transport':
        example.compflow=transport_example
        cfg.set('pde.type','compflow')
    elif eq=='advection':
        cfg.set('pde.type','adv1d2')
        cfg.set('pde.adv1d2',dict(v=1.,w=[1.,8.]))
        cfg.set('pde.adv1d',dict(v=1.))
    elif eq not in ('burgers','ac'):raise ValueError(eq)
    cfg.set('common.device','cuda:0' if device=='cuda' else device)
    cfg.set('optim.adapt_kw.rmax',p['cap'])
    cfg.set('model.act','gaussian' if net=='gaussian' else 'tanh')
    cfg.set('model.layers',[1,4,16,width,1] if net in ('ms','deep')else [1,4,width,1])
    if net=='ms':
        cfg.set('model.type','periodicmsdnn')
        cfg.set('model.aux_kw.ms.n',4)
    P.set_seed(seed)
    tr=P.get_trainer(cfg,Trainer=Cached,callbacks=P.CallbackList([rec]))
    logging.getLogger().setLevel(logging.WARNING)
    tr.variable=eq=='transport'
    if tr.variable:
        tr.vel=[(1.5*math.pi**k/math.factorial(k))*torch.sin(math.pi*tr.X.detach()+k*math.pi/2)for k in range(7)]
        tr.speed=tr.vel[0]
    if arm=='fft':
        a=torch.linspace(-1,1,4097,device=tr.device,dtype=tr.X.dtype).view(-1,1)
        assert torch.equal(tr.X,a)
    if arm in ('omp','coef','random'):
        tr.feature_evolver=LastLayer(dict(cfg.optim.adapt_kw.omp),arm,seed,tr.linear_solver,p['backend'])
    return tr
