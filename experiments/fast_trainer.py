"""Additional implementation for supplementary studies only.

Reuse the production selector, factorization, trigger, solver, probes and output routines.
Keep the first two x derivatives of each accepted state as well as the model. Only the
target evaluator changes. Re-evaluate from the historical models on any other grid.
"""
from pathlib import Path
from collections import deque
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paired as P
import numpy as np
import torch
from taylor_start import rk_model
from src.core.sdtm.pde import example
from src.core.sdtm.pde.pde import PDE
from src.tools.spatial_features_1d import SpatialFeatureCache1D, output_coefficients
from src.tools.linear_solve import require_finite

def smooth_ac(pdecoef,t_init=0,spatial_dis=None):
    if t_init!=0 or spatial_dis!='ex-bdf4-2':
        raise ValueError('smooth periodic AC only supports an explicit start from t=0')
    def ic(x):
        return .5*torch.sin(torch.pi*x[...,0:1])+.15*torch.sin(2*torch.pi*x[...,0:1])
    def diagnostic_mesh(x):
        # This dataset supplies only the locations for the legacy refresh probes.
        # The recorder evaluates on a different grid. No test values are supplied.
        return x[...,0:0]
    pde=PDE(pdetype='ac1d',stepper=None,pdecoef=pdecoef,ic=ic,spatial_dis=spatial_dis)
    return diagnostic_mesh,{'bc':'periodic'},pde

def configure(arm,seed,name,out,problem='burgers',**opts):
    cfg=P.case(arm,seed,name,out,**opts)
    if problem=='smooth_ac':
        example.ac1d=smooth_ac
        cfg.set('pde.type','ac1d')
        cfg.set('pde.ac1d',{'epsilon':1.e-4})
    elif problem!='burgers': raise ValueError(problem)
    if 'penalty' in opts:cfg.set('optim.weight',opts['penalty'])
    return cfg

def scale_components(w,co,v,info,sigma):
    """The conditional mean and variance are evaluated before looking at the offspring."""
    ids=info['elite_indices']
    p=info['mutation_plan']['exact_keep']
    m=len(w); ell=m-p
    weight=np.sum(w*w,axis=1)
    sub=weight[ids]
    scale=w[ids].std(axis=0)
    scale=np.where(scale>0,scale,np.maximum(w.std(axis=0),.001))
    tau2=sigma**2*scale**2
    scores=np.abs(co[ids]).astype('f').astype('d')
    if scores.sum()==0: scores[:]=1
    prob=scores/scores.sum()
    mean=prob@sub
    var=(prob@(sub-mean)**2+4*prob@((w[ids]**2)@tau2)+2*sum(tau2**2))*ell/m**2
    terms=[sub.mean()-weight.mean(),(sub[:p].sum()-p*sub.mean())/m,
           (mean-sub.mean())*ell/m,tau2.sum()*ell/m]
    predicted=float(sum(terms))
    observed=float(np.mean(np.sum(v**2,axis=1))-weight.mean())
    return dict(step=info['step'],before=float(weight.mean()),selection=float(terms[0]),
                copied=float(terms[1]),parent_weights=float(terms[2]),perturbation=float(terms[3]),
                expected=predicted,realised=observed,fluctuation=observed-predicted,variance=float(var))

class FastTrainer(P.TrackedTrainer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.cache=SpatialFeatureCache1D(max_grids=1)
        self.history=deque(maxlen=4)
        self.components=[]
        self.target_calls=0
        self.other_grids=0
        self.equation=self.pde.pdetype
        if self.equation not in ('bur1d','ac1d'): raise ValueError(self.equation)
        self.nu=float(self.pde.eq.nu if self.equation=='bur1d' else self.pde.eq.epsilon)
        if (self.pde.stepper.method!='bdf4-2' or self.pde.spatial_dis!='ex-bdf4-2' or
            self.startup_kw.get('method')!='rk4' or self.history_window!=4):
            raise ValueError('need explicit BDF4-2, RK4 and four states')
        self.xref=self.traindata.data['in'].detach().clone()
        self.telemetry=dict(engine='taylor8+stored_dx_dxx',components=self.components,
                            cache=self.cache.stats,query_counts=dict(training_grid=0,other_grid=0))

    @torch.no_grad()
    def states(self,model,x,cache):
        phi=cache.matrices(model,x)
        c=output_coefficients(model)
        s=torch.cat([p@c for p in phi],dim=1)
        require_finite(s,'value and spatial derivatives')
        return s

    def update_model(self):
        self.history.append(self.states(self.model,self.xref,self.cache))
        super().update_model()

    def _startup_step(self,data,model=None,**kw):
        if data.is_cuda: torch.cuda.synchronize(data.device)
        t=time.perf_counter()
        val=rk_model(data,self.models[-1],self.pde.stepper.dt,self.equation,self.nu)
        if data.is_cuda: torch.cuda.synchronize(data.device)
        self.startup_seconds+=time.perf_counter()-t
        self.startup_calls+=1
        return val

    def evaluate(self,history):
        a,b,c,d=history
        v=10*a-20*b+15*c-4*d
        f=self.nu*v[:,2:3]
        if self.equation=='bur1d':
            f=f-v[:,0:1]*v[:,1:2]
        elif self.equation=='ac1d':
            f=f-5*v[:,0:1]**3+5*v[:,0:1]
        return (12/77)*((214/12)*a[:,0:1]-(234/12)*b[:,0:1]+(122/12)*c[:,0:1]
                        -(25/12)*d[:,0:1]+self.pde.stepper.dt*f)

    @torch.no_grad()
    def fast_label(self,data,model=None,**kwargs):
        if torch.equal(data,self.xref):
            self.telemetry['query_counts']['training_grid']+=1
            rows=list(reversed(self.history))
        else:
            self.telemetry['query_counts']['other_grid']+=1
            cache=SpatialFeatureCache1D(max_grids=1)
            rows=[self.states(m,data,cache) for m in reversed(self.models)]
        return self.evaluate(rows)

    def multi_step(self,method='lstsq',**kw):
        if self.t<4: return super().multi_step(method=method,**kw)
        if method!='lstsq': raise ValueError(method)
        self.pde.label=self.fast_label
        return self.iteration(method=method,**kw)

    def maybe_refresh_features(self,log=True):
        if not self.feature_evolver.should_refresh(self.t,current_loss=self.trainloss[-1]):return None
        h,o=self.feature_evolver._extract_single_hidden_layer(self.model)
        w=h.weight.detach().cpu().numpy().copy()
        co=o.weight.detach().reshape(-1).cpu().numpy().copy()
        rep=super().maybe_refresh_features(log=log)
        self.components.append(scale_components(w,co,h.weight.detach().cpu().numpy(),
                                               rep,self.feature_evolver.mutation_scale))
        return rep
