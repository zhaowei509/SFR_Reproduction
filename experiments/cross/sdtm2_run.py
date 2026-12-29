"""Run a finite SDTM plan for the 2D Allen--Cahn problem. Field time is stored as t/T."""
import sys,os,json,time,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sdtm_run as driver
from sdtm_run import P,torch,np,here,threadpool_limits
from sdtm2_omp import setup,layers,jet
import ac2_truth

def parameters(name,problem='ac2',net='tanh',arm='omp',seed=160101,width=500,**kw):
    assert net in ('tanh','gaussian','ms') and problem=='ac2'
    p=dict(id=name,problem=problem,net=net,arm=arm,seed=seed,width=width,n=4000,harmonics=2,
           r=1,K=min(200,round(.4*width)),keep=.6,tau=1.e-16,gap=25,sigma=.05,
           backend='reduced',steps=5000,eval_n=128**2)
    assert not set(kw)-set(p)
    p.update(kw)
    return p

class Fields(driver.Record):
    def on_train_begin(self):
        self.start=time.perf_counter()
        n=math.isqrt(self.p['eval_n'])
        x=self.trainer.X.new_tensor(-1+(np.arange(n)+.5)*2/n)
        self.X=torch.stack(torch.meshgrid(x,x,indexing='ij'),2).reshape(-1,2)
        self.grid=driver.stamp(self.trainer.X.detach().cpu().numpy())

    def on_eval_begin(self):
        super().on_eval_begin()
        if self.trainer.t==0:self.initial=self.initial+'-'+self.grid
        self.states[-1][0]/=10.

def score(p,data):
    y=ac2_truth.truth().reshape(101,-1)
    u=data['u']
    assert u.shape==y.shape and np.allclose(data['states'][:,0],np.arange(101)/100,rtol=0,atol=1e-14)
    d=np.linalg.norm(y-u,axis=1);r=np.linalg.norm(y,axis=1)
    v=d/r
    wt=np.ones(len(v));wt[[0,-1]]=.5
    return dict(est=float(np.sqrt((wt@d**2)/(wt@r**2))),peak=float(max(v)),final=float(v[-1]),
                at_peak=int(np.argmax(v)),maxabs=float(np.abs(y-u).max()),errors=v.tolist())

def check(device='cpu',brief=False):
    d=here/'short_grid'
    d.mkdir(exist_ok=True)
    tests={}
    nets=['tanh']if brief else ['tanh','gaussian','ms']
    for net in nets:
        p=parameters('validate2_'+net,net=net,n=128,width=40,K=14,gap=3,tau=0.,eval_n=32**2)
        row,raw,tr=driver.run(d,p,device,steps=6)
        assert row['step']==6 and [z[0]for z in row['events']]==[1,4]
        x=tr.X
        y=tr.model(x)
        dx=torch.autograd.grad(y.sum(),x,create_graph=True)[0]
        lap=sum(torch.autograd.grad(dx[:,i].sum(),x,retain_graph=True)[0][:,i:i+1] for i in (0,1))
        feat=tr.basis[1]@layers(tr.model)[1].weight.T
        with torch.no_grad():
            j=jet(tr.model,x,n=3)
        # Total order two has coefficients (0,2),(1,1),(2,0).
        diff=lambda u,v:float((u.detach()-v.detach()).abs().max()/(1+v.detach().abs().max()))
        errs=[diff(feat,lap),diff(2*j[3]+2*j[5],lap),diff(j[0],y)]
        assert max(errs)<1.e-8,errs
        a,b,c,g=reversed(tr.models)
        v=10*a-20*b+15*c-4*g
        u,l=v.split(1,1)
        f=.01*l-u**3+u
        t=(214*a[:,:1]-234*b[:,:1]+122*c[:,:1]-25*g[:,:1]+120/p['steps']*f)/77
        dB=diff(t,tr.target)
        assert dB<1e-12,dB
        tests[net]=dict(lap=errs[0],jet_lap=errs[1],value=errs[2],bdf=dB)
    return tests

def bind():
    # Reuse the one-dimensional runner's accounting, stop conditions and file format.
    # Bind the callbacks locally in this process. No SDTM files are changed.
    import sdtm_check
    driver.parameters=parameters
    driver.Record=Fields
    driver.score=score
    driver.setup=setup
    sdtm_check.check=check

if __name__=='__main__':
    bind()
    with threadpool_limits(limits=1):
        if sys.argv[1]=='check':print(json.dumps(check(sys.argv[2]),indent=1))
        else:driver.main(sys.argv[1])
