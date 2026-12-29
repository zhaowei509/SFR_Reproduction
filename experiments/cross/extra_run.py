"""SDTM using two additional spatial operators. The training loss always uses values alone.
Solutions and analytic derivatives on the independent test grid are saved for evaluation.
"""
from pathlib import Path
import os,sys,math,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
if __name__=='__main__'and 'cpu' in sys.argv:os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sdtm_run as D
import sdtm_omp as S
import sdtm_check
from taylor_start import multiply
from sdtm_run import np,torch,layers,here,threadpool_limits
from extra_truth import fields,nu,rate,speed

old_setup=D.setup
old_run=D.run
old_parameters=D.parameters
old_jet=S.operator_jet
old_rhs=S.rhs
dx=[]
def parameters(name,problem='hj',**kw):
    assert problem in speed or problem=='hj'
    opts=dict(steps=10000 if problem=='hj'else 4000)
    p=old_parameters(name,problem='burgers',**{**opts,**kw})
    return dict(p,problem=problem)

def jet(a,eq,coeff):
    if eq not in speed and eq!='hj':return old_jet(a,eq,coeff)
    n=len(a)-2
    d=torch.stack([(j+1)*a[j+1] for j in range(n)])
    if eq=='hj':
        d2=torch.stack([(j+1)*(j+2)*a[j+2] for j in range(n)])
        return nu*d2-.5*multiply(d,d,n)
    return -speed[eq]*d+rate*(a[:n]-multiply(a,multiply(a,a,n),n))
def rhs(eq,v,c,coeff):
    if eq=='hj':return nu*v[:,2:3]-.5*v[:,1:2].square()
    if eq in speed:
        u=v[:,0:1]
        return -speed[eq]*v[:,1:2]+rate*u*(1-u.square())
    return old_rhs(eq,v,c,coeff)

def setup(p,out,rec,device='cuda',steps=None):
    # Share SDTM's periodic grid, solver and stepper. Assign the new IC and operator
    # before the initial fit. Both the startup and the multistep formulas call these.
    tr=old_setup(dict(p,problem='burgers'),out,rec,device,steps)
    tr.eq=p['problem']
    if tr.eq=='hj':tr.pde.ic=lambda x:torch.cos(torch.pi*x)/torch.pi
    else:tr.pde.ic=lambda x:torch.sin(torch.pi*x)
    return tr

class ExtraRecord(D.Record):
    @torch.no_grad()
    def on_eval_begin(self):
        super().on_eval_begin()
        tr=self.trainer
        vals=S.hidden(tr.model,self.X,1)[1]@layers(tr.model)[1].weight.T
        dx.append(vals.detach().cpu().numpy().ravel())

def metrics(u,y):
    e=np.linalg.norm(u-y,axis=1)
    b=np.linalg.norm(y,axis=1)
    q=e/b
    w=np.ones(101);w[0]=w[-1]=.5
    return dict(est=float(np.sqrt((w@e**2)/(w@b**2))),final=float(q[-1]),peak=float(q.max()),
                maxabs=float(np.abs(u-y).max()),at_peak=int(q.argmax()),errors=q.tolist())
def score(p,raw):
    v=fields(p['problem'],p['eval_n'])[0]
    assert np.allclose(raw['states'][:,0],np.arange(101)/100,atol=2e-14,rtol=0)
    return metrics(raw['u'],v)
def run(d,p,*args,**kw):
    dx.clear()
    r=old_run(d,p,*args,**kw)
    if isinstance(r,dict)and r['status']=='completed':
        v=np.array(dx)
        y=fields(p['problem'],p['eval_n'])[1]
        assert v.shape==y.shape and np.all(np.isfinite(v))
        file=d/(p['id']+'_dx.npy')
        np.save(file,v,allow_pickle=False)
        a=metrics(v,y)
        r.update(dx_sha=D.sha(file),dx_est=a['est'],dx_final=a['final'],dx_peak=a['peak'],
                 dx_err=np.linalg.norm(v-y,axis=1).tolist())
    return r

def check(device='cpu',brief=False):
    dest=here/'short_extra'
    dest.mkdir(exist_ok=True)
    result={}
    for eq in ('hj','front'):
        for net in (['tanh'] if brief else ['tanh','gaussian','ms']):
            p=parameters('check_'+eq+'_'+net,problem=eq,net=net,seed=914283,n=513,width=68,K=24,gap=3,tau=0.)
            row,raw,tr=D.run(dest,p,device,steps=6)
            assert row['step']==6 and [a[0]for a in row['events']]==[1,4]
            x=tr.X
            h,b,c,d=reversed(tr.models)
            v=10*h-20*b+15*c-4*d
            a=v[:,:1];ux=v[:,1:2];lap=v[:,2:3]
            if eq=='hj':
                f=.01/math.pi*lap-ux*ux/2
                ic=torch.cos(torch.pi*x)/torch.pi
            else:
                f=4*(a-a**3)-.5*ux
                ic=torch.sin(torch.pi*x)
            assert torch.equal(tr.pde.ic(x),ic)
            bdf=(214*h[:,:1]-234*b[:,:1]+122*c[:,:1]-25*d[:,:1]+(12./p['steps'])*f)/77
            delta=float((tr.target-bdf).abs().max())
            q=tr.X.new_tensor(-1+(np.arange(4096)+.5)/2048).reshape(-1,1).requires_grad_(True)
            y=tr.model(q)
            deriv=torch.autograd.grad(y.sum(),q)[0].detach().cpu().numpy().ravel()
            grad=float(abs(deriv-dx[-1]).max()/(1+abs(deriv).max()))
            assert delta<1e-12 and grad<2e-8,(delta,grad)
            with torch.no_grad():
                v=tr.model(tr.X).ravel()[:-1].cpu().numpy()
                tr_out=tr._rk().ravel().detach().cpu().numpy()[:-1]
            # Complete startup target recomputed by Fourier differentiation of a smooth fit.
            kk=2*np.pi*np.fft.fftfreq(len(v),d=2/len(v))
            k1=kk.copy();k1[len(v)//2]=0
            def op(u):
                t=np.fft.fft(u)
                du=np.fft.ifft(1j*k1*t).real
                if eq=='hj':return .01/np.pi*np.fft.ifft(-kk**2*t).real-du*du/2
                return 4*(u-u**3)-.5*du
            dt=1./p['steps']
            k=op(v);l=op(v+dt*k/2);m=op(v+dt*l/2);n=op(v+dt*m)
            diff=float(abs(tr_out-v-dt*(k+2*l+2*m+n)/6).max())
            assert diff<2e-7,(eq,net,diff)
            result[eq+'_'+net]=dict(bdf=delta,grad=grad,rk=diff)
    return result

def bind():
    D.setup=setup;D.Record=ExtraRecord;D.run=run;D.parameters=parameters;D.score=score
    S.operator_jet=jet;S.rhs=rhs;sdtm_check.check=check
if __name__=='__main__':
    bind()
    action,name=sys.argv[1:3]
    with threadpool_limits(limits=1):
        if action=='check':print(json.dumps(check(name),indent=1))
        else:
            if 'relative'in sys.argv[3:]:
                import residual_omp
                residual_omp.bind()
            if action=='cpu':
                import cpu_lane
                cpu_lane.main(name)
            elif action=='cuda':D.main(name)
            else:raise ValueError(action)
