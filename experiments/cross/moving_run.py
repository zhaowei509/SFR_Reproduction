"""The original Burgers time stepper and operator with a constant mean in the initial data."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from shifted import speeds,shifted
import sdtm_run as runner
from sdtm_run import torch,np,here,threadpool_limits
import sdtm_check
ordinary_parameters=runner.parameters
ordinary_setup=runner.setup

def parameters(name,problem='move50',**opts):
    assert problem in speeds
    p=ordinary_parameters(name,problem='burgers',**opts)
    p['problem']=problem
    return p

def setup(p,out,rec,device='cuda',steps=None):
    base=dict(p,problem='burgers')
    tr=ordinary_setup(base,out,rec,device,steps)
    prev=tr.pde.ic
    a=speeds[p['problem']]
    tr.pde.ic=lambda x:a+prev(x)
    return tr

class MovingFields(runner.Record):
    def on_eval_begin(self):
        super().on_eval_begin()
        self.U[-1]-=speeds[self.p['problem']]

def score(p,raw):
    u=raw['u']
    v=shifted(p['problem'],p['eval_n'])
    assert u.shape==v.shape and np.allclose(raw['states'][:,0],np.arange(101)/100,atol=2e-14,rtol=0)
    d=np.linalg.norm(u-v,axis=1);r=np.linalg.norm(v,axis=1)
    e=d/r
    w=np.ones(101);w[[0,-1]]=.5
    return dict(est=float(np.sqrt(w@d**2/(w@r**2))),peak=float(max(e)),final=float(e[-1]),
                maxabs=float(abs(u-v).max()),errors=e.tolist(),at_peak=int(np.argmax(e)))

def check(device='cpu',brief=False):
    d=here/'short_moving'
    d.mkdir(exist_ok=True)
    summary={}
    for problem in (['move50'] if brief else ['move10','move50','move100']):
        p=parameters('trial_'+problem,problem=problem,net='tanh',arm='fixed',n=513,width=96)
        row,data,tr=runner.run(d,p,device,steps=6)
        x=tr.X
        a=speeds[problem]
        assert torch.allclose(tr.pde.ic(x),a-torch.sin(torch.pi*x))
        y=-np.sin(np.pi*(np.arange(4096)+.5)/2048-np.pi)
        init=float(abs(data['u'][0]-y).max())
        h,b,c,d0=reversed(tr.models)
        v=10*h-20*b+15*c-4*d0
        u=v[:,0]-a;ux=v[:,1];uxx=v[:,2]
        F=(.01/np.pi)*uxx-(a+u)*ux
        g=(214*(h[:,0]-a)-234*(b[:,0]-a)+122*(c[:,0]-a)-25*(d0[:,0]-a)+(12/p['steps'])*F)/77
        bdf=float((tr.target[:,0]-a-g).abs().max())
        assert bdf<5.e-14 and init<1.e-6,(bdf,init)
        summary[problem]=dict(init=init,bdf=bdf)
    return summary

def bind():
    runner.parameters=parameters
    runner.setup=setup
    runner.Record=MovingFields
    runner.score=score
    sdtm_check.check=check

if __name__=='__main__':
    bind()
    with threadpool_limits(limits=1):
        if sys.argv[1]=='check':print(json.dumps(check(sys.argv[2])))
        else:runner.main(sys.argv[1])
