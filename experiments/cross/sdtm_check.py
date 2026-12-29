"""Short integration tests against SDTM's own models and full-space OMP solver."""
from pathlib import Path
import sys,math,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sdtm_run import run,parameters,here,layers,torch,np,P
from threadpoolctl import threadpool_limits

def check(device='cpu',brief=False):
    d=here/'short_tests'
    d.mkdir(exist_ok=True)
    results={}
    cases=[('burgers','ms','omp'),('ac','tanh','omp')]
    if not brief:cases.extend([('ac','gaussian','omp'),('transport','tanh','omp'),
        ('advection','deep','omp'),('burgers','tanh','fixed'),('ac','ms','fft'),
        ('advection','gaussian','fft'),('burgers','tanh','omp')])
    for prob,net,arm in cases:
        name='test_'+prob+'_'+net+'_'+arm
        p=parameters(name,problem=prob,net=net,arm=arm,n=4097 if arm=='fft' else 65,
                     width=32,K=8,gap=3,tau=0.)
        r,data,tr=run(d,p,device,steps=6)
        assert r['status']=='completed' and r['step']==6
        assert data['u'].shape==(7,4096)
        if arm=='omp':
            assert [u[0]for u in r['events']]==[1,4] and r['solver']['solves']==9
        x=tr.X
        y=tr.model(x)
        dx=torch.autograd.grad(y.sum(),x,create_graph=True)[0]
        d2=torch.autograd.grad(dx.sum(),x)[0]
        w=layers(tr.model)[1].weight.detach().T
        max_rel=lambda a,b:float((a.detach()-b.detach()).abs().max()/(1+b.detach().abs().max()))
        d1err=max_rel(tr.basis[1]@w,dx)
        d2err=max_rel(tr.basis[2]@w,d2)
        assert d1err<1.e-8 and d2err<1.e-8,(d1err,d2err)
        a,b,c,g=reversed(tr.models)
        v=10*a-20*b+15*c-4*g
        u,ux,uxx=v.split(1,1)
        if prob=='burgers':F=.01/math.pi*uxx-u*ux
        elif prob=='ac':F=.0001*uxx+5*u*(1-u.square())
        elif prob=='advection':F=-ux
        else:F=-1.5*torch.sin(torch.pi*x.detach())*ux
        target=(214*a[:,:1]-234*b[:,:1]+122*c[:,:1]-25*g[:,:1]+12/p['steps']*F)/77
        err=max_rel(tr.target,target)
        assert err<1e-12,err
        results[name]={'d1':d1err,'d2':d2err,'bdf':err,'updates':r['updates']}
        if not brief and (prob,net,arm)==('burgers','tanh','omp'):
            direct=dict(p,id='check_native',backend='native')
            _,raw,t=run(d,direct,device,steps=6)
            pick=lambda tr:tr.refresh_history[0]['selection_order']
            assert pick(t)==pick(tr),(pick(t),pick(tr))
            results[name].update(support=pick(t),max_state_difference=float(np.abs(data['u']-raw['u']).max()))
    return results

if __name__=='__main__':
    with threadpool_limits(limits=1):
        print('solver',P.verify_solver())
        print(json.dumps(check(sys.argv[1] if len(sys.argv)>1 else 'cpu'),indent=1))
