"""CUDA-graph Adam. Every step trains every layer. Full IC and PDE losses on independent samples are logged."""
from pathlib import Path
import time,sys,json,os,hashlib
import numpy as np
import torch
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import ca_core as cc
def timepoint():
    torch.cuda.synchronize()
    return time.perf_counter()
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(p,z):
    tmp=p.with_suffix('.temp')
    tmp.write_text(json.dumps(z,indent=1,allow_nan=False))
    os.replace(tmp,p)
def stamp(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dump(file,model,**extra):
    with open(file.with_suffix('.tmp'),'wb')as f:
        np.savez(f,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()},**extra)
    os.replace(file.with_suffix('.tmp'),file)
    return sha(file)
def load(file,q,device='cuda'):
    with np.load(file,allow_pickle=False) as z:
        net=cc.model(q.dim,q.width,q.depth,torch.float32,device)
        net.load_state_dict({k:torch.from_numpy(z[k])for k in net.state_dict()})
    return net
@torch.no_grad()
def evaluate(net,pool,eps,scale):
    z,y,a,b=pool
    err=torch.cat([cc.field(net,x) for x in z.split(2048)])-y
    r=torch.cat([cc.advect(net,x,v) for x,v in zip(a.split(2048),b.split(2048))])
    vals=cc.losses(err,y,r,a[:,0],eps,scale)[1]
    return [float(v)for v in vals]
def adam(q,path):
    dev='cuda';typ=torch.float32
    t0=timepoint()
    torch.manual_seed(q.seed)
    net=cc.model(q.dim,q.width,q.depth,typ,dev)
    assert all(p.requires_grad for p in net.parameters())
    count=sum(p.numel() for p in net.parameters())
    rate=torch.tensor(q.lr,device=dev,dtype=typ)
    optim=torch.optim.Adam(net.parameters(),lr=rate,fused=True,capturable=True)
    def pool_at(n):
        xp,yp=cc.sample(q.dim,q.seed,n,dev,typ)
        return cc.data(xp,yp)
    pool=pool_at(0)
    validation=cc.data(*cc.sample(q.dim,940737+q.dim,0,dev,typ,4096,16384))
    # Each replay draws a fresh minibatch. Validation samples and any reference values are excluded.
    def one():
        optim.zero_grad(set_to_none=True)
        subset=cc.minibatch(pool,(q.ic,q.bulk)) if q.bulk else pool
        obj,stats=cc.objective(net,subset,q.eps,q.scale)
        obj.backward()
        optim.step()
        return stats
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):one()
    torch.cuda.current_stream().wait_stream(s)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=s):
        stats=one()
    step=optim.state[next(net.parameters())]['step']
    offset=int(step.item())
    assert offset==3,offset
    flag=.1 if q.dim==2 else .05;draw=0
    def row():
        return dict(parameters=count,steps=records,redraw=redraw,seconds=timepoint()-t0)
    records=[];redraw=[]
    for i in range(offset,q.steps):
        if i and i%q.decay_every==0:
            rate.fill_(q.lr*q.gamma**(i//q.decay_every))
        g.replay()
        k=i+1
        if k in (5,100,500,q.steps) or k%q.interval==0 or k%q.resample==0 or k in q.snapshots:
            if (H/'STOP').exists() or (path/'STOP').exists():raise InterruptedError('halt by user')
            assert int(step.item())==k
            train=stats.cpu().tolist()
            checks=evaluate(net,validation,q.eps,q.scale)
            assert np.isfinite(train+checks).all()
            now=timepoint()-t0
            rec=dict(step=k,sec=now,lr=rate.item(),train=train,valid=checks)
            records.append(rec)
            if k==q.steps or k in q.snapshots:
                rec['sha']=dump(path/f'model{k}.npz',net)
            if k%q.resample==0 and k<q.steps and flag<1:
                # Evaluate the minimum causal weight on the complete fixed IC/residual pools.
                with torch.no_grad():
                    e=(torch.cat([cc.field(net,x)for x in pool[0].split(2048)])-pool[1])
                    rel=(e.norm()/pool[1].norm()).item()
                    small=np.exp(-q.eps*rel*pool[2][:,0].max().item())
                rec['minweight']=float(small)
                if small>flag:
                    draw+=1
                    for old,new in zip(pool,pool_at(draw)):old.copy_(new)
                    redraw.append(k)
                    flag+=.1
            save(path/'learning.json',row())
            if k%q.interval==0 or k==q.steps:
                print(path.name,k,'relIC=%.3g pde=%.3g tail=%.4g elapsed %.1f'%(checks[2],checks[3],checks[4],now),flush=True)
    assert int(step.item())==q.steps
    return net,row()
def precheck(d,dep):
    gaps=cc.check(d,dep)
    # Verify the actual optimization also on an independently assembled loss, including first Adam update.
    import copy
    torch.manual_seed(781)
    x,y=cc.sample(d,8471,0,'cuda',torch.float32,512,2048)
    n=cc.model(d,80,dep,torch.float32,'cuda');m=copy.deepcopy(n)
    # Both feature and PDE terms have appreciable weights in this finite-precision test.
    lr=torch.tensor(.00025,device='cuda')
    adam1=torch.optim.Adam(n.parameters(),lr=lr,fused=True,capturable=True)
    adam2=torch.optim.Adam(m.parameters(),lr=.00025)
    a=cc.objective(n,cc.data(x,y),.35,1.)[0]; a.backward()
    res=cc.autograd_res(m,y)
    e=cc.field(m,cc.embed(x))-cc.initial(x)
    b=e.square().mean()+torch.mean(torch.exp(-.35*e.detach().norm()/cc.initial(x).norm()*y[:,0])*res.square())
    b.backward()
    dg=max(float((i.grad-j.grad).abs().max())for i,j in zip(n.parameters(),m.parameters()))
    adam1.step();adam2.step()
    dm=max(float((i-j).detach().abs().max())for i,j in zip(n.parameters(),m.parameters()))
    assert dg<2e-5 and dm<2e-5,(dg,dm)
    gaps.update(gradient32=dg,first_update32=dm)
    return gaps
