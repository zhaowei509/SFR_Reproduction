"""Train a frozen CA multiple-seed plan, and compute E_st on the identical periodic test grid in FP32 and FP64."""
from types import SimpleNamespace as NS
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H)]
import ca_core as cc
import ca_opt as op
import torch,numpy as np
from scipy.stats.qmc import Sobol
import periodic_ref as sol
import verify_variant as independent
def get_data(d):
    q=op.read(H/f'p{d}.json')['tasks'][0]
    n=q['test']
    grid=independent.grid(n) if d==2 else 2*Sobol(3,scramble=True,seed=q['point_seed']+1).random_base2(int(np.log2(n)))-1.
    truth,grad=independent.values(grid,q)
    np.testing.assert_allclose(np.stack([sol.exact(grid,i/100.,NS(**q))for i in range(101)]),truth,rtol=1e-9,atol=6e-13)
    np.testing.assert_allclose(sol.gradient(grid,1.,NS(**q)),grad,rtol=1e-6,atol=2e-8)
    return grid,truth,grad
def evaluate(net,data,saved,typ=torch.float32):
    x,ref,gref=data
    net.to(dtype=typ)
    t=op.timepoint()
    predicted=[]
    for block in torch.tensor(x,dtype=typ,device='cuda').split(8192):
        pertime=torch.cat([torch.zeros_like(block[:,:1]),block],1)
        vals=[]
        with torch.no_grad():
            a=cc.embed(pertime)
            for j in range(101):
                a[:,0].fill_(j/100.)
                vals.append(cc.field(net,a))
        predicted.append(torch.stack(vals).cpu().numpy())
    output=np.hstack(predicted)
    sec=op.timepoint()-t
    gs=[]
    for block in torch.tensor(x,dtype=typ,device='cuda').split(8192):
        block.requires_grad_()
        y=cc.field(net,cc.embed(torch.cat([torch.ones_like(block[:,:1]),block],1)))
        gs.append(torch.autograd.grad(y.sum(),block)[0].detach().cpu().numpy())
    grad=np.vstack(gs)
    assert np.isfinite(output).all() and np.isfinite(grad).all()
    e,f=independent.metric(output,ref)
    rel=np.linalg.norm(grad-gref)/np.linalg.norm(gref)
    err=(output-ref)**2
    w=np.ones(101);w[[0,-1]]=.5
    assert abs((np.sqrt(w@np.sum(err,1)/(w@np.sum(ref**2,1))))/e-1.)<1e-12
    res=dict(est=e,final=f,initial=np.linalg.norm(output[0]-ref[0])/np.linalg.norm(ref[0]),
             gradient=rel,seconds=sec,grid=op.stamp(x),prediction=op.stamp(output),peak=np.sqrt(np.max(err.sum(1)/np.sum(ref**2,1))),
             err2=err.sum(1).tolist(),den2=np.sum(ref**2,1).tolist())
    if saved:
        np.savez(saved,Z=x,U=output,grad=grad)
        res['file']=op.sha(saved)
    return res
def spec():
    return {f:op.sha(H/f) for f in ['ca_run.py','ca_core.py','ca_opt.py','periodic_ref.py','verify_variant.py','p2.json','p3.json']}
def check(q):
    assert q.dim in (2,3) and q.width>0 and q.depth>=1 and q.steps>=100 and q.eps==q.scale==1000.
    assert q.lr>0 and q.ic>=128 and q.bulk>=512 and q.seed>0
    assert q.name.isidentifier()
def main(key):
    assert key.isidentifier()
    jobs=op.read(H/(key+'.json'))
    assert len({t['name']for t in jobs})==len(jobs)
    meta=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,source=spec())
    tests={};data={}
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for t in jobs:
        q=NS(**t);check(q)
        test_id=f'{q.dim}d{q.depth}'
        if test_id not in tests:tests[test_id]=op.precheck(q.dim,q.depth)
        if q.dim not in data:data[q.dim]=get_data(q.dim)
    print('Prechecks passed',tests,flush=True)
    for t in jobs:
        q=NS(**t)
        if (H/'STOP').exists():raise InterruptedError
        path=H/'ca'/key/q.name
        path.mkdir(parents=True,exist_ok=True)
        info=dict(task=t,checks=tests,**meta)
        if (path/'config.json').is_file():
            assert op.read(path/'config.json')==info
            if (path/'score.json').is_file():
                result=op.read(path/'score.json')
                if result['complete']:
                    assert op.sha(path/f'model{q.steps}.npz')==result['model']
                    continue
        op.save(path/'config.json',info)
        print(q.name,'start',flush=True)
        model,stats=op.adam(q,path)
        del model
        torch.cuda.empty_cache()
        summary=dict(task=t,seconds=stats['seconds'],parameters=stats['parameters'],snapshots={},complete=False)
        for k in q.snapshots+[q.steps]:
            f=path/f'model{k}.npz'
            assert op.sha(f)==next(v['sha']for v in stats['steps'] if v['step']==k)
            net=op.load(f,q)
            res=evaluate(net,data[q.dim],path/'pred.npz' if k==q.steps else None)
            summary['snapshots'][str(k)]=res
            print(q.name,k,'Est=%.7g final=%.5g grad=%.5g'%(res['est'],res['final'],res['gradient']),flush=True)
            if k==q.steps:
                secondary=evaluate(net,data[q.dim],None,torch.float64)
                assert abs(res['est']-secondary['est'])<max(3e-5,1.e-3*res['est'])
                summary.update(double=secondary,model=op.sha(f),complete=True,total=summary['seconds']+res['seconds'])
        op.save(path/'score.json',summary)
        torch.cuda.empty_cache()
    print(key,'complete',flush=True)
if __name__=='__main__':main(sys.argv[1])
