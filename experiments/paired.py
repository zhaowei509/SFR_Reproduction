"""Shared SFR driver. Use cross/replay_native.py for the published studies.
The scoring references are separate from the training inputs.
"""
import gc, hashlib, json, logging, os, platform, socket, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE / "SDTM-master"
os.chdir(ROOT)
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT)]
os.environ.setdefault("MPLBACKEND", "Agg")
import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from exp_cases import make_config
from run_default_optimized import get_trainer, OptimizedTrainer
from parameter_robustness import fingerprint
from check_solver_regressions import QuietLoss
from src.tools.callback import CallbackList
from src.tools.robustness_evolver import RobustnessEvolver
from src.tools.linear_solve import NumericalFailure
from src.utils.utils import set_seed

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def read(p):
    return Path(p).read_text(encoding='utf-8-sig')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def clean(v):
    if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [clean(x) for x in v]
    if isinstance(v,np.generic): return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v): return None
    return v

def move(tmp,dest):
    for i in range(9):
        try:
            tmp.replace(dest)
            return
        except PermissionError:
            if i==8: raise
            time.sleep(.04*(i+1))

def save(path,v):
    tmp=path.with_suffix(path.suffix+'.writing')
    tmp.write_text(json.dumps(clean(v),allow_nan=False,indent=1),encoding='utf-8')
    move(tmp,path)

def check(ok,msg):
    if not ok: raise ValueError(msg)

def archive_manifest():
    return sha(HERE/'solver_hashes.json')

def verify_solver():
    receipt = HERE/'solver_runtime.json'
    if receipt.exists():
        digest = sha(receipt)
        check(digest == 'cdf656a7b60a22b72187265621af0d69878127156413095f047e15fe90ade710',
              'unexpected public SDTM runtime manifest')
        info = json.loads(read(receipt))
        check(info['archived_manifest'] == archive_manifest(), 'unexpected archived solver manifest')
        for k, v in info['files'].items():
            check(sha(ROOT/k) == v, 'runtime drift: ' + k)
        return digest
    files=json.loads(read(HERE/'solver_hashes.json'))
    for k,v in files.items():
        check(sha(ROOT/k)==v,'solver drift: '+k)
    return sha(HERE/'solver_hashes.json')

def stop_reason():
    if (HERE/'STOP').exists(): return 'manual stop'
    expiry=HERE/'expires.txt'
    if expiry.exists() and time.time() >= float(read(expiry)): return 'time budget reached'
    return ''

class Budget(Exception): pass
class Pause(Exception): pass

class PairedSelector(RobustnessEvolver):
    """Only replace the ordered support. All arms use the same production offspring code."""
    def __init__(self,options,method,seed,rule='single'):
        super().__init__(options,rule)
        self.method=method
        self.seed=seed
        if method in ('coef','random'):
            self.omp_solver=self.alternate_support
        elif method=='omp':
            check(self.omp_solver.__module__=='src.tools.omp_qr','wrong OMP backend')
        else: raise ValueError(method)

    def refresh(self,model,A,b,current_loss=None,step=None):
        self.active_step=int(step)
        _,out=self._extract_single_hidden_layer(model)
        self.dense=out.weight.detach().reshape(-1)
        info=super().refresh(model,A,b,current_loss,step)
        info['selector']=self.method
        info['selection_order']=info.pop('omp_support')
        self.dense=None
        return info

    def alternate_support(self,dictionary,target,n_nonzero,tol=None,normalize_columns=True,initial_support=None):
        m=self.dense.numel()
        check(initial_support==[m],'expected output bias last')
        k=n_nonzero-1
        if self.method=='coef':
            order=torch.argsort(self.dense.abs(),descending=True,stable=True)
        else:
            gen=torch.Generator(device=dictionary.device)
            gen.manual_seed(self.seed+700001+self.active_step)
            order=torch.randperm(m,device=dictionary.device,generator=gen)
        support=[m]+order[:k].cpu().tolist()
        return SimpleNamespace(support=support,residual_norm=None)

class TrackedTrainer(OptimizedTrainer):
    """Observe the actual registered FFT branch, including calls with unchanged scale."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.fft_checks=0
        self.fft_changes=[]
        self.snapshots={}
        self.startup_seconds=0.
        self.startup_calls=0

    def _startup_step(self,*args,**kw):
        torch.cuda.synchronize()
        before=time.perf_counter()
        v=super()._startup_step(*args,**kw)
        torch.cuda.synchronize()
        self.startup_calls+=1
        self.startup_seconds+=time.perf_counter()-before
        return v

    def iteration(self,*args,**kw):
        is_fft=self.adapt_kw.get('adapt')=='freq' and self.t>0
        if is_fft:
            prev=self.coef_init
            if self.trainloss[-1] > (self.tol/100)**2:
                self.fft_checks+=1
        value=super().iteration(*args,**kw)
        if is_fft and prev!=self.coef_init:
            self.fft_changes.append(dict(step=self.t,before=prev,after=self.coef_init))
        return value

    def snapshot(self,model,tag):
        hid,out=self.feature_evolver._extract_single_hidden_layer(model)
        for name,a in [('w',hid.weight),('b',hid.bias),('c',out.weight),('d',out.bias)]:
            self.snapshots[tag+'/'+name]=a.detach().cpu().numpy().copy()

    def maybe_refresh_features(self,log=True):
        # Save coefficients before and after a few matched interventions. No RNG calls.
        idx=len(self.refresh_history)
        take=idx in (0,24,99) and self.feature_evolver.should_refresh(self.t,current_loss=self.trainloss[-1])
        if take:
            tag='refresh/%d/'%self.t
            self.snapshot(self.model,tag+'before')
            for j,old in enumerate(reversed(self.models)):
                self.snapshot(old,tag+'lag%d'%(j+1))
        result=super().maybe_refresh_features(log=log)
        if take: self.snapshot(self.model,tag+'after')
        return result

def metrics(pred,truth,t):
    check(pred.shape==truth.shape and np.isfinite(pred).all(),'invalid predictions')
    e2=np.sum((pred-truth)**2,axis=0)
    y2=np.sum(truth**2,axis=0)
    wt=np.ones(len(t))
    wt[[0,-1]]=.5
    rel=np.sqrt(e2/y2)
    return dict(end=float(rel[-1]),space_time=float(np.sqrt((wt@e2)/(wt@y2))),
                peak=float(np.max(rel)),peak_t=float(t[rel.argmax()]),rel=rel.tolist(),
                maximum_abs=float(np.max(abs(pred-truth))))

class Recorder(QuietLoss):
    def __init__(self,run_id,out,X,limit):
        # Leave callback directory creation to get_trainer after set_savedir.
        self.name=run_id
        self.out=out
        self.X=X
        self.limit=limit
        self.inputs=None
        self.times=[]
        self.pred=[]
        self.scale=[]
        self.initial=None
        self.state0=None
        self.started=None
        self.updates=[]

    def progress(self,status,**fields):
        save(self.out/'active.json',dict(job=self.name,pid=os.getpid(),time=stamp(),
             status=status,elapsed_s=round(time.perf_counter()-self.started,2) if self.started else 0.,**fields))

    def on_train_begin(self):
        self.started=time.perf_counter()
        self.inputs=torch.as_tensor(self.X[:,None],device=self.trainer.device,dtype=self.trainer.model.dtype)
        self.progress('running',step=-1)

    def on_epoch_begin(self):
        if self.trainer.t%25==0 or self.trainer.t<=4:
            reason=stop_reason()
            if reason: raise Pause(reason)
            if time.perf_counter()-self.started>self.limit: raise Budget('per-run wall budget')

    def on_eval_begin(self):
        tr=self.trainer
        with torch.no_grad():
            pred=tr.model(self.inputs).detach().cpu().numpy().ravel()
            hid,_=tr.feature_evolver._extract_single_hidden_layer(tr.model)
            rms=float(hid.weight.square().sum(1).mean().sqrt())
        if not np.isfinite(pred).all(): raise NumericalFailure('nonfinite independent grid prediction')
        if tr.t==0:
            self.initial=fingerprint(tr.model,include_output=False)
            self.state0=fingerprint(tr.model)
        self.times.append(float(tr.t*tr.pde.stepper.dt))
        self.pred.append(pred)
        self.scale.append(rms)
        self.updates.append(len(tr.refresh_history)+len(tr.fft_changes))
        self.progress('running',step=tr.t,expected=tr.expected_steps,updates=self.updates[-1],
                      scale=rms,train_loss=float(tr.trainloss[-1]),fft_checks=tr.fft_checks)

def case(arm,seed,name,out,**opts):
    config,_=make_config('bur1d/omp_v1',suite='dec',seed=seed)
    dt=opts.get('dt',1e-4)
    T=opts.get('T',1.)
    config.common.savedir=str(out/'logs'/name)
    for k,v in dict(**{'stepper.dt':dt, 'pde.domain':[-1.,1.,0.,T],
              'stepper.startup.method':'rk4','init.coef':opts.get('r',1),
              'optim.linear_solver.cache':True, 'eval.evalgap':opts.get('gap',round(.01/dt)),
              'optim.adapt_kw.adapt':'freq' if arm=='fft' else 'None',
              'optim.adapt_kw.tol':opts.get('fft_tol',1e-8),
              'optim.adapt_kw.rmax':20,'model.layers':[1,4,opts.get('width',1000),1],
              'data.num_data':opts.get('n',4097)}).items():
        config.set(k,v)
    for k,v in dict(enabled=arm not in ('fixed','fft'),backend='qr',
                    trigger_mode='loss_threshold',start_step=1,loss_threshold=opts.get('tau',1e-20),
                    min_refresh_gap=opts.get('min_gap',5),elite_size=opts.get('K',200),
                    elite_keep_ratio=opts.get('keep',.6),mutation_scale=opts.get('sigma',.02),
                    bias_mutation_scale=opts.get('sigma',.02),local_ratio=1.,shock_ratio=0.,
                    global_ratio=0.,normalize_columns=True).items():
        config.set('optim.adapt_kw.omp.'+k,v)
    return config

def prepare(out,manifest):
    out.mkdir(exist_ok=True,parents=True)
    if (out/'manifest.json').exists():
        check(json.loads(read(out/'manifest.json'))==manifest,'existing protocol differs')
    else:
        save(out/'manifest.json',manifest)

def record_run(name,arm,seed,cfg,out,X,truth,t,limit,extra=None,trainer_type=TrackedTrainer,custom=None):
    rec=Recorder(name,out,X,limit)
    rec.progress('constructing')
    clock=time.perf_counter()
    set_seed(seed)
    tr=get_trainer(cfg,Trainer=trainer_type,callbacks=CallbackList([rec]))
    logging.getLogger().setLevel(logging.WARNING)
    if arm not in ('fixed','fft'):
        tr.feature_evolver=PairedSelector(dict(cfg.optim.adapt_kw.omp),arm,seed)
    if custom: custom(tr,rec)
    torch.cuda.synchronize()
    constructed=time.perf_counter()-clock
    start=time.perf_counter()
    started_at=stamp()
    failure=None
    status='completed'
    try:
        tr.train(log=False)
        check(tr.completed_steps==tr.expected_steps,'incomplete steps')
    except Exception as exc:
        if isinstance(exc,Pause): status='paused'
        elif isinstance(exc,Budget): status='budget'
        elif isinstance(exc,(NumericalFailure,FloatingPointError)): status='numerical_failure'
        else: status='exception'
        failure=dict(type=type(exc).__name__,reason=str(exc),step=tr.t,trace=traceback.format_exc())
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    finished_at=stamp()
    trlog=dict(status=status,seed=seed,arm=arm,name=name,initial=rec.initial,initial_state=rec.state0,
               wall_s=elapsed,setup_s=constructed,startup_s=tr.startup_seconds,
               startup_calls=tr.startup_calls,solver=tr.linear_solver.stats,started=started_at,
               finished=finished_at,steps=tr.completed_steps,expected=tr.expected_steps,
               fft_checks=tr.fft_checks,fft_changes=tr.fft_changes,updates=len(tr.refresh_history)+len(tr.fft_changes),
               refresh_history=tr.refresh_history,failure=failure,extra=extra,
               config=OmegaConf.to_container(cfg.config,resolve=True),
               final_state=fingerprint(tr.model) if status=='completed' else None)
    predicted=np.column_stack(rec.pred) if rec.pred else np.empty((len(X),0))
    if status=='completed':
        np.testing.assert_allclose(rec.times,t,rtol=0,atol=1e-12)
        trlog.update(metrics(predicted,truth,t))
    elif rec.times:
        trlog['partial']=metrics(predicted, truth[:,:len(rec.times)],rec.times)
    filename=name if status not in ('paused','exception') else name+'_'+status+'_'+str(time.time_ns())
    dest=out/(filename+'.h5')
    temp=dest.with_suffix('.writing')
    check(not dest.exists(),'refuse to overwrite a finished trajectory')
    with h5py.File(temp,'w') as f:
        for key,val in dict(x=X,t=rec.times,weight_rms=rec.scale,pred=predicted,
                            updates=rec.updates,trainloss=np.array(tr.trainloss)).items():f[key]=val
        for k,v in tr.snapshots.items():f[k]=v
    move(temp,dest)
    trlog['h5_sha256']=sha(dest)
    save(out/(filename+'.json'),trlog)
    summary={k:trlog.get(k) for k in ('name','arm','seed','status','initial','initial_state','steps',
             'end','space_time','peak','peak_t','updates','fft_checks','wall_s','setup_s','startup_s',
             'startup_calls','started','finished','h5_sha256')}
    summary.update(json_sha256=sha(out/(filename+'.json')),record=filename)
    rec.progress(status,step=tr.completed_steps,updates=trlog['updates'])
    print(stamp(),name,status,summary['end'],summary['space_time'],summary['updates'],round(elapsed,1),flush=True)
    if failure: print(failure['trace'],flush=True)
    del tr,rec
    gc.collect()
    torch.cuda.empty_cache()
    return summary

def main(smoke=False):
    protocol=json.loads(read(HERE/'paired_protocol.json'))
    out=HERE/('test_arms' if smoke else 'burgers_paired')
    seeds=[9181] if smoke else protocol['seeds']
    arms=protocol['arms']
    jobs=[(a,s) for i,s in enumerate(seeds) for a in arms[i:]+arms[:i]]
    check(sha(HERE/'reference.h5')=='324cb4eac6019501536a47b69a9ca544e5636c051ed63d4bae9465479b95ff0b','reference hash')
    with h5py.File(HERE/'reference.h5','r') as f:
        X,t,truth=f['x'][:],f['t'][:],f['truth'][:]
    prepare(out,dict(protocol=protocol,smoke=smoke,jobs=[list(j) for j in jobs],
            script=sha(__file__),solver=verify_solver(),reference=sha(HERE/'reference.h5'),
            torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),
            device=torch.cuda.get_device_name(0),cuda=torch.version.cuda))
    if smoke:
        from src.tools.burgers_reference import burgers_cole_hopf
        X=X[::16]
        t=np.arange(5)*1e-4
        truth=np.column_stack([burgers_cole_hopf(X,u) for u in t])
    rows=json.loads(read(out/'index.json')) if (out/'index.json').exists() else []
    for arm,seed in jobs:
        if stop_reason(): return
        name='%s_%d'%(arm,seed)
        if any(x['name']==name and x['status'] not in ('exception','paused') for x in rows): continue
        args=dict(T=.0004,gap=1,width=48,n=129,K=12,tau=0.,fft_tol=1e-10) if smoke else {}
        cfg=case(arm,seed,name,out,**args)
        row=record_run(name,arm,seed,cfg,out,X,truth,t,protocol['runtime_limit_s'])
        rows.append(row)
        save(out/'index.json',rows)
        if row['status']=='paused': return
        check(row['status']!='exception','unclassified exception: inspect log')
        check(len({x['initial_state'] for x in rows if x['seed']==seed and x.get('initial_state')})==1,'unpaired initial state')
        if smoke:
            # The FFT branch may also evaluate a second target on the 4097-point frequency grid.
            calls=row['startup_calls']
            check(row['status']=='completed' and row['steps']==4,'smoke did not complete')
            check((3<=calls<=6) if arm=='fft' else (calls==3),'unexpected startup call count')
            check(arm in ('fft','fixed') or row['updates']==1,'selection not exercised')
    save(out/'active.json',dict(status='finished',count=len(rows),time=stamp()))
    print('FINISHED',out.name,len(rows),flush=True)

if __name__=='__main__':
    main('--smoke' in sys.argv)
