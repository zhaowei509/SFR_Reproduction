"""Run the source SDTM trainer with its own RK4, BDF4-2, FFT and OMP update."""
import os,sys,time,hashlib,json,logging,traceback
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from sdtm_omp import setup,layers,hidden,P,torch,np
from reference import score,truth
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)

def parameters(name,problem='burgers',net='tanh',arm='omp',seed=250753,width=250,**kw):
    steps={'burgers':10000,'ac':1000,'transport':8000,'advection':4000}[problem]
    params=dict(id=name,problem=problem,net=net,arm=arm,seed=seed,width=width,n=4097,
                r=1,K=min(200,round(.4*width)),keep=.6,tau=1.e-20,gap=10,sigma=.02,
                fft_tol=1.e-8,cap=20.,backend='reduced',steps=steps,eval_n=4096)
    assert not set(kw)-set(params)
    params.update(kw)
    assert net in ('tanh','gaussian','ms','deep') and arm in ('fixed','fft','coef','random','omp')
    return params

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def stamp(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def save(f,obj):P.save(f,obj)

class Record(P.QuietLoss):
    def __init__(self,d,p,limit,until,testing):
        self.d,self.p=d,p
        self.limit=limit;self.until=until;self.testing=testing
        self.U=[];self.states=[];self.discrepancies=[]
        self.initial=None

    def on_train_begin(self):
        self.start=time.perf_counter()
        tr=self.trainer
        x=tr.X.new_tensor(-1+(np.arange(self.p['eval_n'])+.5)*2/self.p['eval_n'])
        self.X=x[:,None]

    def on_epoch_begin(self):
        tr=self.trainer
        if tr.t%200==0:
            if (here/'STOP').exists() or (self.d/'STOP').exists() or time.time()>self.until:
                raise InterruptedError('stop or study time budget')
            if time.perf_counter()-self.start>self.limit:raise TimeoutError(self.p['id'])
            if not self.testing and tr.t%1000==0:save(self.d/'active.json',dict(case=self.p['id'],t=tr.t,updates=len(tr.refresh_history),utc=time.time()))

    @torch.no_grad()
    def on_eval_begin(self):
        tr=self.trainer
        y=tr.model(self.X).cpu().numpy().ravel()
        if not np.isfinite(y).all() or abs(y).max()>5:raise P.NumericalFailure('unstable evaluation')
        if tr.t==0:self.initial=P.fingerprint(tr.model,include_output=False)
        w=layers(tr.model)[0].weight
        self.U.append(y)
        self.states.append([tr.t*tr.pde.stepper.dt,float(tr.compute_loss()),float(w.square().sum(1).mean().sqrt())])
        if self.testing:
            q=tr.model(tr.X)
            self.discrepancies.append(float(abs(q-tr.value).max()))
            assert torch.allclose(q,tr.value,rtol=1.e-12,atol=2.e-11)

def run(d,p,device='cuda',until=1.e20,limit=400,steps=None):
    rec=Record(d,p,limit,until,steps is not None)
    t=time.perf_counter()
    tr=setup(p,d,rec,device=device,steps=steps)
    tic=tr.sync()
    state='completed';error=None
    try:
        tr.train(log=False)
    except P.NumericalFailure as e:
        if steps is not None:raise
        state='numerical_failure'
        error=str(e)
    wall=tr.sync()-tic
    e=tr.refresh_history
    row=dict(id=p['id'],config=p,initial=rec.initial,status=state,error=error,step=tr.completed_steps,
             stopped_at=tr.t,wall=wall,setup=tic-t,fft_checks=tr.fft_checks,fft_changes=tr.changes,
             updates=len(e)+len(tr.changes),solver=dict(tr.linear_solver.stats),**tr.timer,
             select_sample=sum(u['selection_and_completion_s']for u in e),
             order_seconds=getattr(tr.feature_evolver,'selector_seconds',0.),
             events=[[u['step'],u['pre_refresh_loss'],u['post_refresh_loss'],u['elite_count']] for u in e])
    data=dict(u=np.array(rec.U),states=np.asarray(rec.states),loss=np.asarray(tr.trainloss))
    if len(rec.U):row['initial_u']=stamp(data['u'][0])
    if steps is not None:
        return row,data,tr
    if state=='completed':
        if p['problem']=='advection':
            xx=-1+(np.arange(p['eval_n'])+.5)*2/p['eval_n'];ts=np.arange(101)[:,None]/100
            h=np.pi*(xx-ts);ref=-np.sin(h-np.sin(8*h))
            assert data['u'].shape==ref.shape
            val=np.linalg.norm(data['u']-ref,axis=1);den=np.linalg.norm(ref,axis=1)
            w=np.ones(101);w[[0,-1]]=.5
            row['metrics']=dict(est=float(np.sqrt(w@val**2/(w@den**2))),final=float(val[-1]/den[-1]),
                peak=float(max(val/den)),errors=(val/den).tolist(),maxabs=float(abs(data['u']-ref).max()))
        else:row['metrics']=score(p,data)
    dest=d/(p['id']+'.npz')
    np.savez(dest,**data)
    row['raw_sha']=sha(dest)
    return row

def main(name):
    assert name.isidentifier()
    file=here/(name+'.json');plan=json.loads(file.read_bytes());d=here/name
    assert plan['study']==name and not (here/'STOP').exists()
    d.mkdir(exist_ok=True)
    lock=here/'in_progress.lock'
    with lock.open('x')as h:h.write(str(os.getpid())+' '+name)
    meta=dict(start=time.time(),pid=os.getpid(),plan=sha(file),name=name,count=len(plan['cases']))
    until=min(meta['start']+plan['seconds'],plan['until'])
    def report(status,**kw):save(d/'live.json',dict(**meta,**kw,status=status,utc=time.time()))
    try:
        report('starting')
        assert all(sha(here/k)==v for k,v in plan['source'].items())
        from sdtm_check import check
        t=check(device='cuda',brief=True)
        meta['checks']=t
        meta['sdtm']=P.verify_solver()
        print('SDTM',meta['sdtm'],torch.cuda.get_device_name(),len(plan['cases']),flush=True)
        rows=[];bad=0
        for i,item in enumerate(plan['cases']):
            if (here/'STOP').exists() or (d/'STOP').exists() or time.time()>until:raise InterruptedError()
            p=parameters(item['id'],**item['config'])
            f=d/(p['id']+'.json')
            report('running',i=i,case=p['id'])
            if f.exists():
                r=json.loads(f.read_bytes())
                assert r['config']==p and sha(d/(p['id']+'.npz'))==r['raw_sha']
            else:
                r=run(d,p,until=until,limit=plan['per_case'])
                save(f,r)
            m=r.get('metrics',{})
            short={k:v for k,v in r.items()if k not in ('events','metrics','fft_changes')}
            short.update({k:v for k,v in m.items()if k!='errors'})
            rows.append(short)
            save(d/'index.json',rows)
            print(i,p['id'],r['status'],r['updates'],m.get('est'),round(r['wall'],2),flush=True)
            bad=bad+1 if r['status']!='completed' else 0
            if bad>=3:raise RuntimeError('three successive failures')
        report('finished',completed=len(rows))
    except BaseException as e:
        report('interrupted',message=repr(e))
        raise
    finally:lock.unlink()

if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
