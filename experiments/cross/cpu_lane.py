"""One single-thread CPU development batch alongside the workstation's GPU work.
Different CPU processes use separate lane locks. Keep concurrent timing out of the main tables.
"""
import os,sys,time,json
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import psutil
import sdtm_run as D
import sdtm_check
from threadpoolctl import threadpool_limits

def main(name):
    assert name.isidentifier()
    file=here/(name+'.json')
    spec=json.loads(file.read_bytes())
    assert spec['device']=='cpu' and spec['study']==name and spec['lane'] in (1,2)
    d=here/name
    lock=here/('cpu%d.lock'%spec['lane'])
    if (here/'STOP').exists():return
    d.mkdir(exist_ok=True)
    with lock.open('x')as f:f.write(str(os.getpid())+' '+name)
    state=dict(start=time.time(),pid=os.getpid(),name=name,plan=D.sha(file),count=len(spec['cases']),
               device='cpu',lane=spec['lane'],standalone_timing=False)
    end=min(state['start']+spec['seconds'],spec['until'])
    def report(status,**kw):
        m=psutil.virtual_memory()
        D.save(d/'live.json',dict(**state,**kw,status=status,utc=time.time(),free_GiB=round(m.available/(1<<30),2),
                                   rss_MiB=round(psutil.Process().memory_info().rss/(1<<20))))
    try:
        assert not D.torch.cuda.is_available() and D.torch.get_num_threads()==1
        report('starting')
        for f,h in spec['source'].items():assert D.sha(here/f)==h
        state['checks']=sdtm_check.check('cpu',brief=True)
        state['sdtm']=D.P.verify_solver()
        rows=[];bad=0
        for i,item in enumerate(spec['cases']):
            if (here/'STOP').exists() or (d/'STOP').exists() or time.time()>end:raise InterruptedError()
            if psutil.virtual_memory().available<4*(1<<30):raise MemoryError('less than 4 GiB available')
            p=D.parameters(item['id'],**item['config'])
            f=d/(p['id']+'.json')
            report('running',i=i,case=p['id'])
            if f.exists():
                r=json.loads(f.read_bytes())
                assert r['config']==p and D.sha(d/(p['id']+'.npz'))==r['raw_sha']
            else:
                r=D.run(d,p,'cpu',until=end,limit=spec['per_case'])
                D.save(f,r)
            m=r.get('metrics',{})
            x={k:v for k,v in r.items()if k not in ('events','metrics','fft_changes')}
            x.update({k:v for k,v in m.items()if k!='errors'})
            rows.append(x)
            D.save(d/'index.json',rows)
            print(i,r['id'],r['status'],m.get('est'),r['updates'],round(r['wall'],2),flush=True)
            bad=bad+1 if r['status']!='completed' else 0
            if bad>=spec['max_fail']:raise RuntimeError('consecutive failed trajectories')
        report('finished',completed=len(rows))
    except BaseException as e:
        report('interrupted',message=repr(e))
        raise
    finally:lock.unlink()

if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
