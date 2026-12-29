"""Transport SDTM data as compact, portable, zlib-compressed JSON.

  python -IB native_results.py export STUDY > STUDY.z     # on compute host
  python -IB native_results.py accept STUDY               # next to experiments/results
  python -IB native_results.py fields STUDY ID... > subset.z

The arrays also stay in the study subdirectory as double precision .npz files.
"""
from pathlib import Path
import csv,hashlib,sys,os,json,math,zlib
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base))
import numpy as np
from reference import truth
out=base.parent/'results'/'sdtm'

def ref(eq,n):
    if eq=='advection':
        t=np.arange(101)[:,None]/100
        x=-1+2*(np.arange(n)+.5)/n
        z=np.pi*(x-t)
        return -np.sin(z-np.sin(8*z))
    return truth(eq,n)

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):return json.loads(f.read_bytes())
def unpack(f):return json.loads(zlib.decompress(f.read_bytes()))
def send(obj):
    buf=json.dumps(obj,separators=(',',':'),allow_nan=False).encode()
    sys.stdout.buffer.write(zlib.compress(buf,6))
def read_case(d,item):
    f=d/(item['id']+'.json')
    row=load(f)
    p=row['config']
    assert item['id']==p['id']==row['id'] and all(p[k]==v for k,v in item['config'].items())
    path=f.with_suffix('.npz')
    assert row['raw_sha']==sha(path)
    row['record_sha']=sha(f)
    with np.load(path,allow_pickle=False) as raw:
        u=raw['u']
        t,loss,rms=raw['states'].T
    assert u.shape==(len(t),p['eval_n'])
    if row['status']=='completed':
        assert row['step']==p['steps'] and len(t)==101 and np.allclose(t,np.linspace(0,1,101),atol=2e-14,rtol=0)
        y=ref(p['problem'],p['eval_n'])
        diff=u-y
        err=np.linalg.norm(diff,axis=1)
        den=np.linalg.norm(y,axis=1)
        assert np.allclose(err/den,row['metrics']['errors'],rtol=2e-10,atol=2e-15)
        assert np.isclose(np.abs(diff).max(),row['metrics']['maxabs'],rtol=2e-10,atol=2e-15)
        row['err']=err.tolist()
        row['scale']=np.round(rms,8).tolist()
        row['loss']=[float('%.7g'%x)for x in loss]
    return row,u

def export(name,partial=False,ids=None):
    assert name.isidentifier()
    plan=base/(name+'.json')
    spec=load(plan)
    d=base/name
    job=load(d/'live.json')
    assert job['plan']==sha(plan)
    if not partial:assert job['status']=='finished' and job['completed']==len(spec['cases'])
    obj=dict(name=name,plan=sha(plan),exporter=sha(Path(__file__)),job=job,rows=[],norm={})
    index=load(d/'index.json')
    assert len(index)<=len(spec['cases']) and (partial or len(index)==len(spec['cases']))
    for key,item in zip(index,spec['cases']):
        if ids and key['id'] not in ids:continue
        r,u=read_case(d,item)
        assert key['id']==r['id'] and key['raw_sha']==r['raw_sha']
        p=r['config']
        if r['status']=='completed':
            y=ref(p['problem'],p['eval_n'])
            if ids:
                # Space-time error image uses bin maxima, never decimated errors.
                delta=u-y
                split=np.abs(delta).reshape(101,256,-1)
                cuts=[0,25,32,40,50,75,100]
                obj['rows'].append(dict(id=p['id'],config=p,raw_sha=r['raw_sha'],
                    cuts=cuts,profiles=u[cuts].tolist(),
                    envelope=[[float('%.4g'%v) for v in a] for a in split.max(2)]))
                continue
            obj['norm'][p['problem']]=np.linalg.norm(y,axis=1).tolist()
        if ids:raise ValueError('incomplete field')
        for k,v in r.pop('metrics',{}).items():
            if k!='errors':
                assert key[k]==v
                r[k]=v
        events=r.pop('events')
        r['steps_updated']=[t[0] for t in events] or [t[0]for t in r['fft_changes']]
        assert r['updates']==len(r['steps_updated'])
        r['increases']=sum(y>x for _,x,y,_ in events)
        r['smaller_support']=sum(k<p['K']for _,x,y,k in events)
        if events:
            r['events_sample']=[events[i]for i in sorted({0,len(events)//2,len(events)-1})]
        if len(r['fft_changes'])>40:r['fft_changes']=r['fft_changes'][:40]
        obj['rows'].append(r)
    if ids:assert len(ids)==len(obj['rows'])
    return obj

def accept(name,partial=False,save=True):
    stem=name+('_part' if partial else '')
    obj=unpack(out/(stem+'.z'))
    path=base/(name+'.json')
    spec=load(path)
    assert obj['plan']==sha(path) and obj['name']==name
    assert obj['job']['plan']==obj['plan'] and obj['exporter']==sha(Path(__file__))
    for k,h in spec['source'].items():assert sha(base/k)==h
    if not partial:assert len(spec['cases'])==len(obj['rows'])==obj['job']['completed']
    init={}
    rows=[]
    for a,case in zip(obj['rows'],spec['cases']):
        p=a['config']
        assert a['id']==case['id'] and all(p[k]==v for k,v in case['config'].items())
        group=(p['problem'],p['net'],p['width'],p['n'],p['seed'],p['r'])
        if a['initial'] and 'initial_u' in a:
            sig=a['initial'],a['initial_u']
            assert sig==init.setdefault(group,sig)
        row={**p,'status':a['status'],'step':a['step']}
        for key in ('est','final','peak','maxabs','wall','startup','basis','refresh','select_sample','order_seconds',
                    'updates','fft_checks','increases','smaller_support','raw_sha','record_sha'):
            row[key]=a.get(key,'')
        row.update(a['solver'])
        if a['status']=='completed':
            x=np.array(a['err'])
            y=np.array(obj['norm'][p['problem']])
            v=np.ones(101)
            v[0]=v[-1]=.5
            assert x.shape==y.shape==(101,) and min(y)>0 and min(x)>=0
            est=np.sqrt((v@x**2)/(v@y**2))
            assert np.allclose([est,x[-1]/y[-1],max(x/y)],[a['est'],a['final'],a['peak']],rtol=5.e-11,atol=5.e-16)
        rows.append(row)
    if save:
        with (out/(stem+'.csv')).open('w',newline='')as h:
            f=csv.DictWriter(h,fieldnames=list(rows[0]))
            f.writeheader()
            f.writerows(rows)
    return rows

if __name__=='__main__':
    action,name=sys.argv[1:3]
    part='--partial' in sys.argv
    if action=='export':send(export(name,part))
    elif action=='fields':send(export(name,part,[x for x in sys.argv[3:] if not x.startswith('-')]))
    elif action=='accept':
        records=accept(name,part)
        print(name,'complete',sum(r['status']=='completed'for r in records),'/',len(records),
              'elapsed GPU host seconds',round(sum(r['wall']for r in records),1))
    else:raise ValueError(action)
