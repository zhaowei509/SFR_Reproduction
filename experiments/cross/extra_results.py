"""Verify and export both solution and first-derivative errors."""
from pathlib import Path
import sys,csv
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base))
import native_results as R
import extra_truth as E
import numpy as np

def validate(r,den):
    if r['status']!='completed':return
    e=np.array(r['dx_err'])
    y=np.array(den[r['config']['problem']])
    assert e.shape==y.shape==(101,) and (y>0).all() and (e>=0).all()
    w=np.ones(101);w[0]=w[-1]=.5
    z=float(np.sqrt((w@e**2)/(w@y**2)))
    np.testing.assert_allclose([z,e[-1]/y[-1],max(e/y)],
        [r['dx_est'],r['dx_final'],r['dx_peak']],rtol=2e-11,atol=1e-15)

def export(name,part):
    R.ref=E.ref
    obj=R.export(name,part)
    obj['extra_exporter']=R.sha(Path(__file__))
    den=obj['dx_norm']={}
    for r in obj['rows']:
        if r['status']!='completed':continue
        p=r['config']
        eq=p['problem']
        dy=E.fields(eq,p['eval_n'])[1]
        if eq not in den:den[eq]=np.linalg.norm(dy,axis=1).tolist()
        f=base/name/(r['id']+'_dx.npy')
        assert R.sha(f)==r['dx_sha']
        v=np.load(f,allow_pickle=False)
        assert v.shape==dy.shape and np.all(np.isfinite(v))
        err=np.linalg.norm(v-dy,axis=1)
        np.testing.assert_allclose(err,r['dx_err'],rtol=3e-12,atol=1e-15)
        validate(r,den)
    return obj

def accept(name,part=False,save=True):
    key=name+('_part'if part else '')
    obj=R.unpack(R.out/(key+'.z'))
    assert obj['extra_exporter']==R.sha(Path(__file__))
    rows=R.accept(name,part,save=save)
    for row,r in zip(rows,obj['rows']):
        assert row['id']==r['id']
        validate(r,obj['dx_norm'])
    curves=[]
    for r in obj['rows']:
        if r['status']=='completed':
            a=r['config']
            v=np.array(r['err'])/np.array(obj['norm'][a['problem']])
            g=np.array(r['dx_err'])/np.array(obj['dx_norm'][a['problem']])
            for i in range(101):
                curves.append(dict(id=r['id'],problem=a['problem'],seed=a['seed'],arm=a['arm'],
                    net=a['net'],width=a['width'],i=i,t=i/100,value=v[i],gradient=g[i]))
    if save:
        def write(s,records):
            if not records:return
            with (R.out/(key+s+'.csv')).open('w',newline='')as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0]))
                writer.writeheader();writer.writerows(records)
        write('_curves',curves)
        write('_grad',[{**r['config'],**{k:r.get(k,'')for k in ('status','est','dx_est','final','dx_final','peak','dx_peak','dx_sha')}}for r in obj['rows']])
    return rows

if __name__=='__main__':
    action,name=sys.argv[1:3]
    part='--partial'in sys.argv
    if action=='export':R.send(export(name,part))
    elif action=='accept':
        rows=accept(name,part)
        print(name,'complete',sum(r['status']=='completed'for r in rows),'/',len(rows))
    else:raise ValueError(action)
