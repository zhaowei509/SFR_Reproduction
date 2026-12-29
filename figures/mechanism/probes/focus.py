"""Untimed repeat of a complete one-dimensional SDTM fit.
Measure the spatial distribution of the hidden derivatives and projection loss by ordering.
The diagnostic hooks neither sample from nor modify the network's random generator.
"""
from pathlib import Path
import sys,json,os,io
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import native_results as R
import numpy as np

def observe(study,names,device='cuda',test=False):
    assert study.isidentifier()
    import sdtm_run as D
    import retained_probe as measure
    from threadpoolctl import threadpool_limits
    plan=here/(study+'.json')
    if not test:
        spec=R.load(plan)
        for file,dig in spec['source'].items():assert R.sha(here/file)==dig
        if 'extra_run.py' in spec['source']:
            import extra_run
            extra_run.bind()
        if 'residual_omp.py' in spec['source']:
            import residual_omp
            residual_omp.bind()
    folder=here/(study+'_retained')
    folder.mkdir(exist_ok=True)
    original=D.Record
    setup=D.setup
    events=[];profile=[];scale=[]
    def wrap(p,*a,**kw):
        return measure.instrument(setup(p,*a,**kw),p,events)
    class Recorder(original):
        @D.torch.no_grad()
        def on_eval_begin(self):
            super().on_eval_begin()
            B=self.trainer.basis[1]
            assert B.shape[0]==4097
            energy=B[:-1].square().mean(1).reshape(-1,8).mean(1).cpu().numpy()
            assert np.isfinite(energy).all() and min(energy)>0
            profile.append(energy/energy.mean());scale.append(float(np.sqrt(energy.mean())))
    with threadpool_limits(limits=1):
        for name in names:
            events.clear();profile.clear();scale.clear()
            if test:
                p=D.parameters('focus_test',n=4097,width=54,K=21,gap=3,tau=0.,seed=6749)
                _,nominal,_=D.run(folder,p,device,steps=6)
                D.Record=Recorder;D.setup=wrap
                _,raw,_=D.run(folder,p,device,steps=6)
                np.testing.assert_array_equal(nominal['u'],raw['u'])
                np.testing.assert_array_equal(nominal['states'],raw['states'])
                assert len(events)==2 and np.array(profile).shape==(7,512)
                np.testing.assert_allclose(np.mean(profile,axis=1),1,atol=1e-14)
                print('short repeat matched')
                break
            if (here/'STOP').exists() or (folder/'STOP').exists():raise InterruptedError(study)
            (item,)=[x for x in spec['cases'] if x['id']==name]
            p=D.parameters(name,**item['config'])
            assert p['arm']=='omp' and p['n']==4097 and p['backend']!='native'
            ref=here/study/(name+'.json')
            dest=folder/(name+'.json')
            enfile=folder/(name+'_energy.npz')
            if dest.exists():
                prev=R.load(dest)
                assert prev['config']==p and prev['energy_sha']==R.sha(enfile)
                print(name,'present',flush=True)
                continue
            D.Record=Recorder;D.setup=wrap
            row=D.run(folder,p,device,limit=2400)
            assert row['status']=='completed' and row['updates']==len(events)
            assert np.array(profile).shape==(101,512)
            np.savez_compressed(enfile,mean_square=np.array(profile),scale=np.array(scale))
            result=dict(study=study,case=name,config=p,source=R.sha(here/'retained_probe.py'),
                    instrumentation=R.sha(Path(__file__)),plan=R.sha(plan),raw_sha=row['raw_sha'],
                    est=row['metrics']['est'],measurements=events,energy_sha=R.sha(enfile))
            if ref.exists():
                first=R.load(ref)
                assert first['config']==p
                result['same_sha']=first['raw_sha']==row['raw_sha']
                a,b=np.array(row['metrics']['errors']),np.array(first['metrics']['errors'])
                result['max_error_delta']=float(abs(a-b).max())
            D.save(dest,result)
            print(study,name,len(events),result.get('same_sha'),result.get('max_error_delta'),flush=True)
    D.Record=original;D.setup=setup

def export(study,names):
    assert study.isidentifier() and all(k.isidentifier()for k in names)
    plan=here/(study+'.json')
    folder=here/(study+'_retained')
    cubes=[];scale=[];hashes=[];seeds=[]
    for name in names:
        job=R.load(folder/(name+'.json'))
        p=job['config']
        assert job['study']==study and job['case']==name
        assert job['plan']==R.sha(plan) and job['instrumentation']==R.sha(Path(__file__))
        if not cubes:setting={k:v for k,v in p.items()if k not in ('seed','id')}
        assert all(p[k]==v for k,v in setting.items())
        assert job['same_sha'] and job['max_error_delta']==0.
        assert job['raw_sha']==R.sha(folder/(name+'.npz'))
        assert job['raw_sha']==R.load(here/study/(name+'.json'))['raw_sha']
        f=folder/(name+'_energy.npz')
        assert R.sha(f)==job['energy_sha']
        with np.load(f,allow_pickle=False)as arr:
            x=arr['mean_square'];assert x.shape==(101,512)
            np.testing.assert_allclose(x.mean(1),1.,rtol=2.e-14)
            cubes.append(x);scale.append(arr['scale'])
        seeds.append(p['seed']);hashes.append(job['raw_sha'])
    assert len(set(seeds))==len(names)
    energy=np.mean(cubes,axis=0)
    b=io.BytesIO()
    np.savez_compressed(b,study=study,cases=names,seeds=seeds,sha=hashes,scale=scale,profile=energy.astype('float32'),
                        program=R.sha(Path(__file__)),plan=R.sha(plan))
    sys.stdout.buffer.write(b.getvalue())

def verify(path):
    with np.load(path,allow_pickle=False)as z:
        study=str(z['study'])
        assert z['program']==R.sha(Path(__file__))
        assert z['plan']==R.sha(here/(study+'.json'))
        a=R.unpack(R.out/(study+'.z'))
        assert a['plan']==z['plan']
        idx={r['id']:r for r in a['rows']}
        for case,seed,digest in zip(z['cases'],z['seeds'],z['sha']):
            row=idx[str(case)]
            assert row['config']['seed']==seed and row['raw_sha']==digest and row['status']=='completed'
        energy=z['profile'].astype(float)
        assert energy.shape==(101,512) and (energy>0.).all()
        np.testing.assert_allclose(energy.mean(1),1.,rtol=6.e-8)
        assert z['scale'].shape==(len(z['cases']),101) and (z['scale']>0).all()
        return dict(cases=z['cases'].tolist(),study=study,rms=np.sqrt(energy),scale=z['scale'])
if __name__=='__main__':
    action,study,*ids=sys.argv[1:]
    if action=='export':export(study,ids)
    elif action=='verify':
        q=verify(R.out/'analyses'/('focus_'+study+'.npz'))
        print(study,len(q['cases']),q['rms'].min(),q['rms'].max())
    elif action=='check':observe('check',['short'],study,test=True)
    elif action in ('cpu','cuda'):observe(study,ids,action)
    else:raise ValueError(action)
