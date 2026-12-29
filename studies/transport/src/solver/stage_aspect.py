"""Sequential, versioned, restartable Windows jobs. Run from cross/ with python -IB -u spatial23/stage.py plan.json."""
import os, sys, time, hashlib, traceback, platform, contextlib
from pathlib import Path
from types import SimpleNamespace as NS
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'jcp21'
sys.path[:0]=[str(ROOT),str(SRC)]
import study as st
import numpy as np
import json
from threadpoolctl import threadpool_limits,threadpool_info
from importlib import import_module
def audit(q,a,t):
    assert len(a['loss'])==t['N']+1 and np.isfinite(a['loss']).all()
    assert all(np.isfinite(v).all() for v in a.values())
    assert q['est']>0 and q['gradient']>=0 and q['seconds']>0
    w=np.ones(101); w[[0,-1]]=.5
    np.testing.assert_allclose(q['est'],np.sqrt(w@q['err2']/(w@q['den2'])),rtol=2e-12)
    events=q['events']
    assert q['updates']==len(events) and (not events or t['method']=='sfr')
    log={e['step']:e for e in events}
    prev=-t['gap']
    for j in range(1,t['N']+1):
        before=log[j]['pre'] if j in log else a['loss'][j]
        assert (j in log)==(t['method']=='sfr' and before>t['tau'] and j-prev>=t['gap'])
        if j in log:
            e=log[j]
            assert 1<=e['p']<=t['width'] and e['ratio']<=t['kappa']*(1+1.e-8)
            assert a['loss'][j]==e['post']
            prev=j
    q['mean_p']=float(np.mean([e['p'] for e in events])) if events else None
    q['weight_rms']=np.sqrt(np.mean(np.sum(a['par'][:,:,:-1]**2,axis=-1),axis=1))
    if 'replay' in t:
        f=SRC/'results'/t['replay']
        ref=st.read(f)
        assert ref['initial_par']==q['initial_par'] and ref['initial_c']==q['initial_c']
        assert ref['updates']==q['updates']
        np.testing.assert_allclose(q['err2'],ref['err2'],rtol=1e-8,atol=1e-22)
        q['reproduced']=dict(file=t['replay'],sha=st.digest(f),gap=float(abs(q['est']/ref['est']-1)))
def launch(path,check=False):
    assert __debug__
    cfg=st.read(path)
    key=path.stem
    assert key.isidentifier()
    tasks=cfg['tasks']
    assert tasks and len({t['id'] for t in tasks})==len(tasks)
    assert all(t['id'].isidentifier() and t['method'] in ('fixed','sfr') and t['N']%100==0 and
               t['kappa']>1 and t['gap']>=1 and t['tau']>0 and t['ridge']>0 and t['sigma']>0 for t in tasks)
    school=cfg['adapter']
    assert school.isidentifier()
    out=ROOT/'results'/key; raw=ROOT/'raw'/key
    for p in [out,raw]:p.mkdir(parents=True,exist_ok=True)
    mod=import_module(school)
    with threadpool_limits(limits=1):
        tests,others=mod.check(cfg)
        files=[Path(st.__file__),Path(__file__),Path(mod.__file__),path]+list(map(Path,others))
        signature={p.relative_to(ROOT.parent).as_posix():st.digest(p) for p in files}
        print('preflight passed',key,len(tasks),flush=True)
        if check:return
        idx=out/'manifest.json'
        meta=dict(config=cfg,source=signature)
        if idx.exists():
            man=st.read(idx)
            assert all(man[k]==v for k,v in meta.items())
        else:
            man=dict(**meta,tests=tests,started=time.time(),version=sys.version,host=platform.node(),
                     pools=threadpool_info(),runs=[],status='running')
            st.save(idx,man)
        paired={}
        fails=0
        for i,t in enumerate(tasks):
            st.checkstop(raw)
            if (ROOT/'STOP').exists():raise InterruptedError('stopped by operator')
            nm=t['id'];f=out/(nm+'.json'); saved=raw/(nm+'.npz')
            if f.exists():
                q=st.read(f)
                assert q['task']==t
                if 'raw_sha' in q:assert st.digest(saved)==q['raw_sha']
            else:
                print(time.strftime('%H:%M:%S'),f'{i+1}/{len(tasks)}',nm,flush=True)
                q,a=mod.solve(t,raw)
                if q['status']=='completed':
                    audit(q,a,t)
                    np.savez(saved,**a)
                    q['raw_sha']=st.digest(saved)
                else:
                    assert q['status']=='failed' and a is None
                q.update(task=t)
                st.save(f,q)
                del a
            if q['status']=='completed':
                k=(t['width'],t['r'],t['transverse'],t['seed'],t.get('n',t.get('train')),t['test'],t['ridge'])
                val=tuple(q[u] for u in ('train_sha','test_sha','initial_par','initial_c','initial_u'))
                assert paired.setdefault(k,val)==val
                fails=0
            else:
                fails+=1
            row=dict(sha=st.digest(f),id=nm,**{p:q[p] for p in ('status','est','gradient','seconds','updates','mean_p','message') if p in q})
            if i>=len(man['runs']):
                man['runs'].append(row)
                st.save(idx,man)
                print(nm,*[round(q.get(k,0),9) for k in ('est','gradient','seconds')],q.get('updates'),q.get('message',''),flush=True)
            else:assert row==man['runs'][i]
            if fails>=2 or (fails and cfg['stage']!='dev'):raise RuntimeError('inspect numerical failure')
        assert all(st.digest(ROOT.parent/p)==sig for p,sig in signature.items())
        man.update(status='complete',finished=time.time())
        st.save(idx,man)
        print('COMPLETE',key,len(tasks),round(man['finished']-man['started'],1),flush=True)
if __name__=='__main__':
    conf=ROOT/sys.argv[1]
    (ROOT/'logs').mkdir(exist_ok=True)
    if '--check' in sys.argv:launch(conf,True)
    else:
        with (ROOT/'logs'/(conf.stem+'.log')).open('a',buffering=1,encoding='utf-8') as fp, contextlib.redirect_stdout(fp),contextlib.redirect_stderr(fp):
            print('PID',os.getpid(),time.ctime(),flush=True)
            try:launch(conf)
            except BaseException:traceback.print_exc();raise
