"""Locked independent validation on mapped domains. Invoke from cross/.
No observed test error influences the parameters, case order or first-seed plots.
"""
import sys, os, hashlib, json, subprocess, time, itertools, argparse
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[k]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
COMMON=HERE if (HERE/'flower.py').exists() else HERE.parent/'flower'
sys.path[:0]=[str(COMMON),str(HERE)]
import verify
SEEDS=[715301,715309,715313,715339,715361]
ARMS=['fixed','sfr','tuned']
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(path,obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)
def compression_reference(z,t,p):
    # independent inverse angular map, without a hyperbolic denominator
    r=np.abs(z);a=np.angle(z)
    rho=r*(1+p['alpha']*r**5*np.cos(5*a))**(-1./5)
    t0=2*np.arctan2(np.exp(-p['omega']*t*rho)*np.sin(a/2),np.cos(a/2))
    return 2*(1-rho*rho)*rho*np.sin(t0)
def audit(d,key,pde,exp):
    original=verify.reference
    try:
        if pde=='compression':verify.reference=compression_reference
        info=verify.check(d,digest(COMMON/'flower.py'))
    finally:
        verify.reference=original
    obj=json.loads((d/'summary.json').read_text())
    md=dict(id=key,problem=pde,summary=obj,audit=info,raw_sha=digest(d/'raw.npz'),fields_sha=digest(d/'fields.npz'))
    with np.load(d/'raw.npz',allow_pickle=False) as f:
        truth=f['reference']
        md['reference_energy']=np.sum(truth*truth,axis=1).tolist()
        for m in ARMS:
            err=f[m+'_pred']-truth
            md[m+'_energy']=np.sum(err*err,axis=1).tolist()
        if obj['args']['seed'] in [SEEDS[0],20261219]:
            dest=exp/(key+'.npz')
            np.savez_compressed(dest,**{k:f[k] for k in f.files if k.split('_')[-1][:1] in ['p','c'] and k[-1:].isdigit()})
            md['params_sha']=digest(dest)
    dump(exp/(key+'.json'),md)
    return {m:obj[m]['est'] for m in ARMS}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    dest=args.out
    dest.mkdir(exist_ok=False)
    exp=dest/'export'
    exp.mkdir()
    src=dict(flower=COMMON/'flower.py',compression=HERE/'compression.py')
    seeds=[20261219] if args.smoke else SEEDS
    cases=[]
    for seed,pr,alpha,net in itertools.product(seeds,src,[0.,.55],['tanh','gaussian']):
        if args.smoke and (pr,alpha,net) not in [('flower',.55,'tanh'),('compression',0.,'gaussian')]:continue
        key=f"{pr}_{'disk' if not alpha else 'star'}_{net}_{seed}"
        settings=dict(alpha=alpha,seed=seed,net=net,grid=121 if seed==SEEDS[0] else 81,r=1.,sigma=.65,
                      gap=12,tau=1e-10,steps=300,n=1600,width=180,test=4096,ridge=1e-20,kappa=100.,
                      **{'tuned-r':3. if net=='tanh' else 4.})
        cases.append(dict(id=key,pde=pr,settings=settings))
    paths=[*src.values(),COMMON/'verify.py',HERE/'batch.py']
    man=dict(plan=cases,status='running',passed=[],sha={p.name:digest(p) for p in paths})
    fn=exp/'manifest.json'
    dump(fn,man)
    start=time.perf_counter()
    try:
        for case in cases:
            key=case['id'];d=dest/key
            if Path('STOP').exists() or (dest/'STOP').exists():raise InterruptedError('STOP')
            cmd=[sys.executable,'-IB',str(src[case['pde']]),'--out',str(d)]
            for k,v in case['settings'].items():cmd+=['--'+k,str(v)]
            res=subprocess.run(cmd,timeout=150,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            (dest/(key+'.log')).write_bytes(res.stdout)
            if res.returncode:raise ValueError(res.stdout.decode(errors='replace')[-1000:])
            m=audit(d,key,case['pde'],exp)
            man['passed'].append(key)
            man['elapsed']=round(time.perf_counter()-start,3)
            print(len(man['passed']),key,*(f'{v:.4g}' for v in m.values()),man['elapsed'],flush=True)
            dump(fn,man)
    except Exception as err:
        man.update(status='failed',at=key,error=repr(err))
        dump(fn,man)
        raise
    man.update(status='complete',export_sha={p.name:digest(p) for p in exp.iterdir() if p!=fn})
    dump(fn,man)
if __name__=='__main__':main()
