"""Read-only check of full prediction histories on the workstation, with alternative reference formulas.
Use only archived NPZ/JSON and the specified parametrizations. No solver import and no time stepping.
"""
import sys,os
for var in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[var]='1'
from pathlib import Path
from math import pi
import numpy as np,hashlib,json
from functools import lru_cache
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def grid(n):
    v=(np.arange(n)+.5)*2/n-1.
    return np.column_stack((np.repeat(v,n),np.tile(v,n)))
def hj_truth(n,nu):
    # Positive heat kernel, an offset source grid and a different quadrature order.
    # Both spatial derivatives are obtained from the kernel, not the initial gradients.
    k=int(np.ceil(350*np.sqrt(.015/nu)/2)*2)
    x=(np.arange(k)+.5)*2/k-1;z=(np.arange(n)+.5)*2/n-1
    def initial(a):
        return (np.cos(pi*a[:,None])+np.cos(pi*a)+.35*np.cos(pi*(a[:,None]+a)))/(2*pi)
    h=initial(z);vx=-(np.sin(pi*z[:,None])+.35*np.sin(pi*(z[:,None]+z)))/2
    H=np.exp(-initial(x)/(2*nu))
    a=[np.stack([h,vx,vx.T])]
    for j in range(1,101):
        K=0.;D=0.;sig=4*nu*j/100.
        for shift in (-2,0,2):
            y=z[:,None]-x+shift
            q=np.exp(-y**2/sig)*(2/k)/np.sqrt(pi*sig)
            K+=q;D+=y*q
        w=K@H@K.T
        vx=(D@H@K.T)/w/(j/100.)
        a.append(np.stack([-2*nu*np.log(w),vx,vx.T]))
    return np.array(a).reshape(101,3,n*n)
def inverse(X,t,q):
    case=q.get('case','twist')
    x,y=X[:,0],X[:,1]
    if case in ('disk','lobes'):
        r=np.sqrt(x*x+y*y); theta=np.arctan2(y,x)
        rho=r*(1+q['alpha']*r**5*np.cos(5*theta))**(-1/5)
        angle=2*np.arctan2(np.exp(-q['omega']*t*rho)*np.sin(theta/2),np.cos(theta/2))
        return 2*(1-rho**2)*rho*np.sin(angle)
    if case in ('shear','compress'):
        # Independent integration of transverse modulation with a 20-point Legendre rule.
        u,w=np.polynomial.legendre.leggauss(20)
        times=(u+1)*t/2
        v=np.sin(pi*(y[:,None]-q['cy']*times))
        if q['dim']==3:v*=np.cos(pi*(X[:,2,None]-q['cz']*times))
        a=t*q['adv']+q['shear']*(v@w)*t/2
        if case=='compress':
            v0=np.tan(pi*x/2)*np.exp(-pi*a)
            return 2*v0/(1+v0*v0)
        init=np.sin(pi*(x-a))
    else:
        z=X[:,2]
        d=1.-x*x-y*y-z*z
        theta=q.get('spin',pi/2)*t*((1+z) if case=='twist' else 1.)
        c,s=np.cos(theta),np.sin(theta)
        if case=='focus':
            r=np.sqrt(x*x+y*y+z*z)
            h=np.exp(q['speed']*r*t)
            return 4*d*r*(c*y+s*z)/((r+x)*h+(r-x)/h)
        X0=x*c+y*s;Y0=y*c-x*s
        if case=='saddle':X0=X0+.25*(Y0**2-z**2)
        init=2*d*X0
    return np.exp(q['rate']*t)*init/np.sqrt(1+np.expm1(2*q['rate']*t)*init**2)
def values(X,t):
    w=np.stack([inverse(X,j/100.,t) for j in range(101)])
    g=np.column_stack([(8*(inverse(X+e*1.e-5,1.,t)-inverse(X-e*1.e-5,1.,t))-
        (inverse(X+e*2.e-5,1.,t)-inverse(X-e*2.e-5,1.,t)))/(12.e-5) for e in np.eye(X.shape[1])])
    return w,g
def metric(U,R):
    E=np.square(U-R).reshape(101,-1).sum(1)
    D=np.square(R).reshape(101,-1).sum(1)
    return np.sqrt(np.sum(E[:-1]+E[1:])/np.sum(D[:-1]+D[1:])),np.sqrt(E[-1]/D[-1])
def check(batch,full):
    assert batch.isidentifier()
    folder=root/'results'/batch
    idx=read(folder/'manifest.json')
    assert idx['status']=='complete' or (batch=='d08_width' and len(idx['runs'])==21 and all(v['status']=='failed' for v in idx['runs'][-2:]))
    cfg=idx['config'];H=cfg.get('underlying',cfg['adapter'])=='hj'
    ref={}
    results={}
    assert len(cfg['tasks'])==len(idx['runs']) or batch=='d08_width'
    for t,b in zip(cfg['tasks'],idx['runs']):
        key=t['id']
        f=folder/(key+'.json')
        assert b['id']==key and sha(f)==b['sha']
        q=read(f)
        assert q['task']==t
        if q['status']!='completed':
            results[key]=dict(status=q['status']);continue
        fn=root/'raw'/batch/(key+'.npz')
        assert q['raw_sha']==sha(fn)
        if not full:
            results[key]=dict(raw_sha=q['raw_sha']);continue
        with np.load(fn) as r:
            if H:
                X=grid(t['train']);Z=grid(t['test'])
                W=r['u'];U=W[:,0];G=W[-1,1:].T
            else:
                X=r['X'];Z=r['Z'];U=r['U'];G=r['grad']
            assert q['initial_u']==stamp(W[0] if H else U[0])
            assert stamp(X)==q['train_sha'] and stamp(Z)==q['test_sha']
            assert len(np.unique(np.vstack([X,Z]),axis=0))==len(X)+len(Z)
            if q['test_sha'] not in ref:
                if H:
                    V=hj_truth(t['test'],cfg['nu'])
                    ref[q['test_sha']]=(V[:,0],V[-1,1:].T,V[:,1:])
                else:ref[q['test_sha']]=(*values(Z,t),None)
            Y,G0,Yg=ref[q['test_sha']]
            E,F=metric(U,Y)
            D=np.linalg.norm(G-G0)/np.linalg.norm(G0)
            gaps=[abs(E/q['est']-1),abs(F/q['final']-1),abs(D/q['gradient']-1)]
            if H:gaps.append(abs(metric(W[:,1:],Yg)[0]/q['grad_st']-1))
            assert max(gaps)<1e-6,(batch,key,gaps)
            pars=r['par']; cs=r['c']
            assert stamp(pars[0])==q['initial_par'] and stamp(cs[0])==q['initial_c']
            gen=np.random.default_rng([t['seed'],0])
            pre=gen.uniform(-t['r'],t['r'],(t['width'],pars.shape[-1]-1))
            assert cfg['adapter']=='aspect_cpu' and 0<t['transverse']<=1
            pre[:,2:]*=t['transverse']
            np.testing.assert_array_equal(pars[0],np.c_[pre,gen.normal(size=t['width'])])
            if H or t.get('case') in ('shear','compress'):
                L=np.stack([np.sin(pi*Z),np.cos(pi*Z)],axis=2).reshape(len(Z),-1);d=1.
            else:
                L=Z;d=1-np.sum(Z**2,axis=1)
                if 'alpha' in t:
                    z=Z[:,0]+1j*Z[:,1]
                    d=1-abs(z/(1+t['alpha']*(z**5).real)**.2)**2
            delta=[]; scale=0.
            for k in (0,-1):
                p=pars[k];c=cs[k];v=d*(np.tanh(L@p[:,:-1].T+p[:,-1])@c[:-1]+c[-1])
                gap=np.linalg.norm(v-U[k])/np.linalg.norm(Y[k]);delta.append(float(gap))
                scale=max(scale,gap/np.maximum(np.linalg.norm(U[k]-Y[k])/np.linalg.norm(Y[k]),1.e-15))
            assert delta[-1]<max(1e-10,1e-3*F),(key,delta)
            assert len(r['loss'])==t['N']+1
            results[key]=dict(raw_sha=q['raw_sha'],relative_metric_gaps=gaps,prediction_gaps=delta)
    report=dict(batch=batch,scope='full' if full else 'raw_sha',script=sha(Path(__file__)),manifest=sha(folder/'manifest.json'),runs=results)
    report_dir=root/'checks';report_dir.mkdir(exist_ok=True)
    (report_dir/(batch+'.json')).write_text(json.dumps(report,indent=1))
    print(batch,len(results),'verified',max([max(v['relative_metric_gaps']) for v in results.values() if 'relative_metric_gaps' in v]+[0]),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name!='--full':check(name,'--full' in sys.argv)
