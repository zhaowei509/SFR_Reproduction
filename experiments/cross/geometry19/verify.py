"""Audit saved rotating-star trials without importing the solver or evaluating new fits."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import hashlib, json, sys
import numpy as np

def reference(z,t,p):
    """Independent polar form. The physical radius is rescaled before rotation."""
    r=np.abs(z)
    theta=np.angle(z)
    rho=r*(1+p['alpha']*r**5*np.cos(5*theta))**(-1./5)
    u0=2*rho*(1-rho**2)*np.cos(theta-p['omega']*t)
    scale=np.exp(p['rate']*t)
    return scale*u0/np.sqrt(1+u0**2*(scale*scale-1))

def check(directory,code_sha=None):
    d=Path(directory)
    a=json.loads((d/'summary.json').read_text())
    assert a['status']=='ok'
    if code_sha:assert a['sha256']==code_sha
    p=a['args']
    assert max(a['checks'].values())<1e-6
    results={'config':p,'scientific_sha':a['sha256']}
    with np.load(d/'raw.npz',allow_pickle=False) as raw,np.load(d/'fields.npz',allow_pickle=False) as f:
        def in_domain(z):
            return abs(z)**5*(1-p['alpha']*np.cos(5*np.angle(z)))<1
        t=raw['t']
        train=raw['train'];test=raw['test']
        assert len(train)==p['n'] and len(test)==p['test']
        assert not np.intersect1d(test,train).size
        assert np.all(in_domain(train)) and np.all(in_domain(test))
        np.testing.assert_allclose(t,np.linspace(0,1,101),rtol=0,atol=2e-15)
        ref=reference(test[None,:],t[:,None],p)
        np.testing.assert_allclose(raw['reference'],ref,rtol=0,atol=2e-13)
        mask=f['mask']
        full=f['x'][None,:]+1j*f['y'][:,None]
        assert np.array_equal(mask,in_domain(full))
        np.testing.assert_allclose(f['t'],np.arange(4)/3.,rtol=0,atol=1e-15)
        snapshots=reference(full[mask][None,:],f['t'][:,None],p)
        np.testing.assert_allclose(f['truth'][:,mask],snapshots,rtol=0,atol=2e-13)
        bd=f['boundary'][:,0]+1j*f['boundary'][:,1]
        assert np.max(abs(reference(bd,1,p)))<1e-11
        for method in ['fixed','sfr','tuned']:
            if method not in a:continue
            q=a[method]
            pred=raw[method+'_pred']
            assert np.isfinite(pred).all()
            def energy(y):
                v=np.sum(y**2,axis=1)
                return np.dot((v[:-1]+v[1:])*.5,np.diff(t))
            est=np.sqrt(energy(pred-ref)/energy(ref))
            rel=lambda a,b: np.sqrt(np.sum((a-b)**2,axis=1)/np.sum(b*b,axis=1))
            err=rel(pred,ref)
            np.testing.assert_allclose([est,err[-1],err.max(),err[0],np.max(abs(pred-ref))],
                [q[k] for k in ('est','final','peak','initial','max_abs')],atol=5e-14,rtol=1e-12)
            assert np.isnan(f[method][:,~mask]).all()
            np.testing.assert_allclose(rel(f[method][:,mask],snapshots),q['snapshot_errors'],atol=5e-14,rtol=1e-12)
            for j,k in [(0,0),(3,-1)]:
                param=raw[f'{method}_p{j}'];c=raw[f'{method}_c{j}']
                assert param.shape==(p['width'],3) and c.shape==(p['width']+1,)
                assert np.isfinite(param).all() and np.isfinite(c).all()
                X=test[:128];Z=X/(1+p['alpha']*np.real(X**5))**.2
                xy=Z if p['map']=='disk' else X
                y=xy.real[:,None]*param[:,0]+xy.imag[:,None]*param[:,1]+param[:,2]
                z=np.tanh(y) if p['net']=='tanh' else np.exp(-y*y/2)
                vals=(1-abs(Z)**2)*(z@c[:-1]+c[-1])
                tol=max(1e-10,80*np.finfo(float).eps*abs(c).sum())
                assert np.max(abs(vals-pred[k,:len(X)]))<tol
            assert q['boundary_max']<1e-9 and len(q['events'])==q['updates']
            if method=='sfr':
                assert np.array_equal(pred[0],raw['fixed_pred'][0])
                assert np.array_equal(raw['fixed_p0'],raw['sfr_p0'])
                assert np.array_equal(raw['fixed_c0'],raw['sfr_c0'])
                eligible=-p['gap']
                trig={e['step']:e for e in q['events']}
                for i,loss in enumerate(raw['sfr_loss']):
                    if i in trig:
                        event=trig[i]
                        assert i>=1 and i-eligible>=p['gap'] and event['pre']>p['tau']
                        assert 1<=event['p']<=p['width'] and event['ratio']<=p['kappa']*(1+1e-10)
                        np.testing.assert_allclose(loss,event['post'],rtol=1e-12,atol=0)
                        eligible=i
                    elif i and i-eligible>=p['gap']:
                        assert loss<=p['tau']
                assert len(trig)==len(q['events'])
            else:
                assert not q['events']
                assert np.array_equal(raw[method+'_p0'],raw[method+'_p3'])
            results[method]={'est':float(est),'absolute_difference':float(abs(est-q['est']))}
    return results

if __name__=='__main__':
    if len(sys.argv)<2:raise SystemExit('python -IB verify.py RUN_DIRECTORY [RUN_DIRECTORY ...]')
    sha=hashlib.sha256(Path(__file__).with_name('flower.py').read_bytes()).hexdigest()
    for directory in sys.argv[1:]:
        result=check(directory,sha)
        print(directory,'verified', *(f"{k}: {result[k]['est']:.8g}" for k in ['fixed','sfr','tuned'] if k in result))
