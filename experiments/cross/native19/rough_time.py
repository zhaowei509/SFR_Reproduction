"""Integrate squared errors on t in [0,.01] at the native 1e-4 time step.
Independent heat/reaction split with step doubling and extrapolation. Compare to
the primary RK4 spectral reference at all shared times. Preserve the main E_st.
"""
from pathlib import Path
import sys,json,statistics as st
sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit as a,rough_ref as ref
from audit import np,read,sha,R,write,O
from scipy.fft import rfft,irfft
def split(k):
    x=-1+2*(np.arange(4096)+.5)/4096
    out=[x*x*np.cos(np.pi*x)]
    for i,(n,sub,steps) in enumerate([(65536,50*k,10),(16384,5*k,90)]):
        dt=1.e-4/sub
        freq=np.arange(n//2+1)
        c=ref.initial(freq) if not i else (rfft(y).real/len(y))[:len(freq)].copy()
        c[-1]=0.
        y=irfft(c*n,n=n)
        heat=np.exp(-1.e-4*(freq*np.pi)**2*dt)
        z=np.exp(-5*dt)
        def half(v):return v/np.sqrt(z+(1-z)*v*v)
        for j in range(steps):
            for _ in range(sub):y=half(irfft(rfft(half(y)).real*heat,n=n))
            out.append(y[n//8192::n//4096].copy())
    return np.stack(out)
def reference():
    dest=R/'refc19'
    orig=np.load(dest/'reference.npz')['truth']
    coarse=split(1);fine=split(2)
    y=(4*fine-coarse)/3.
    err=np.max(abs(y[[0,1,2,3,10,100]]-orig[:6]))
    assert err<1.e-9 and y.shape==(101,4096),err
    path=dest/'early.npz'
    np.savez_compressed(path,truth=y)
    meta=dict(sha=sha(path),driver=sha(Path(__file__)),match=float(err),refinement=float(np.max(abs(fine-coarse))))
    (dest/'early.json').write_text(json.dumps(meta,indent=2))
    print(meta)
def run():
    meta=read(R/'refc19'/'early.json')
    path=R/'refc19'/'early.npz'
    assert meta['sha']==sha(path) and meta['driver']==sha(Path(__file__))
    truth=np.load(path)['truth']
    prior,rr=a.load('rough','test')
    d=R/'rough19dense'/'export';man=read(d/'manifest.json')
    assert man['status']=='complete' and man['driver']==sha(Path(__file__).with_name('rough_prefix.py'))
    assert man['parent']==sha(R/'rough19test'/'export'/'manifest.json') and len(man['rows'])==len(rr)
    rows=[];curves=[];allk={}
    def trapezoid(q,h):return h*(q[1:-1].sum()+.5*(q[0]+q[-1]))
    for q,full,c in zip(man['rows'],prior['rows'],rr):
        key=q['id']
        assert key==full['id']==c['id'] and q['sha']==sha(d/(key+'.npz'))
        pred=np.load(d/(key+'.npz'))['u']
        early=np.sum((pred-truth)**2,1)
        den=np.sum(truth**2,1)
        fullerr=np.square(full['metrics']['err_norm']);fullnorm=np.square(full['metrics']['ref_norm'])
        np.testing.assert_allclose(np.sqrt(early[[0,100]]),np.sqrt(fullerr[:2]),rtol=0.,atol=1.e-9)
        g={k:c[k] for k in ('method','index','r','cap','seed')}
        key=(g['method'],g['index'])
        late=trapezoid(fullerr[1:],.01);norm=trapezoid(fullnorm[1:],.01)
        dts={}
        for j in (100,10,5,2,1):
            start=trapezoid(early[::j],1.e-4*j)
            val=np.sqrt((start+late)/(trapezoid(den[::j],1.e-4*j)+norm))
            dts['every_'+str(j)]=float(val)
            if j==100:assert abs(c['est']-val)<1.e-12
        row=dict(**g,est=c['est'],**dts,first_share=start/(start+late),frac_change=dts['every_1']/dts['every_100']-1)
        rows.append(row)
        allk.setdefault(key,[]).append(row)
        for i,v in enumerate(np.sqrt(early/den)):curves.append(dict(**g,step=i,t=i*.0001,relative=v))
    write('rough_dense',rows);write('rough_dense_curves',curves)
    results=[]
    for key,data in allk.items():
        s={k:data[0][k] for k in ('method','r','cap')}
        s.update(n=len(data),**{k:st.geometric_mean(z[k] for z in data) for k in ('est','every_10','every_5','every_2','every_1')},
                 fraction=st.mean(d['first_share'] for d in data))
        results.append(s)
        print(s['method'],s['r'],s['est'],s['every_1'],s['fraction'])
    write('rough_dense_summary',results)
if __name__=='__main__':
    if '--reference' in sys.argv:reference()
    else:run()
