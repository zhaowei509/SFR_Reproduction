"""Check prediction arrays and early-time quadrature using stored inputs only."""
import csv,json,hashlib,zlib,sys
from pathlib import Path
import numpy as np
from statistics import mean, geometric_mean
root=Path(__file__).resolve().parents[1]
cross=root/'experiments/cross'
data=root/'experiments/results'
sys.path.insert(0,str(cross))
from reference import truth
from extra_truth import fields
def load(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def trap(q):return q[1:-1].sum()+.5*(q[0]+q[-1])
def rel(a,b):return np.sqrt(trap(np.sum((a-b)**2,axis=1))/trap(np.sum(b*b,axis=1)))
records=[]
for batch in ('main500','grad500','ranking','cost_front'):
    packet=json.loads(zlib.decompress((data/'sdtm'/(batch+'.z')).read_bytes()))
    entries={r['id']:r for r in packet['rows']}
    for f in sorted((cross/batch).glob('*.npz')):
        r=entries[f.stem]
        assert r['raw_sha']==sha(f) and r['record_sha']==sha(f.with_suffix('.json'))
        c=r['config']
        with np.load(f,allow_pickle=False) as z:
            u=z['u']
            assert u.shape==(101,4096) and len(z['loss'])==c['steps']+1
            np.testing.assert_allclose(z['states'][:,0],np.arange(101)/100,rtol=0,atol=3e-14)
        eq=c['problem']
        ref=fields(eq,4096)[0] if eq in ('hj','front') else truth(eq,4096)
        est=rel(u,ref)
        np.testing.assert_allclose(est,r['est'],rtol=1.e-9,atol=1.e-14)
        dx=f.with_name(f.stem+'_dx.npy')
        deriv=''
        if dx.is_file():
            assert sha(dx)==r['dx_sha']
            deriv=rel(np.load(dx,allow_pickle=False),fields(eq,4096)[1])
            np.testing.assert_allclose(deriv,r['dx_est'],rtol=1.e-9,atol=1.e-14)
        records.append([batch,f.stem,c['steps'],est,r['est'],deriv])
assert len(records)==25 and sum(r[-1]!='' for r in records)==5
out=root/'generated'
out.mkdir(exist_ok=True)
with (out/'control_predictions.csv').open('w',newline='') as fp:
    w=csv.writer(fp);w.writerow(['batch','id','steps','E_st','recorded_E_st','derivative_E_st']);w.writerows(records)
a=data/'followup19'
early=a/'refc19/early.npz'
assert sha(early)==load(early.with_suffix('.json'))['sha']
with np.load(early,allow_pickle=False) as z:ref=z['truth']
p=a/'rough19dense/export'
man=load(p/'manifest.json')
orig=a/'rough19test/export/manifest.json'
assert sha(orig)==man['parent']
results=[]
for row,r in zip(man['rows'],load(orig)['rows'],strict=True):
    assert row['id']==r['id']
    f=p/(row['id']+'.npz')
    assert row['sha']==sha(f)
    with np.load(f,allow_pickle=False) as z:energy=np.sum((z['u']-ref)**2,axis=1)
    full=np.square(r['metrics']['err_norm'])
    np.testing.assert_allclose(np.sqrt(energy[[0,-1]]),np.sqrt(full[:2]),atol=1e-9,rtol=0)
    first=trap(energy)*.0001
    results.append([r['id'],r['config']['arm'],first/(first+.01*trap(full[1:]))])
shares=[z[-1] for z in results if z[1]=='omp']
assert len(shares)==5 and round(mean(shares)*100)==46
with (out/'initial_interval.csv').open('w',newline='') as fp:
    w=csv.writer(fp);w.writerow(['id','arm','initial_share']);w.writerows(results)
for eq,expected in [('burgers',[1.26e-8,3.53e-9,3.56e-9]),('front',[3.74e-5,1.70e-5,5.40e-6])]:
    for lam,v in zip([1.e-22,1.e-20,1.e-18],expected):
        vals=[]
        for r in load(a/'reg19qr/records.json')['rows']:
            if r['problem']!=eq or r['lam']!=lam:continue
            vals.append(np.sqrt(trap(np.square(r['err_norm']))/trap(np.square(r['ref_norm']))))
        assert len(vals)==3 and float('%.3g'%geometric_mean(vals))==v
print('Verified control arrays, early-time shares and ridge parameter results.')
