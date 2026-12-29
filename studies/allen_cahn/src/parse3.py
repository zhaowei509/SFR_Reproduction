"""Validate the released zip by its SHA-256, parse ASCII data into an atomic numeric file."""
import numpy as np,hashlib,json,sys,zipfile,math,re
from pathlib import Path
H=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*2**20),b''):h.update(b)
    return h.hexdigest()
def verify(z):
    a=json.loads((H/'ca_assets.json').read_bytes())[0]['data'][0]
    assert z.stat().st_size==a['size'] and 'sha256:'+sha(z)==a['digest']
def label(line):
    return float(line.split('=')[1].strip().split()[0].rstrip(':'))
def parse():
    z=H/'ac_3d.zip';verify(z)
    x=np.linspace(-1,1,129)
    out=H/'truth3.npy';tmp=out.with_suffix('.tmp')
    t=np.arange(51)/50
    if not out.exists():
        with zipfile.ZipFile(z) as a:
            name,=[k for k in a.namelist() if k.lower().endswith('ac_3d.txt')]
            assert a.getinfo(name).file_size<4e9
            data=np.lib.format.open_memmap(tmp,mode='w+',dtype='<f8',shape=(51,129,129,129))
            with a.open(name) as f:
                def line():
                    s=f.readline()
                    while s and not s.strip():s=f.readline()
                    return s.decode().strip()
                for tag in ['Time','X','Y','Z']:
                    s=line()
                    assert s.startswith('# '+tag+' Grid'),s[:50]
                    vals=np.fromstring(line(),sep=' ')
                    np.testing.assert_allclose(vals,t if tag=='Time' else x,rtol=0,atol=2.e-14)
                assert line()=="# Solution data (51x129x129x129):"
                for i,tt in enumerate(t):
                    s=line()
                    assert s.startswith('# t =') and abs(label(s)-tt)<1e-10,s[:50]
                    for j,zz in enumerate(x):
                        s=line()
                        assert s.startswith('# z =') and abs(label(s)-zz)<1.e-5,s[:50]
                        v=np.fromstring(b''.join(f.readline() for _ in range(129)).decode(),sep=' ')
                        assert v.size==129**2
                        data[i,j]=v.reshape(129,129)
                    if i%10==0:print(i,np.min(data[i]),np.max(data[i]),flush=True)
                assert not line()
            data.flush();del data
        tmp.rename(out)
    v=np.load(out,allow_pickle=False,mmap_mode='r')
    a,b,c=np.meshgrid(x,x,x,indexing='ij',sparse=True)
    ic=np.cos(np.pi*a)*np.cos(np.pi*b)*np.cos(np.pi*c)*(1-np.exp(-a*a-b*b-c*c))
    init=np.max(abs(ic-v[0]));print('max IC delta',init)
    assert init<1e-9
    gaps=[]
    for q in v:
        assert np.isfinite(q).all() and np.max(abs(q))<1.02
        gaps.append([np.max(abs(q-qp))for qp in [q[::-1],q[:,::-1],q[:,:,::-1],q.swapaxes(0,1),q.swapaxes(1,2)]])
    dif=np.max(gaps,axis=0)
    stamp=dict(sha=sha(out),input=sha(z),shape=list(v.shape),init=float(init),symmetry=dif.tolist())
    print(stamp)
    fn=H/'truth3.json'
    if not fn.exists():fn.write_text(json.dumps(stamp,indent=1))
    assert stamp==json.loads(fn.read_text()) and max(dif)<1e-7
if __name__=='__main__':parse()
