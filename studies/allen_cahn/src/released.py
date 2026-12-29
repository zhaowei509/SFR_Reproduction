"""Forward-only reevaluation of Chenrui-Z/Causal-Attention on authors' full Allen--Cahn grids.
Reimplementation of the TXY/TXYZ Fourier input and mMLP_Tanh_XN gates, original repo MIT.
Uses numeric arrays exclusively. No training or checkpoint selection."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import torch,numpy as np,json,hashlib,time,math,itertools
from parse3 import sha
def read(p):return json.loads(p.read_bytes())
def data(d):
    if d==2:
        h=H.parent/'fixed24'/'ca2'
        a=read(h/'meta.json')
        assert sha(h/'truth.npz')==a['ref']
        with np.load(h/'truth.npz',allow_pickle=False) as z:u=z['U'].copy()
        return a,h/'weights.npz',u
    a=read(H/'meta3.json')
    truth=read(H/'truth3.json')
    assert sha(H/'truth3.npy')==truth['sha']
    u=np.load(H/'truth3.npy',mmap_mode='r',allow_pickle=False)
    a['ref']=truth['sha']
    return a,H/'weights3.npz',u
def encode(pos,d):
    freq=torch.arange(1,5-d,dtype=pos.dtype,device=pos.device)
    # d=2 -> frequencies 1,2; d=3 -> 1
    th=(freq*math.pi)*pos.unsqueeze(-1)
    cols=[(torch.cos(q),torch.sin(q)) for q in th.unbind(1)]
    terms=[torch.ones_like(pos[:,0:1])]+[v for pair in cols for v in pair]
    for c,g in itertools.combinations(cols,2):
        for x,y in itertools.product(c,g):
            terms.append((x[:,None,:]*y[:,:,None]).flatten(1))
    if d==3:
        for z in cols[2]:
            for x,y in itertools.product(*cols[:2]):terms.append(x*y*z)
    return torch.cat(terms,dim=1)
def call(a,lst):
    lin=lambda x,j:torch.nn.functional.linear(x,lst[2*j],lst[2*j+1])
    u,v=torch.tanh(lin(a,7)),torch.tanh(lin(a,8))
    for j in range(6):
        b=torch.tanh(lin(a,j))
        a=(1-b)*u+b*v
    return lin(a,6)[:,0]
def predict(q,t,params):
    u=[]
    for v in q.split(32768):
        u.append(call(torch.cat([torch.full_like(v[:,:1],t),v],dim=1),params))
    return torch.cat(u)
def score(E,D):
    v=np.ones(len(E));v[[0,-1]]=.5
    return dict(public=float(np.sqrt(np.sum(E)/np.sum(D))),est=float(np.sqrt(v@E/(v@D))),
                initial=float(np.sqrt(E[0]/D[0])),final=float(np.sqrt(E[-1]/D[-1])),
                err2=E,den2=D)
@torch.no_grad()
def run(d):
    t0=time.perf_counter()
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    meta,weights,truth=data(d)
    assert sha(weights)==meta['nets'] and truth.shape==((101 if d==2 else 51),)+(129,)*d
    p=torch.linspace(-1.,1.,129,device='cuda')
    pos=torch.cartesian_prod(*([p]*d))
    enc=encode(pos,d)
    assert enc.shape[1]+1==26+2*(d-2)
    result=dict(dim=d,release=meta,source=sha(Path(__file__)),device=torch.cuda.get_device_name(),
                torch=torch.__version__,precision='float32, TF32 off',models={})
    with np.load(weights,allow_pickle=False) as f:
        for key,orig in meta['models'].items():
            pars=[torch.as_tensor(f[f'{key}_{i+(6 if d==2 else 0)}'],device='cuda') for i in range(18)]
            assert sum(q.numel()for q in pars)==orig['parameters']
            out=H/('pred_ac%d_'%d+key+'.npy');tmp=out.with_suffix('.pending')
            a=np.lib.format.open_memmap(tmp,mode='w+',dtype='<f4',shape=truth.shape)
            e=[];n=[]
            for j,tt in enumerate(np.linspace(0,1,len(truth))):
                u=predict(enc,float(tt),pars).cpu().numpy().reshape(truth.shape[1:])
                assert np.isfinite(u).all()
                a[j]=u
                e.append(float(np.sum((u-truth[j])**2)))
                n.append(float(np.sum(truth[j]**2)))
            a.flush();del a
            r=score(e,n)
            print(d,orig['name'],'log',orig['expected'],'full',r['public'],'trapz',r['est'],flush=True)
            assert math.isclose(r['public'],orig['expected'],rel_tol=8.e-5,abs_tol=1.e-8)
            if out.exists():assert sha(out)==sha(tmp);tmp.unlink()
            else:tmp.rename(out)
            r.update(prediction=sha(out),name=orig['name'])
            result['models'][key]=r
    f=H/f'published{d}.json'
    if not f.exists():f.write_text(json.dumps(result,indent=1))
    assert read(f)==result
    print('rechecked',d,time.perf_counter()-t0)
if __name__=='__main__':
    for i in sys.argv[1:]:run(int(i))
