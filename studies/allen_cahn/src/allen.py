"""Published Allen--Cahn tasks, solved with the frozen original feature update and QR/OMP.
The Allen--Cahn data files are only read AFTER all targets are computed. Grid points are built analytically.
"""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/'jcp21')]
from types import SimpleNamespace as NS
from math import pi
import study as st
from scipy.stats.qmc import Sobol
import numpy as np
from threadpoolctl import threadpool_limits
import acjet as jet,ac_audit as audit,torch
import junction as jo
from periodic import Basis as Core
from parse3 import sha
import time,itertools
F=jo.F
cpu=lambda t:t.detach().cpu().numpy()
class Basis(Core):
    """The fixed embedding of symmetric cosine coordinates enforces periodicity and known symmetries."""
    def __init__(self,X,Z,par,t):
        self.par=par;self.params=jo.gpu(par)
        self.train=jet.cols(X,self.params,t.mode)
        self.A=self.train[0]
        self.test=jet.cols(Z,self.params,t.mode,False)
        self.Q,self.R=torch.linalg.qr(torch.cat([self.A,t.ridge**.5*torch.eye(t.width+1,device=X.device,dtype=X.dtype)]))
def sample(d,n,point_seed):
    a=Sobol(d,scramble=True,seed=point_seed).random_base2(int(np.log2(n)))
    assert n==len(a) and np.all(a>0) and np.all(a<1)
    t=np.array(list(itertools.combinations_with_replacement(range(65),d)))
    t=t[np.argsort(t@65**np.arange(d))]/64.
    assert np.min(np.abs(64*a-np.rint(64*a)))>0
    return a,t
def draw(t):
    g=np.random.default_rng([t.seed,0])
    return np.c_[g.uniform(-t.r,t.r,(t.width,t.dim)),g.normal(size=t.width)]
def code():
    return {Path(f).name:sha(Path(f))for f in [__file__,jet.__file__,F.__file__,jo.__file__,audit.__file__,st.__file__,H/'periodic.py']}
def score(d,Z,U):
    # Full-grid residual sums via the orbit means. Account exactly for any lack of reference symmetry.
    file=H/f'grid{d}.npz';grid=st.read(H/f'grid{d}.json')
    assert sha(file)==grid['grid']
    with np.load(file,allow_pickle=False) as f:
        assert np.array_equal(f['pts'],Z)
        e=((U-f['mu'])**2)@f['counts']+f['residual'];n=f['norm']
    q=e/n;w=np.ones_like(e);w[[0,-1]]=.5
    return dict(est=np.sqrt((w@e)/(w@n)),public=np.sqrt(np.sum(e)/np.sum(n)),initial=np.sqrt(q[0]),final=np.sqrt(q[-1]),
                peak=np.sqrt(np.max(q)),err2=e.tolist(),den2=n.tolist(),reference=grid['reference'])
def step(t,B,X,c,h):
    chunk=min(len(X),max(128,(400000//t.width//64)*64))
    out=[jet.rk4(jet.jet(block,B.params,c,t.mode),h,t.dim)for block in X.split(chunk)]
    return torch.cat(out)
@torch.no_grad()
def integrate(t,path):
    a,z=sample(t.dim,t.train,t.point_seed)
    div=100 if t.dim==2 else 50
    assert t.N%div==0 and t.N%4==0 and t.mode=='sym'
    X,Z=jo.gpu(a),jo.gpu(z)
    h=1./t.N;history=[];events=[];last=-t.gap;loss=[];fields=[];P=[];C=[];cn=[]
    t0=jo.now()
    B=Basis(X,Z,draw(t),t)
    startup=jo.now()
    for j in range(t.N+1):
        if j%100==0:
            st.checkstop(path)
            if (H/'STOP').exists():raise InterruptedError()
        if j==0:g=jo.gpu(audit.ic(a))
        elif j<=3:g=step(t,B,X,c,h)
        else:g=jet.bdf(history,h)
        c,state,e,y=B.fit(g)
        if t.method=='sfr' and j and e>t.tau and j-last>=t.gap:
            ids,ratio=B.select(g,y,t)
            new=F.renew(B.par,cpu(c),ids,j,t)
            assert np.array_equal(new[:len(ids)],B.par[ids])
            prev=e
            B=Basis(X,Z,new,t)
            c,state,e,y=B.fit(g)
            assert ratio<=t.kappa*(1+1.e-8)
            events.append(dict(step=j,p=len(ids),ratio=float(ratio),pre=float(prev),post=float(e)))
            last=j
        history=(history+[state])[-4:]
        loss.append(float(e));cn.append(float(c.norm()))
        if j==3:rk=jo.now()
        if j%(t.N//4)==0:P.append(B.par.copy());C.append(cpu(c).copy())
        bad=not np.isfinite(e) or not float(state[0].abs().max())<3.
        if j%(t.N//div)==0:
            fields.append(cpu(B.evaluate(c)))
            bad=bad or not np.isfinite(fields[-1]).all() or not np.max(abs(fields[-1]))<3.
        if bad:return dict(status='failed',stopped=j,seconds=jo.now()-t0,updates=len(events),task=vars(t)),None
    dt=jo.now()-t0
    U=np.stack(fields)
    assert len(U)==div+1 and len(loss)==t.N+1
    refit={event['step']:event for event in events}
    last=-t.gap
    for j in range(1,t.N+1):
        e=refit[j]['pre'] if j in refit else loss[j]
        assert (j in refit)==(t.method=='sfr' and j-last>=t.gap and e>t.tau)
        if j in refit:
            assert loss[j]==refit[j]['post']
            last=j
    raw=dict(X=a,Z=z,U=U,par=np.stack(P),c=np.stack(C),loss=np.array(loss),cnorm=np.array(cn))
    assert all(np.isfinite(v).all() for v in raw.values())
    q=score(t.dim,z,U)
    q.update(status='completed',task=vars(t),seconds=dt,setup=startup-t0,rk4=rk-startup,events=events,updates=len(events),
             train_sha=st.stamp(a),test_sha=st.stamp(z),initial_par=st.stamp(P[0]),initial_c=st.stamp(C[0]),maxnorm=max(cn))
    return q,raw
def begin(key):
    assert key.isidentifier()
    jobs=st.read(H/(key+'.json'))
    dest=H/'allen'/key;dest.mkdir(exist_ok=True,parents=True)
    raw=dest/'raw';raw.mkdir(exist_ok=True)
    tasks=jobs['tasks']
    assert len({q['id']for q in tasks})==len(tasks)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    tests={}
    for t in tasks:
        assert t['method'] in ['sfr','fixed'] and t['width']<t['train'] and t['mode']=='sym' and t['id'].isidentifier()
        assert t['dim']==tasks[0]['dim'] and t['N']%100==0 and t['ridge']>0.
    d=t['dim']
    tests['cpu']=audit.preflight(d,'sym');tests['gpu']=audit.preflight(d,'sym','cuda')
    tests['omp']=st.precheck(F.prefix)
    info=dict(config=jobs,code=code(),checks=tests,gpu=torch.cuda.get_device_name(),torch=torch.__version__)
    f=dest/'manifest.json'
    if f.exists():
        old=st.read(f);assert old['config']==jobs and old['code']==info['code']
    else:st.save(f,info)
    print(key,'checks passed',flush=True)
    paired={};fails=0
    for j,t in enumerate(tasks):
        name=t['id'];file=dest/(name+'.json');blob=raw/(name+'.npz')
        if file.exists():
            q=st.read(file);assert q['task']==t
            if q['status']=='completed':assert sha(blob)==q['raw_sha']
        else:
            q,v=integrate(NS(**t),dest)
            if v is not None:
                with blob.open('wb')as w:np.savez(w,**v)
                q['raw_sha']=sha(blob)
            st.save(file,q)
        if q['status']=='completed':
            idx=tuple(t[r] for r in ['seed','width','r','ridge','train'])
            val=[q[k]for k in ['initial_par','initial_c','train_sha','test_sha']]
            assert paired.setdefault(idx,val)==val
            fails=0
        else:fails+=1
        print(key,j+1,name,q['status'],q.get('est'),round(q['seconds'],2),q['updates'],flush=True)
        if fails>=2 or (fails and jobs['stage']=='confirm'):raise ValueError('diagnosis needed')
    assert code()==info['code']
    st.save(dest/'complete.json',dict(manifest=sha(f),records={t['id']:sha(dest/(t['id']+'.json'))for t in tasks}))
if __name__=='__main__':
    with threadpool_limits(limits=1):begin(sys.argv[1])
