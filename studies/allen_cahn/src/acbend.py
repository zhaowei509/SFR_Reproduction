"""Fixed smooth periodic input coordinates for the published auxiliary AC benchmarks.
Use a regularized half-angle cosine. It resolves the region where the derivative of cos(pi*x)
vanishes at a periodic seam. Symmetric sums and the interaction of the first harmonics are
shared by both Fixed and SFR. Nothing in this mapping depends on predicted or reference fields.
"""
import numpy as np,torch,math,itertools,sys
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import acjet as base
pi=math.pi
def value(X,eps):
    c=np.cos(pi*X)
    y=np.sqrt((1+c)/2+eps**2)
    z=2*(y-eps)/(np.sqrt(1+eps**2)-eps)-1
    if X.shape[1]==2:return np.c_[np.mean(z,1),np.prod(c,1)]
    return np.stack([np.mean(z,1),np.mean(z*np.roll(z,1,axis=1),1),np.prod(c,1)],1)
def forward(X,eps):
    c=torch.cos(pi*X)
    z=2*(torch.sqrt((1+c)/2+eps**2)-eps)/(math.sqrt(1+eps**2)-eps)-1
    return torch.stack([z.mean(1)]+([(z*z.roll(1,1)).mean(1)]if X.shape[1]==3 else [])+[c.prod(1)],1)
def expansion(X,eps,n=8):
    d=X.shape[1]
    c,s=torch.cos(pi*X),torch.sin(pi*X)
    series=[(c if j%2==0 else -s)*((-1)**(j//2)*pi**j/math.factorial(j))for j in range(n+1)]
    y=[torch.sqrt((1+c)/2+eps**2)]
    for j in range(1,n+1):
        y.append((series[j]/2-sum(y[i]*y[j-i]for i in range(1,j)))/(2*y[0]))
    scale=2/(math.sqrt(1+eps**2)-eps)
    z=[scale*(y[0]-eps)-1]+[a*scale for a in y[1:]]
    out={}
    for k in base.keys(d,n):
        active={i for i,v in enumerate(k) if v}
        f=sum((z[k[i]][:,i]for i in range(d) if active.issubset({i})),torch.zeros_like(X[:,0]))/d
        terms=[f]
        if d==3:
            terms+=[sum((z[k[i]][:,i]*z[k[j]][:,j]for i,j in itertools.combinations(range(3),2)
                        if active.issubset({i,j})),torch.zeros_like(f))/3]
        terms+=[math.prod(series[j][:,i]for i,j in enumerate(k))]
        out[k]=torch.stack(terms,1)
    return out
def alt_check(d,eps,device='cpu'):
    import ac_audit as au
    g=np.random.default_rng(2911)
    X=g.uniform(-.89,.89,(12,d))
    X[-3:,0]=[.998,1.,-.997]
    P=g.uniform(-2,2,(16,d+1));c=g.normal(size=17)
    p=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    x=p(X).requires_grad_()
    y=torch.tanh(forward(x,eps)@p(P[:,:-1].T)+p(P[:,-1]))@p(c[:-1])+p(c[-1])
    dy=torch.autograd.grad(y.sum(),x,create_graph=True)[0]
    lap=sum(torch.autograd.grad(dy[:,i].sum(),x,retain_graph=True)[0][:,i]for i in range(d))
    T=base.cols(p(X),p(P),eps)@p(c)
    assert float((T[0]-y.detach()).abs().max())<5e-12
    gap=float((T[1]-lap.detach()).abs().max())
    assert gap<1.e-8
    u=base.jet(p(X),p(P),p(c),eps)
    v=lambda q:au.evalnet(q,P,c,eps)
    assert max(abs(v(X)-v(-X[:,::-1])))<5e-11 and max(abs(v(X)-v(X+2)))<5e-11
    # Univariate Taylor expansion in each coordinate at randomly selected points and at the seam.
    err=0.
    r=min(.004,.20*eps)
    circle=r*np.exp(2j*pi*np.arange(48)/48)
    for j in range(d):
        a=np.fft.fft(np.stack([v(X+t*np.eye(d)[j])for t in circle]),axis=0)/len(circle)
        for l in range(9):
            val=u[base.add((0,)*d,j,l)].cpu().numpy()*r**l
            err=max(err,max(abs(val-a[l])))
    assert err<1e-11
    return dict(series=err,lap=gap)
def launch(key):
    import allen as a,ac_audit as audit,ac_verify as audit2
    from threadpoolctl import threadpool_limits
    cfg=a.st.read(H/(key+'.json'))
    eps=cfg['epsilon'];d=cfg['tasks'][0]['dim']
    assert 0<eps<=.1 and all(t['eps']==eps and t['mode']=='sym'for t in cfg['tasks'])
    # Establish the unmodified solver preconditions before changing the fixed input map.
    tests={'cpu':audit.preflight(d,'sym'),'gpu':audit.preflight(d,'sym','cuda')}
    base.argument=lambda X,mode,n=8:expansion(X,eps,n)
    audit.sym=lambda X,mode:value(X,eps)
    def additional(d,mode,device='cpu'):
        return dict(base=tests['gpu' if device=='cuda'else 'cpu'],map=alt_check(d,eps,device))
    audit.preflight=additional
    normal=a.code
    a.code=lambda :dict(**normal(),acbend=a.sha(Path(__file__)))
    assert a.jet is base
    with threadpool_limits(limits=1):
        a.begin(key)
        audit2.check(key)
if __name__=='__main__':launch(sys.argv[1])
