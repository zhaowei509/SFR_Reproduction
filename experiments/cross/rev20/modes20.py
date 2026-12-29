"""Propagation diagnostics for the actual sampled solution. All FFTs use the
coordinates x+1 and the grid excludes the repeated right endpoint. No quadrature
assumption on network derivatives is used in the sampled identity."""
from study import *
K=121
NAMES=['initial','below','blocked','renewal','grid','time']
def exact(x,t=0):
    h=np.pi*(x-t)
    return -np.sin(h-np.sin(8*h))
def derivative(x,t=0):
    h=np.pi*(x-t)
    return -np.pi*(1-8*np.cos(8*h))*np.cos(h-np.sin(8*h))
def energy(v):
    z=np.abs(v)**2
    return z[...,0]+2*z[...,1:].sum(-1)
def modes(v):return np.fft.rfft(v,axis=-1)[...,:K+1]/v.shape[-1]
def propagator(N):
    z=-1j*np.pi*np.arange(K+1)/N
    assert abs(z).max()<np.sqrt(725/3072)
    r=1+z+z**2/2+z**3/6+z**4/24
    coeff=(np.array([214,-234,122,-25])[:,None]+12*z*np.array([10,-20,15,-4])[:,None])/77
    def T(u,n):
        if n<=3:return r*u[n-1]
        return np.einsum('ik,i...k->...k',coeff,u[n-4:n][::-1])
    return z,T
def pulses(N):
    z,T=propagator(N)
    h=np.zeros((N+1,4,K+1),complex)
    h[0,0]=1
    for n in range(1,N+1):
        h[n]=T(h,n)
        if n<=3:h[n,n]+=1
    return h
def test():
    x=-1+(np.arange(4096)+.5)/2048
    t=np.arange(101)[:,None]/100
    np.testing.assert_allclose(exact(x+1.e-22j,t).imag/1.e-22,derivative(x,t),atol=2.e-13,rtol=0)
    np.testing.assert_allclose(exact(x,t+1.e-22j).imag/1.e-22,-derivative(x,t),atol=2.e-13,rtol=0)
    report={}
    for N in [1000,2000,4000,8000]:
        h=pulses(N)
        n0,j0,k0=np.unravel_index(abs(h).argmax(),h.shape)
        high=abs(h[n0,j0,k0])
        assert k0==0 and (n0,j0)==(8,3) and abs(high-7.143988518623506)<1.e-9
        # Independent implementation in chronological order. Include an impulse far from startup.
        z=-1j*np.arange(K+1)*np.pi/N
        for j in (0,1,2,3,4,N//2):
            y=np.zeros((N+1,K+1),complex)
            y[j]=1
            for i in range(j+1,4):
                y[i]=y[i-1]*(1+z*(1+z*(.5+z*(1/6+z/24))))
            for i in range(max(4,j+1),N+1):
                a,b,c,d=y[i-1],y[i-2],y[i-3],y[i-4]
                y[i]=(214*a-234*b+122*c-25*d+12*z*(10*a-20*b+15*c-4*d))/77
            v=min(j,3)
            np.testing.assert_allclose(y[j:],h[v:v+N+1-j,v],atol=2.e-9,rtol=1.e-9)
        report[str(N)]=dict(maximum=high,n=n0,j=j0,k=k0)
    return report
def explain(p,events,d,obs):
    N=p['steps'];L=p['n']-1
    assert d['u'].shape==d['g'].shape==d['d'].shape==(N+1,K+1)
    assert len(obs)==101 and d['mse'].shape==(N+1,)
    # 0 initial, 1 accepted and below threshold, 2 above threshold but blocked, 3 renewed
    group=np.where(d['mse']<=p['tau'],1,2)
    group[0]=0
    last=-p['gap']
    ev={x[0]:x for x in events}
    for j in range(1,N+1):
        if j in ev:
            assert j-last>=p['gap'] and ev[j][1]>p['tau']
            np.testing.assert_allclose(d['mse'][j],ev[j][2],atol=1.e-32,rtol=2.e-9)
            last=j
            group[j]=3
        elif group[j]==2:assert j-last<p['gap'],(j,last,p,ev,d['mse'][j])
    assert np.all(energy(d['d'])<=d['mse']*(L+1)/L*(1+1e-12)+1e-38)
    z,T=propagator(N)
    # Reference modes are exact translates of the sampled initial modes.
    x=-1+np.arange(L)*2/L
    u0=modes(exact(x))
    exactm=u0[None,:]*np.exp(np.arange(N+1)[:,None]*z)
    inputs=np.zeros((N+1,6,K+1),complex)
    inputs[np.arange(N+1),group]=d['d']
    inputs[0,4]=d['g'][0]-u0
    signed=inputs.copy()
    for j in range(1,N+1):
        signed[j,4]=inputs[j,4]=d['g'][j]-T(d['u'],j)
        signed[j,5]=inputs[j,5]=T(exactm,j)-exactm[j]
        signed[j]+=T(signed,j)
    real=d['u']-exactm
    close=np.sqrt(energy(signed.sum(1)-real))
    assert close.max()<2e-10,close.max()
    h=pulses(N)
    # Recompute every terminal signed vector via impulse convolution.
    weights=np.concatenate((h[N,:3],h[N:2:-1,3]))
    end=np.einsum('nk,njk->jk',weights,inputs)
    discrepancy=abs(signed[-1]-end).max()
    assert discrepancy<2e-11,discrepancy
    idx=np.arange(101)*(N//100)
    ex=exact(x,np.arange(101)[:,None]/100)
    assert abs(modes(ex)-exactm[idx]).max()<2.e-14
    error=obs-ex
    hi=np.fft.rfft(error,axis=1)[:,K+1:]/L
    tail=2*np.sum(abs(hi)**2,axis=1)-abs(hi[:,-1])**2
    mag=np.mean(error**2,axis=1)
    np.testing.assert_allclose(np.sqrt(mag),np.sqrt(energy(real[idx])+tail),rtol=0,atol=2e-14)
    rel=np.sqrt(energy(u0))
    vs=signed[idx]
    denom=np.sqrt(mag[-1])*rel
    weights_t=np.ones(101);weights_t[[0,-1]]=.5
    weight_energy=lambda e:np.sqrt(np.einsum('i,i...->...',weights_t,e)/100)/rel
    groupnorm=np.sqrt(energy(vs))/rel
    # Dot products with actual terminal error, using the real Parseval inner product.
    norm=real[-1]
    dot=(signed[-1]*norm.conj()).real
    dot=(2*dot.sum(-1)-dot[:,0])/rel**2
    assert abs(dot.sum()-energy(norm)/rel**2)<2e-10*np.linalg.norm(norm)/rel
    stats=dict(group_names=NAMES,counts=np.bincount(group,minlength=4),max_abs_closure=close.max(),
               end_convolution_error=discrepancy,input_sum=np.sqrt(energy(inputs)).sum(0)/rel,
               group_terminal=groupnorm[-1],group_st=weight_energy(energy(vs)),dot=dot,
               schedule=idx,group_curves=groupnorm,
               combined_fit=np.sqrt(energy(vs[:,:4].sum(1)))/rel,
               fit_st=weight_energy(energy(vs[:,:4].sum(1))),low=np.sqrt(energy(real[idx]))/rel,
               low_st=weight_energy(energy(real[idx])),high=np.sqrt(tail)/rel,high_st=weight_energy(tail),
               sampled_est=weight_energy(mag),sampled_final=np.sqrt(mag[-1])/rel,
               threshold_bound=(group==1).sum()*np.sqrt((L+1)*p['tau']/L)/rel)
    assert stats['input_sum'][1]<=stats['threshold_bound']*(1+2e-12)
    return stats,dict(**d,group=group,signed=vs)
if __name__=='__main__':print(test())
