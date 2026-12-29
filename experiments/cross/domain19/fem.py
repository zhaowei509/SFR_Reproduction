"""Independent Dirichlet Allen-Cahn reference on genuinely curved physical domains.
Quadratic isoparametric triangles, consistent FE mass, nodal P2 interpolation of
the reaction, implicit BDF2 (trapezoidal start), Picard residual control.
No RF model or neural trajectory is imported here.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np,math,hashlib,json,argparse,time,sys
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay
from scipy.stats.qmc import Sobol
from threadpoolctl import threadpool_limits
from numpy.polynomial.legendre import leggauss
EPS=.08; T=8.
# A compact bump and a signed low-order modulation. Same function on both domains.
def initial(z):
    q=(np.abs(z)/.88)**2
    w=np.zeros_like(q)
    m=q<1
    w[m]=np.exp(-2.1*q[m]/(1-q[m]))
    x,y=z.real,z.imag
    return .09*w*(10*(x+.06)*(y-.04)+.12*np.sin(5*x+2*y)-.04)
def radius(a,alpha):return (1-alpha*np.cos(5*a))**(-.2)
def testpoints(n,alpha,seed=4514):
    p=Sobol(2,seed=seed,scramble=True).random_base2(int(np.ceil(np.log2(n*6))))
    z=radius(0,alpha)*((2*p[:,0]-1)+1j*(2*p[:,1]-1))
    return z[abs(z)<radius(np.angle(z),alpha)][:n]
def boundary(alpha,n=721):
    a=np.linspace(0.,2*np.pi,n)
    return radius(a,alpha)*np.exp(1j*a)
def grid(alpha,n=241):
    r=radius(0,alpha)
    ax=np.linspace(-1.02*r,1.02*r,n)
    z=ax[None,:]+1j*ax[:,None]
    return ax,z,abs(z)<radius(np.angle(z),alpha)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def shape(u,v):
    w=1-u-v
    N=np.stack((w*(2*w-1),u*(2*u-1),v*(2*v-1),4*u*w,4*u*v,4*v*w),axis=-1)
    du=np.stack((1-4*w,4*u-1,0*v,4*(w-u),4*v,-4*v),axis=-1)
    dv=np.stack((1-4*w,0*u,4*v-1,-4*u,4*u,4*(w-v)),axis=-1)
    return N,du,dv
def mesh(k,alpha):
    z=np.hstack([[0j]]+[i/k*np.exp(2j*np.pi*np.arange(6*i)/(6*i)) for i in range(1,k+1)])
    tri=Delaunay(np.column_stack([z.real,z.imag]))
    P=tri.simplices.copy()
    edge=np.sort(P[:,[[0,1],[1,2],[2,0]]],axis=2)
    e,inv,count=np.unique(edge.reshape(-1,2),axis=0,return_inverse=True,return_counts=True)
    edgemid=(z[e[:,0]]+z[e[:,1]])/2
    bd=count==1
    assert bd.sum()==6*k
    edgemid[bd]/=abs(edgemid[bd])
    conn=np.column_stack([P,len(z)+inv.reshape(-1,3)])
    nodes=np.r_[z,edgemid]
    th=np.angle(nodes);r=abs(nodes)
    mapped=nodes*(1-alpha*r**5*np.cos(5*th))**(-.2)
    free=abs(nodes)<1-1e-10
    assert np.max(abs(abs(mapped[~free])-radius(th[~free],alpha)))<2e-14
    return tri,conn,mapped,free
def assembly(conn,x,free):
    # Gaussian product rule on triangles, Duffy transform.
    z=x[conn]
    mass=np.zeros((len(z),6,6))
    stiff=mass.copy()
    low=np.inf
    pts,w=leggauss(4);pts=(pts+1)*.5;w=w*.5
    for u,wu in zip(pts,w):
        for eta,wv in zip(pts,w):
            N,A,B=shape(u,eta*(1-u))
            sx=z@A;sy=z@B
            det=sx.real*sy.imag-sx.imag*sy.real
            low=min(low,det.min())
            if low<=0:raise ValueError('inverted element')
            G=(np.outer(sy.imag,A)-np.outer(sx.imag,B))/det[:,None]
            H=(np.outer(sx.real,B)-np.outer(sy.real,A))/det[:,None]
            J=(wu*wv*(1-u)*det)[:,None,None]
            mass+=J*np.outer(N,N)
            stiff+=J*(G[:,:,None]*G[:,None,:]+H[:,:,None]*H[:,None,:])
    assert abs(stiff.sum(2)).max()<3e-13
    assert abs(mass.sum()-np.sum(stiff*(z.real[:,None,:]*z.real[:,:,None])))<5e-10
    I=np.repeat(conn,6,axis=1).ravel();J=np.tile(conn,(1,6)).ravel()
    def coo(v):
        mat=coo_matrix((v.ravel(),(I,J)),shape=(len(x),len(x))).tocsr()
        return mat[free,:][:,free]
    return coo(mass),coo(stiff),float(mass.sum()),float(low)
def interp(z,tri,conn,x,free,alpha):
    # Locate first on the unit disk, then invert the physical P2 map.
    orig=z/(1+alpha*(z**5).real)**.2
    pos=np.column_stack([orig.real,orig.imag])
    ids=tri.find_simplex(pos)
    outside=ids<0
    if outside.any():
        ids[outside]=tri.find_simplex(pos[outside]*.97)
        assert ids.min()>=0
    worst=0.
    loops=0
    for loops in range(8):
        p=x[conn[ids]]
        ai=tri.transform[ids]
        uv0=np.einsum('ijk,ik->ij',ai[:,:2],pos-ai[:,2])
        u=uv0[:,1]
        v=1-uv0.sum(1)
        for _ in range(7):
            N,A,B=shape(u,v)
            residual=z-(p*N).sum(1)
            if np.max(abs(residual))<3e-14:break
            dx=(p*A).sum(1);dy=(p*B).sum(1)
            det=dx.real*dy.imag-dx.imag*dy.real
            u=u+(residual.real*dy.imag-residual.imag*dy.real)/det
            v=v+(residual.imag*dx.real-residual.real*dx.imag)/det
        assert np.max(abs(z-(p*shape(u,v)[0]).sum(1)))<1e-10
        coords=np.column_stack((1-u-v,u,v))
        nextcell=tri.neighbors[ids,coords.argmin(1)]
        upd=(coords.min(1)<-1e-10)&(nextcell>=0)
        if not np.any(upd):break
        ids[upd]=nextcell[upd]
    else:raise ValueError('point location')
    worst=float(-min(0,coords.min()))
    if worst>0.003:raise ValueError(('outside curved mesh',worst))
    mat=csr_matrix((shape(u,v)[0].ravel(),conn[ids].ravel(),np.arange(0,6*len(z)+1,6)),shape=(len(z),len(x)))
    assert np.max(abs(mat@x-z))<1e-10
    return mat[:,free],worst
def compute(dest,alpha,k,N,ng):
    assert N%300==0
    t0=time.perf_counter()
    tri,conn,x,free=mesh(k,alpha)
    M,K,area,low=assembly(conn,x,free)
    domain_area=math.pi*np.mean(radius(np.arange(16384)*2*np.pi/16384,alpha)**2)
    test=testpoints(4096,alpha)
    ax,z,mask=grid(alpha,ng)
    B,w1=interp(test,tri,conn,x,free,alpha)
    G,w2=interp(z[mask],tri,conn,x,free,alpha)
    h=T/N
    v=initial(x[free])
    # Implicit trapezoidal start, then BDF2. Nonlinearity treated at the new time.
    def factor(b):
        return splu(((1-b*h)*M+b*h*EPS**2*K).tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0).solve
    start=factor(.5)
    solve=factor(2/3)
    snaps=[initial(z[mask])];pred=[initial(test)]
    energy=[];itr=0;peak=0.;stepdiff=0.
    for i in range(N+1):
        if i%(N//100)==0:
            # Quartic energy uses nodal interpolation for this convergence diagnostic.
            energy.append((.5*EPS**2*v@(K@v)+.25*(area-2*(M@(v*v)).sum()+(v*v)@(M@(v*v))))/area)
        if i==N:break
        if i==0:
            rhs=M@(v+.5*h*(v-v**3))-.5*h*EPS**2*(K@v)
            scale=.5*h;op=start;u=v
        else:
            rhs=M@((4*v-old)/3);scale=2*h/3;op=solve;u=2*v-old
        for j in range(14):
            q=op(rhs-scale*(M@(u*u*u)))
            defect=float(np.max(abs(q-u)))
            u=q
            if defect<2e-11:break
        else:raise ArithmeticError('Picard residual')
        itr=max(itr,j+1);stepdiff=max(stepdiff,defect)
        old,v=v,q
        peak=max(peak,float(np.max(abs(v))))
        if not np.isfinite(v).all() or peak>1.1:raise ValueError('range')
        if (i+1)%(N//100)==0:pred.append(B@v)
        if (i+1)%(N//3)==0:snaps.append(G@v)
        if (i+1)%100==0 and ((dest/'STOP').exists() or Path('STOP').exists()):raise InterruptedError()
    assert len(pred)==101 and len(snaps)==4
    info=dict(alpha=alpha,k=k,N=N,T=T,eps=EPS,dt=h,dof=int(free.sum()),area=area,analytic_area=domain_area,
              min_det=low,loc_worst=max(w1,w2),niter=itr,fixed_point_difference=stepdiff,peak=peak,
              energy_rise=max(0.,float(np.max(np.diff(energy)))),seconds=time.perf_counter()-t0,sha=sha(__file__))
    fn=dest/f"a{int(100*alpha)}_k{k}_n{N}.npz"
    np.savez_compressed(fn,reference=np.stack(pred),test=test,t=np.linspace(0,T,101),snaps=np.stack(snaps),axis=ax,mask=mask,energy=energy,info=json.dumps(info))
    info['file']=fn.name;info['file_sha']=sha(fn)
    print(json.dumps(info),flush=True)
    return info
def err(a,b):
    e=np.linalg.norm(a-b,axis=1)
    q=np.linalg.norm(b,axis=1)
    return dict(est=float(np.sqrt((2*e@e-e[0]**2-e[-1]**2)/(2*q@q-q[0]**2-q[-1]**2))),final=float(e[-1]/q[-1]),maxabs=float(np.max(abs(a-b))))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--grid',type=int,default=241)
    parser.add_argument('--levels',nargs='+',default=['24x600','40x600','40x1200','64x1200'])
    parser.add_argument('--alpha',nargs='+',type=float,default=[0.,.55])
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True)
    for alpha in args.alpha:
        allinfo=[]
        for lev in args.levels:
            k,N=map(int,lev.split('x'))
            f=args.out/f"a{int(100*alpha)}_k{k}_n{N}.npz"
            if f.exists():
                info=json.loads(str(np.load(f)['info']))
                assert info['sha']==sha(__file__)
                info.update(file=f.name,file_sha=sha(f))
            else:info=compute(args.out,alpha,k,N,args.grid)
            allinfo.append(info)
        ref=np.load(args.out/allinfo[-1]['file'])['reference']
        for info in allinfo:
            info['vs_last']=err(np.load(args.out/info['file'])['reference'],ref)
        out=args.out/f"ref{int(alpha*100)}.json"
        out.write_text(json.dumps(allinfo,indent=1))
        print([a['vs_last']['est'] for a in allinfo],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
