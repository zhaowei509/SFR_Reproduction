"""Check original paired trajectory arrays on the workstation.
Re-evaluate both time quadratures and three independent FEM resolutions.
"""
from pathlib import Path
import sys,math,statistics as st
sys.path.insert(0,str(Path(__file__).resolve().parent))
import shared_scale as s
from shared_scale import f,read,dump,digest,A,B,np,fem
def mean2(a):
    return (a[0]+a[-1]+2*a[1:-1].sum())/(2*(len(a)-1))
def compute(base):
    old=base/'shared19'
    man=read(old/'export/manifest.json')
    src,conf,tasks=s.design(base)
    assert man['plan']==tasks and man['sha']==src and man['status']=='complete'
    ref={};hashes={}
    for i in (0,55):
        ref[i]={}
        for label,file in [('coarse','k40_n600'),('space','k40_n1200'),('fine','k64_n1200')]:
            p=base/'fem19'/('a%d_%s.npz'%(i,file))
            hashes[p.name]=digest(p)
            with np.load(p) as data:
                assert np.array_equal(data['test'],fem.testpoints(4096,i/100.))
                ref[i][label]=data['reference']
    rows=[]
    for t in tasks:
        key=t['id'];raw=old/(key+'.npz');info=read(old/'export'/(key+'.json'))
        assert digest(raw)==info['raw_sha'] and all(info[m]['status']=='ok' for m in ('fixed','sfr'))
        o=s.options(t,conf)
        with np.load(raw) as data:
            z=data['z'];w=data['w']
            assert not np.intersect1d(z,w).size and np.array_equal(w,fem.testpoints(4096,o.alpha))
            assert np.array_equal(data['fixed_pred'][0],data['sfr_pred'][0])
            if t['problem']=='phase':rr=ref[int(o.alpha*100)]
            else:rr={'fine':A.verify.reference(w[None,:],np.arange(101)[:,None]/100,vars(o))}
            row=dict(id=key,net=o.net,domain='star' if o.alpha else 'disk',seed=o.seed,problem=t['problem'],r=o.r)
            for m in ('fixed','sfr'):
                u=data[m+'_pred']
                assert u.shape==(101,4096) and np.isfinite(u).all()
                for label,y in rr.items():
                    err=np.sum((u-y)**2,1);den=np.sum(y**2,1)
                    row[m+'_'+label]=math.sqrt(mean2(err)/mean2(den))
                    if label=='fine':
                        assert abs(row[m+'_fine']-info[m]['est'])<1e-12
                        row[m+'_51']=math.sqrt(mean2(err[::2])/mean2(den[::2]))
                        row[m+'_sign']=float(mean2(np.mean((u>0)!=(y>0),axis=1)))
                        row[m+'_area']=float(mean2(abs((u>0).mean(1)-(y>0).mean(1))))
                if m=='fixed':continue
                ev=info[m]['events']
                counts=[o.width-e['p'] for e in ev]
                assert all(0<=v<=o.width for v in counts)
                row.update(updates=len(ev),null=counts.count(0),children=sum(counts),first=ev[0]['step'] if ev else '')
            rows.append(row)
    out=base/'shared19check/export'
    out.mkdir(exist_ok=True,parents=True)
    dump(out/'audit.json',dict(sha=digest(Path(__file__)),ref=hashes,parent=digest(old/'export/manifest.json'),rows=rows))
    print(len(rows),'raw pairs verified')
def offline():
    import report as r
    folder=r.R/'shared19check/export';out=read(folder/'audit.json')
    assert digest(Path(__file__))==out['sha']
    assert all(digest(r.R/'fem19'/n)==h for n,h in out['ref'].items())
    old=r.R/'shared19/export'
    assert digest(old/'manifest.json')==out['parent']
    rows=out['rows'];assert len({q['id'] for q in rows})==len(rows)==60
    for v in rows:
        rec=read(old/(v['id']+'.json'))
        assert all(abs(rec[m]['est']-v[m+'_fine'])<1.e-12 for m in ('fixed','sfr'))
        assert v['children']==sum(180-h['p'] for h in rec['sfr']['events'])
        for k in ('51','space','coarse','fine'):
            if 'fixed_'+k in v:v['ratio_'+k]=v['sfr_'+k]/v['fixed_'+k]
    r.write('shared_checks',rows)
    summary=[]
    for p in s.CONFIG:
        for n in B.NETS:
            group=[h for h in rows if h['problem']==p and h['net']==n]
            assert len(group)==10
            u=sum(h['updates'] for h in group);null=sum(h['null'] for h in group)
            counts=sum(h['children'] for h in group)
            b=dict(problem=p,net=n,events=u,full_retention=null,offspring=counts,mean_new=counts/u)
            for k in ('51','space','coarse'):
                if 'ratio_'+k in group[0]:
                    b['reversals_'+k]=sum((v['ratio_fine']<1)!=(v['ratio_'+k]<1) for v in group)
                    b['max_ratio_change_'+k]=max(abs(v['ratio_fine']-v['ratio_'+k]) for v in group)
            summary.append(b)
            print(p,n,u,null,round(counts/u,2),[b.get('reversals_'+k) for k in ('51','space','coarse')])
    r.write('shared_updates',summary)
if __name__=='__main__':
    with f.threadpool_limits(limits=1):
        if '--offline' in sys.argv:offline()
        else:compute(Path('.'))
