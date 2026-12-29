"""Recompute archived statistics for Section 5 and the corresponding appendix tables."""
from pathlib import Path
import csv, hashlib, json, math, re, statistics as st, zlib
from collections import defaultdict
import numpy as np
module=Path(__file__).resolve().parent
root=module.parent
out=root/'generated/sec5'
out.mkdir(exist_ok=True,parents=True)
exp=root/'experiments'; sdtm=exp/'results/sdtm'; rev=exp/'results/rev20'
summary=module
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def csvread(path):
    with open(path,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,data):
    with (out/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,list(data[0])); wr.writeheader(); wr.writerows(data)
checks=[]; runs=[]
reference_matrix=json.loads((module/'section5_reference.json').read_bytes())
def rows(name):
    return reference_matrix[name]
def testrow(tb,tag,cells,values):
    assert len(cells)==len(values),(tb,tag,cells,values)
    for j,(cell,v) in enumerate(zip(cells,values)):
        cell=cell.strip()
        if v is None: continue
        val=cell.replace('$','').replace(r'\%','').strip()
        if isinstance(v,str): ok=(v==val)
        elif r'\times' in cell:
            a,e=val.split(r'\times')
            assert e.strip().startswith('10^{')
            f=int(e.strip()[4:-1]); prec=len(a.strip().split('.')[1])
            ok=(format(v,f'.{prec}e')==a.strip()+f'e{f:+03d}')
        else:
            decimals=len(val.split('.')[1]) if '.' in val else 0
            ok=(format(v,f'.{decimals}f')==val)
        checks.append(dict(table=tb,group=tag,cell=j+1,printed=cell,recomputed=v,match=ok))
        assert ok,(tb,tag,j+1,cell,v)
def verify(est,final,err2,den2):
    e,d=map(np.asarray,(err2,den2))
    assert e.shape==d.shape==(101,) and np.all(e>=0) and np.all(d>0)
    integ=lambda a:math.fsum(a[1:-1])+0.5*(a[0]+a[-1])
    x=math.sqrt(integ(e)/integ(d)); y=math.sqrt(e[-1]/d[-1])
    assert math.isclose(est,x,rel_tol=2e-12) and math.isclose(final,y,rel_tol=2e-12),(est,x,final,y)
    return x,y
def add(batch,row,steps,est,final):
    c=row['config']; N=c['steps']
    assert row['status']=='completed' and row['step']==row['stopped_at']==N
    assert row['updates']==len(steps)
    assert row['solver']['solves']==N+1+len(steps) and row['solver']['factorizations']==len(steps)+1
    assert row['solver']['svd_fallbacks']==0
    assert all(b-a>=c['gap'] or a==b==0 for a,b in zip(steps,steps[1:]))
    assert c['arm']=='omp' and c['net']=='tanh' and c['backend']=='relative9999'
    runs.append(dict(batch=batch,id=row['id'],seed=c['seed'],steps=N,est=est,final=final,updates=len(steps),n0=steps.count(0),gap=c['gap'],tau=c['tau'],width=c['width'],r=c['r'],n=c['n'],eval_n=c['eval_n'],raw_sha=row['raw_sha'],dx=None,new=None,blocked=None,timestep=None,fit=None))
    return runs[-1]
a=defaultdict(list); used=set(); seedsets={}
for b,count in [('time_step',20),('adv_order',16),('scaled_step',8),('fine_confirm',36)]:
    js=exp/'cross'/(b+'.json'); plan=read(js)
    d=json.loads(zlib.decompress((sdtm/(b+'.z')).read_bytes()))
    assert sha(js)==d['plan']==d['job']['plan']
    assert d['job']['status']=='finished'
    assert d['job']['completed']==len(plan['cases'])==count==len(d['rows'])
    seedsets[b]=set()
    for q,r in zip(plan['cases'],d['rows']):
        c=r['config']; name=c['problem']; N=c['steps']; seedsets[b].add(c['seed'])
        assert q['id']==r['id'] and all(c[k]==v for k,v in q['config'].items())
        assert c['eval_n']==4096 and c['width']==500 and c['n']==4097
        N0,gap,sigma,tau={'burgers':(10000,20,.06,1e-21),'transport':(8000,40,.08,1e-20),'ac':(1000,10,.12,1e-20),'advection':(1000,5,.08,1e-20)}[name]
        assert c['sigma']==sigma and c['gap']*N0==gap*N
        scaled=b=='scaled_step' or b=='fine_confirm' and r['id'].endswith('_scaled')
        assert c['tau']==tau*((N0/N)**2 if scaled else 1)
        est,final=verify(r['est'],r['final'],np.square(r['err']),np.square(d['norm'][name]))
        run=add(b,r,r['steps_updated'],est,final)
        tag=(b,name,N,c['r'],scaled)
        a[tag].append(dict(run,wall=r['wall'],initial=r['initial_u']))
assert seedsets['time_step']==seedsets['adv_order']==seedsets['scaled_step']
assert not seedsets['time_step']&seedsets['fine_confirm']
gm=lambda group,key='est':st.geometric_mean(x[key] for x in group)
am=lambda group,key:st.mean(x[key] for x in group)
def batch(b,name,N,r=1,scaled=False):
    q=a[b,name,N,r,scaled]
    assert len(q)==len(seedsets[b]) and set(i['seed'] for i in q)==seedsets[b]
    used.update(i['id'] for i in q)
    return sorted(q,key=lambda t:t['seed'])
def wins(l,r):
    assert len(l)==len(r)
    assert all(x['seed']==y['seed'] and x['initial']==y['initial'] for x,y in zip(l,r))
    return sum(x['est']<y['est'] for x,y in zip(l,r))
pde={'burgers':[5000,10000,20000],'ac':[500,1000,2000,4000],'transport':[4000,8000,16000]}
t8=rows('step'); t10=rows('fine')
for name,nn in pde.items():
    for n in nn:
        g=batch('time_step',name,n)
        testrow('8',name+' '+str(n),t8.pop(0),[None,n,g[0]['gap'],am(g,'updates'),gm(g),gm(g,'final'),max(z['est']for z in g)])
        if n>nn[1]:assert wins(batch('scaled_step',name,n,scaled=True),g)==2
    hi=batch('fine_confirm',name,n,scaled=True)
    lo=batch('fine_confirm',name,n)
    testrow('10',name,t10.pop(0),[None,n,gm(lo),gm(hi),100*(1-gm(hi)/gm(lo)),f'{wins(hi,lo)}/6',am(lo,'updates'),am(hi,'updates'),am(lo,'wall'),am(hi,'wall')])
    assert am(hi,'wall')/am(lo,'wall')<1.03
assert not t8 and not t10
print('T8, T10 and scaled step checks passed.')
# All sampled modal vectors correspond to the published independent grid runs.
w=np.ones(101);w[[0,-1]]=0.5
u=np.full(122,2.);u[0]=1
baseline=defaultdict(list);shares=[]; vecdiff=0.
for b,count in [('independent',65),('initial',5),('confirmation',35),('ready',20)]:
    directory=rev/b; m=read(directory/'manifest.json')
    for src,sig in m['source'].items(): assert sha(exp/src)==sig
    assert m['status']=='complete' and len(m['plan'])==len(m['runs'])==count
    assert m['tests']['rcond']==0.
    for entry,plan in zip(m['runs'],m['plan']):
        rid=plan['id']; j=directory/(rid+'.json')
        assert sha(j)==entry['sha'] and entry['id']==rid
        r=read(j); c=r['config']; t=r['task']; p=r['propagation']; N=c['steps']
        assert t==plan and t['seed']==c['seed'] and c['eval_n']==8192
        assert c['n']==(8193 if t['arm']=='fine' else 4097)
        assert c['width']==(750 if t['arm']=='wide' else 500)
        assert c['tau']==1e-20*((1000/N)**2 if t['arm']=='scaled' else 1)
        assert c['gap']==t.get('gap',N//200) and c['r']==1 and c['sigma']==.08
        assert p['schedule']==list(range(0,N+1,N//100))
        assert sum(p['counts'])==N+1 and p['counts'][0]==1
        est,final=verify(r['est'],r['final'],r['error2'],r['den2'])
        dx=r['dx']; dxst,dxfinal=verify(dx['est'],dx['final'],dx['error2'],dx['den2'])
        events=r['events'];run=add(b,r,[v[0] for v in events],est,final)
        assert all(e[1]>c['tau'] for e in events)
        assert run['n0']+p['counts'][3]==len(events)
        assert p['group_names']==['initial','below','blocked','renewal','grid','time']
        new=sum(c['width']-e[3] for e in events)
        assert new==r['replacement']
        assert p['max_abs_closure']<3.3e-13 and r['grid_max']<4.1e-11 if b=='independent' else True
        ts=math.sqrt(w@np.square(np.asarray(p['group_curves'])[:,-1])/100)
        fit=math.sqrt(w@np.square(p['combined_fit'])/100)
        assert math.isclose(ts,p['group_st'][-1],rel_tol=1e-12)
        assert math.isclose(fit,p['fit_st'],rel_tol=1e-12)
        run.update(dx=dxst,new=new,blocked=p['counts'][2],timestep=ts,fit=fit)
        file=directory/(rid+'_end.npz')
        assert sha(file)==r['end_sha']
        with np.load(file,allow_pickle=False) as npz:
            v=npz['signed']; other=npz['other']
        assert v.shape==(6,122)
        e=v.sum(axis=0); frac=((e.conj()*v).real@u)/(np.abs(e)**2@u)
        assert abs(sum(frac)-1)<1e-11
        rawfrac=np.array(p['dot'])/p['low'][-1]**2
        vecdiff=max(vecdiff,np.max(np.abs(rawfrac-frac)))
        if b=='independent':
            assert p['high_st']<1.4e-11
            a0=rev/t['source']/(t['previous']+'.json')
            assert sha(a0)==r['control']['sha'] and r['control']['trajectory_match']
            assert read(a0)['events']==r['events'] and read(a0)['initial']==r['initial']
            arm=t['arm'] if 'gap' not in t else 'm'+str(t['gap'])
        elif b=='initial': arm='start'
        elif b=='confirmation': arm=t['setting']
        else:
            arm='repeat'
            one=read(rev/'confirmation'/(t['paired']+'.json'))
            assert r['init_compare']['first_u']==one['initial_u'] and events[0]==one['events'][0]
            assert run['n0']==r['init_compare']['rounds'] and r['init_compare']['achieved']
            assert events[run['n0']-1][2]<=c['tau']
        init=(r['init_compare']['initial_u'] if run['n0'] else r['initial_u'])
        S='A' if b in ('independent','initial') else 'B'
        baseline[S,arm,N].append(dict(run,init=init,init_error=math.sqrt(r['error2'][0]/r['den2'][0]),initial_share=frac[0]))
        if S=='A' and arm=='base' and N==8000: shares.append((c['seed'],frac,rawfrac))
print('125 advection records checked. Max discrepancy between shares and archived values',vecdiff)
sets={}
for (S,arm,N),group in baseline.items():
    seeds={i['seed']for i in group}
    if S not in sets:sets[S]=seeds
    assert len(seeds)==len(group)==5 and seeds==sets[S]
    group.sort(key=lambda i:i['seed'])
assert not sets['A']&sets['B']
def get(s,arm,n=8000):
    g=baseline[s,arm,n]; assert len(g)==5
    used.update(i['id'] for i in g)
    return g
t9=rows('advtime'); t11=rows('band_resolution'); tb=rows('confirmation')
fig13=[]
primary=csvread(summary/'advection_runs.csv')
fourier=csvread(sdtm/'analyses'/'advection_fourier.csv')
for n in (1000,2000,4000,8000):
    g1=batch('adv_order','advection',n,1); g2=batch('adv_order','advection',n,2)
    assert all(v['updates']==0 for v in g2) and all(v['updates']>0 for v in g1)
    base=get('A','base',n)
    q=[v for v in primary if v['arm']=='base' and int(v['N'])==n]
    assert len(q)==5
    for i in base:
        ref=next(v for v in q if v['id']==i['id'])
        for k,l in [('est','est'),('fit','fit'),('timestep','time')]:
            assert math.isclose(i[k],float(ref[l]),rel_tol=2e-12)
    temporal=gm(base,'timestep')
    fv=float(next(v['est'] for v in fourier if int(v['N'])==n))
    assert abs(fv-temporal)<2e-14
    rate=None if n==1000 else math.log2(prev/temporal)
    testrow('9',n,t9.pop(0),[n,temporal,rate,gm(g1),am(g1,'updates'),gm(g2),am(g2,'updates')])
    for f in ['est','fit','timestep']:fig13.append(dict(panel='a',quantity=f,N=n,value=gm(base,f),minimum=None,maximum=None))
    prev=temporal
for ij,name in enumerate(['initial','below','blocked','renewal','grid','time']):
    vals=[]
    for seed,f,rf in shares:
        ref=next(v for v in primary if v['arm']=='base' and int(v['seed'])==seed and int(v['N'])==8000)
        assert abs(float(ref[name+'_dot'])-rf[ij])<1e-12
        assert abs(f[ij]-rf[ij])<1e-6
        vals.append(f[ij]*100)
    fig13.append(dict(panel='b',quantity=name,N=8000,value=st.mean(vals),minimum=min(vals),maximum=max(vals)))
    print('13b',name,st.mean(vals),'range',min(vals),max(vals))
assert not t9
for S,arms in [('A',['base','scaled','m10','m1','start']),('B',['default','open','start'])]:
    ref=get(S,arms[0])
    for arm in arms:
        g=get(S,arm)
        for j,k in zip(g,ref):assert j['seed']==k['seed'] and j['init']==k['init']
        testrow('11',S+' '+arm,t11.pop(0),['\\tau_N' if arm=='scaled' else '\\tau_0',g[0]['gap'],'Yes' if arm=='start' else 'No',am(g,'blocked'),am(g,'updates'),am(g,'new'),gm(g),gm(g,'dx')])
    print('T11 E_st baseline/start',S,gm(ref)/gm(g))
assert not t11
assert all(a[v]>b[v]>c[v] for a,b,c in zip(get('A','base'),get('A','m10'),get('A','m1')) for v in ('est','dx'))
assert 0<1-gm(get('A','scaled'))/gm(get('A','base'))<.005
for arm,nn in [('base',[1000,2000,4000]),('scaled',[2000,4000]),('wide',[4000,8000]),('fine',[4000,8000])]:
    for n in nn:
        g=get('A',arm,n)
        testrow('B.1a',arm+' '+str(n),tb.pop(0),[None,n,am(g,'updates'),am(g,'new'),gm(g),gm(g,'dx')])
for arm in ['scaled','repeat']:
    for n in [1000,2000,4000,8000]:
        g=get('B',arm,n)
        rate=None if n==1000 else math.log2(prev/gm(g))
        testrow('B.1b',arm+' '+str(n),tb.pop(0),[None,n,am(g,'n0'),am(g,'updates')-am(g,'n0'),gm(g),gm(g,'dx'),rate])
        prev=gm(g)
    print(arm,'N=8000 initial error',gm(g,'init_error'),'initial share',am(g,'initial_share'),'initial updates range',min(i['n0']for i in g), max(i['n0']for i in g))
assert not tb
assert len(runs)==len(used)==205
assert all(i['id'] in used for i in runs)
assert len(set(i['id'] for i in runs))==len(runs)
print('total',len(runs),'records,',len(checks),'table values,',len(fig13),'quantities from Fig. 13')
write('table_checks.csv',checks); write('runs.csv',runs); write('fig13.csv',fig13)
pre=read(exp/'cross/validation_seeds.json')
later=read(exp/'cross/followup_seeds.json')
assert seedsets['time_step']==set(pre['refinement'])
assert seedsets['fine_confirm']==set(later['fine_confirm'])
groups=[set(pre['development']),set(pre['primary']),seedsets['time_step'],seedsets['fine_confirm'],sets['A'],sets['B']]
assert len(set.union(*groups))==sum(map(len,groups))
old={}
for b,k in [('advection',6),('advection_qr',55),('gap',10)]:
    dr=rev/b; mm=read(dr/'manifest.json')
    assert len(mm['runs'])==k
    for i in mm['runs']:
        path=dr/(i['id']+'.json')
        assert sha(path)==i['sha']
        r=read(path)
        if b=='advection':old[r['id']]=r
        if b=='advection_qr' and r['id'] in old:
            q=old[r['id']]
            assert q['raw_sha']==r['raw_sha'] and q['events']==r['events']
        if b!='advection':
            chosen=read(rev/'independent'/('test_'+r['id']+'.json'))
            assert chosen['control']['sha']==i['sha'] and chosen['solver']==r['solver']
            assert {key for key,v in r['config'].items() if chosen['config'][key]!=v}=={'id','eval_n'}
            assert chosen['config']['eval_n']==8192 and r['config']['eval_n']==4096
assert read(rev/'advection/manifest.json')['plan']==read(rev/'advection_qr/manifest.json')['plan']
for name in ('advection_qr','gap'):
    assert sha(rev/name/'manifest.json')==read(rev/'independent/manifest.json')['tests']['parents'][name]
for name in ('initial','confirmation','ready'):
    assert read(rev/name/'manifest.json')['tests']['control']==sha(rev/('confirmation' if name=='ready' else 'independent')/'manifest.json')
print('6 + 65 historical records verified. No overlapping seed groups.')
