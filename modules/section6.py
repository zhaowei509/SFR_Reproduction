"""Recompute archived statistics for Section 6 and the corresponding appendix tables."""
from pathlib import Path
from statistics import mean,geometric_mean as gm,median as med
from collections import defaultdict,Counter
import csv,math,numpy as np,zlib,json,re,hashlib
module=Path(__file__).resolve().parent
root=module.parent
here=root/'generated/sec6'
here.mkdir(exist_ok=True,parents=True)
data=root/'experiments/results'

values=[];recalc=[]; groups=defaultdict(dict)
def js(f):return json.loads(f.read_bytes())
def recs(batch,patt='*.json'):
    for f in sorted((data/batch).glob(patt)):
        if f.stem in ('manifest','finished'):continue
        yield js(f)
def norm(e,h):
    assert len(e)==len(h)==101
    def trap(v):return math.fsum(v[1:-1])+(v[0]+v[-1])/2
    return math.sqrt(trap(e)/trap(h)),math.sqrt(e[-1]/h[-1])
def add(batch,name,seed,key,r,e,h,**more):
    assert r.get('status','ok') in ('ok','completed'),(name,r.get('status'))
    y,z=norm(e,h)
    assert all(math.isclose(a,b,rel_tol=5e-12,abs_tol=1e-16)for a,b in ((r['est'],y),(r['final'],z))),(batch,name,key,r['est'],y,r['final'],z)
    recalc.append([batch,name,seed,key,y,r['est'],z,r['final'],r.get('seconds',r.get('wall')),r.get('updates')])
    assert seed not in groups[key],key
    groups[key][seed]=dict(r,est=y,final=z,**more)
def get(key,field='est',fn=gm,n=5):
    g=groups[key]
    assert len(g)==n,(key,len(g))
    return fn(d[field] for d in g.values())
def pair(a,b,n=5,field='est'):
    X,Y=groups[a],groups[b]
    assert len(X)==n and X.keys()==Y.keys(),(a,b)
    return [X[j][field]/Y[j][field]for j in X]
def wins(a,b,n=5):return sum(x<1 for x in pair(a,b,n))
reference_matrix=json.loads((module/'section6_reference.json').read_bytes())
def rows(name):
    return reference_matrix[name]
def check(table,case,row,nums):
    assert len(row)==len(nums),(table,case,row,nums)
    for col,(x,y) in enumerate(zip(row,nums)):
        if y is None:continue
        trim=x.strip().rstrip('\\').replace('$','').replace(' ','').replace(r'\,','').replace(r'\%','').replace(r'\textendash','0')
        if isinstance(y, str):
            values.append((table,case,col+1,trim,y,0,trim==y))
            continue
        t=re.sub(r'\\times10\{?','e',trim.replace('^','')).replace('}','')
        n1=t.split('e')[0]; power=(int(t.split('e')[1]) if 'e' in t else 0)
        decimals=len(n1.split('.')[1]) if '.' in n1 else 0
        delta=abs(float(t)-y)/(10**(power-decimals))
        values.append((table,case,col+1,trim,y,delta,delta<=.500001))
        if delta>.500001:print('MISMATCH',values[-1])
def sd(name):
    return json.loads(zlib.decompress((data/'sdtm'/(name+'.z')).read_bytes()))
for name in ['main500','sizes','portable','burgers_net','cost_accuracy','cost_front','plane_pair','residual_sweep','front_follow']:
    d=sd(name)
    assert len(set(a['id'] for a in d['rows']))==len(d['rows'])
    for r in d['rows']:
        c=r['config']
        assert c['steps']==r['step']==r['stopped_at']
        p,seed,arm=r['id'].split('_'); assert int(seed)==c['seed']
        add('sdtm/'+name,r['id'],int(seed),p+arm,r,np.square(r['err']),np.square(d['norm'][c['problem']]))
    print(name,len(d['rows']))
alg=['fixed','fft','omp']
for p,row in zip(['Bt500','Bt1000','At250','At500','Tt250','Tt500'],rows('sizes')):
    check('12',p,row,[None,int(p[2:])]+[get(p+m,n=10) for m in alg]+[get(p+m,'wall',mean,10)for m in alg])
for p,U,V in [('B','500','1000'),('A','250','500'),('T','250','500')]:
    assert all(wins(p+'t'+U+'omp',p+'t'+V+m,10)==10 for m in alg[:2])
for p,row in zip(['Bg500','Bm500','Ag250','Am250','Tg500','Tm500'],rows('network')):
    best=sum(a<1 and b<1 for a,b in zip(pair(p+'omp',p+'fft'),pair(p+'omp',p+'fixed')))
    assert row[6].strip()==str(best)+'/5'
    check('13',p,row,[None,None]+[get(p+m) for m in alg]+[get(p+'omp','est',max),f'{best}/5']+[get(p+m,'wall',mean)for m in alg])
for m,row in zip(alg+['loose18','loose16','loose14','double'],rows('trade')):
    ns=[None]
    for p in 'ATF':
        k='Cost'+p+m
        ns.extend([get(k),get(k,'updates',mean),get(k,'wall',mean)])
    check('14',m,row,ns)
for p in 'BAT':
    g=[get('Kappa'+p+m)for m in ['k10','k30','omp','k300','k1000']]
    print('Kappa',p,g,max(g)/min(g))
assert wins('FollowFloose18','FollowFomp',12)==6
assert all(x<1 for x in pair('FollowFloose18','FollowFomp',12,'wall'))
for p,row in zip(['Qt250fixed','Qt250omp','Qt500fixed','Qt500omp'],rows('plane')):
    check('legacy-plane',p,row,[None,None,get(p,n=10),get(p,'final',gm,10),get(p,'updates',mean,10),None if p.endswith('fixed') else get(p,'avg_kept',mean,10),get(p,'wall',mean,10)])
for p,n in [('Qt250',9),('Qt500',10)]:
    assert wins(p+'omp',p+'fixed',10)==n
    assert all(r['initial']==groups[p+'fixed'][i]['initial']for i,r in groups[p+'omp'].items())
for r in recs('followup19/shared19/export'):
    a=r['args'];p=r['problem']+a['net']+str(int(a['alpha']*100))
    for m in ('fixed','sfr'):
        add('followup19/shared19',r['id'],a['seed'],p+m,r[m],r[m]['error_energy'],r['reference_energy'],param=a)
for name,row in zip([a+b for a in ['flower','phase']for b in ['tanh','gaussian','ms']],rows('shared_domains')):
    z=next(iter(groups[name+'0sfr'].values()))['param']
    ns=[None,None,z['r'],z['sigma'],z['kappa']]
    for domain in ('0','55'):
        p=name+domain
        n=wins(p+'sfr',p+'fixed')
        assert row[len(ns)+3].strip().rstrip('\\').strip()==str(n)+'/5'
        ns.extend([get(p+'fixed'),get(p+'sfr'),100*(1-get(p+'sfr')/get(p+'fixed')),f'{n}/5'])
        assert all(r['initial']==groups[p+'fixed'][i]['initial'] for i,r in groups[p+'sfr'].items())
    check('16',name,row,ns)
h=np.sum(np.load(data/'followup19/fem19/a55_k64_n1200.npz')['reference']**2,axis=1)
for r in recs('followup19/phase19abl/export'):
    for m in ('random','coef','omp','sfr'):
        a=r[m]
        add('followup19/phase19abl',r['id'],r['args']['seed'],'abl'+m,a,a['error_energy'],h,p=mean(t['p']for t in a['events']))
for m,row in zip(['random','coef','omp','sfr'],rows('phase_selection')):
    p='abl'+m
    check('6',p,row,[None,get(p,'p',mean),get(p,'updates',mean),get(p),get(p,'est',max),get(p,'final',gm)])
for p in ['junction','helix']:
    for case in ['confirm','initial']:
        name='jcp21/'+p+'_'+case
        for r in recs(name):
            t=r['task']
            if p=='junction':
                g=r['grad'];a,b=norm(g['err2'],g['den2'])
                assert math.isclose(g['est'],a,rel_tol=1e-13) and math.isclose(g['final'],b,rel_tol=1e-13)
                r['gradient']=b
            key=p+case+('%g'%t['r'])+t['method']
            add(name,t['id'],t['seed'],key,r,r['err2'],r['den2'])
table=rows('dynamic')
for p,row in zip(['junctionconfirm1.2','junctioninitial0.3','junctioninitial1.2','helixconfirm2','helixinitial1','helixinitial2'],table):
    assert row[5].strip()==str(wins(p+'sfr',p+'fixed'))+'/5'
    assert all(all(r[j]==groups[p+'fixed'][i][j]for j in ('initial_par','initial_u','initial_c'))for i,r in groups[p+'sfr'].items())
    check('18',p,row,[None,None,None]+[get(p+m)*100 for m in ('fixed','sfr')]+[str(wins(p+'sfr',p+'fixed'))+'/5']+[100*get(p+m,'gradient')for m in ('fixed','sfr')]+[get(p+m,'seconds',mean)for m in ('fixed','sfr')])
for (p,r,s),row in zip([('junctioninitial','0.3','1.2'),('helixinitial','1','2')],table[-2:]):
    ratios=pair(p+r+'sfr',p+s+'fixed')
    assert max(ratios)<1
    check('18',p,[None]*5+[row[3],row[4].split('{')[-1].split('}')[0],None,row[5].split('{')[-1].split('}')[0]], [None]*5+[f'{sum(x < 1 for x in ratios)}/5',gm(ratios),None,max(ratios)])
h=np.sum(np.load(data/'followup19/refe19/reference.npz')['reference']**2,axis=1)
for r in recs('followup19/e19/export'):
    for m in ('fixed','tuned','sfr'):
        if m not in r:continue
        a=r[m]; t=a['args']
        add('followup19/e19',t['net']+'_'+str(t['seed']),t['seed'],'e'+t['net']+m,a,a['error_energy'],h)
for p,row in zip(['etanh','egaussian','ems'],rows('further_checks')):
    k=p+('fixed' if p=='egaussian' else 'tuned')
    check('D.1',p,row,[None,get(k,'r',mean),get(p+'sfr','r',mean),100*get(k),100*get(p+'fixed'),100*get(p+'sfr')])
    print(p,'same/own',wins(p+'sfr',p+'fixed'),wins(p+'sfr',k))
for r in recs('jcp21/compare1'):
    t=r['task']; assert len(r['events'])==r['updates']
    add('jcp21/compare1',t['id'],t['seed'],t['solver'],r,r['err2'],r['den2'])
for p,row in zip(['ddad','sfr'],rows('external')):
    check('19',p,row,[None,None,None,get(p,'task',lambda ts:mean(a['N'] for a in ts)),get(p),get(p,'est',max),get(p,'final',gm),get(p,'updates',mean),get(p,'seconds',mean)])

# Total timings, as stored. Verify calibration rule in the two preliminary runs.
for batch in ['cost19dev','cost19test','rough19test']:
    name='followup19/'+batch
    d=js(data/name/'export/manifest.json')
    assert len(d['cases'])==len(d['rows']) and d['status']=='complete'
    for a,r in zip(d['cases'],d['rows']):
        c=r['config'];assert a['config']==c and r['status']=='completed' and c['steps']==r['step']
        q=r['metrics']
        add(name,r['id'],c['seed'],batch+a['label'],dict(r,**q),np.square(q['err_norm']),np.square(q['ref_norm']))
for p,row in zip(['burgers_fixed_1','burgers_fft_1','burgers_omp_0','transport_fixed_1','transport_fft_1','transport_omp_0'],rows('accuracy_cost')):
    k='cost19test'+p
    check('Fig. 24',p,row,[None,None,get(k,'config',lambda arr:mean(a['width']for a in arr)),get(k),get(k,'est',max),get(k,'updates',mean),get(k,'wall',mean)])
    choices=['cost19dev'+p[:-1]+j for j in '01']
    for j in choices:assert groups[k].keys().isdisjoint(groups[j].keys()) and len(groups[j])==2
    for threshold in ([1e-6,1e-8] if p.startswith('burgers')else [2e-3,1e-6]):
        passed=[q for q in choices if get(q,'est',max,2)<=threshold]
        selected=min(passed,key=lambda j:get(j,'wall',mean,2)) if passed else min(choices,key=lambda j:get(j,'est',max,2))
        assert selected=='cost19dev'+p,(threshold,p,selected)
print('cost19',[(p,sum(r['solver']['solves'] for r in groups[p].values()),sum(r['solver']['factorizations'] for r in groups[p].values()),get(p,'refresh',mean),get(p,'order_seconds',mean)) for p in groups if p.startswith('cost19test') and 'omp' in p])
for p,printed in zip(['fixed_0','fft_0','omp_2','fixed_1'],['8.90e-6','1.09e-4','7.19e-6','7.44e-6']):
    k='rough19testrough_'+p
    check('Sec. D.3',p,[printed],[get(k)])
for r in recs('jcp21/vortex_confirm'):
    t=r['task']
    add('jcp21/vortex_confirm',t['id'],t['seed'],'vortex'+t['method'],r,r['err2'],r['den2'])
for m,ee,em in [('fixed','0.0749','0.152'),('sfr','0.0969','0.155')]:
    p='vortex'+m
    check('Sec. D.3',p,[ee,em],[get(p),get(p,'mid')])
assert wins('vortexfixed','vortexsfr')==5
for r in recs('followup19/geo19/export','compression*.json'):
    u=r['summary'];a=u['args']
    for m in ('fixed','sfr','tuned'):
        k='comp'+a['net']+str(int(100*a['alpha']))+m
        add('followup19/geo19',r['id'],a['seed'],k,u[m],r[m+'_energy'],r['reference_energy'])
for i,(e1,e2) in zip(['0','55'],[('1.153','0.428'),('1.519','0.533')]):
    p='comptanh'+i
    check('Fig. 18',p,[e1,e2],[100*get(p+'fixed'),100*get(p+'sfr')])
for net in ['tanh','gaussian']:
    print('Compression',net,[sum(wins('comp'+net+i+'sfr','comp'+net+i+m)for i in ['0','55']) for m in ['fixed','tuned']])
for batch in ('phase_budget','scale'):
    name='rev20/'+batch
    for r in recs(name):
        t=r['task']
        if batch=='phase_budget':
            key=t['rule']+str(t['width'])
            assert r['area_err']==abs(r['positive'][-1]-r['positive_ref'][-1])
        else:
            key=t['problem']+t['arm']
            assert r['updates']==len(r['search'])
        add(name,t['id'],t['seed'],key,r,r['error2'],r['den2'])
for p,row in zip(['fixed180','timed180','fixed400','fixed480'],rows('phase_budget')):
    v=next(iter(groups[p].values()))['task']
    check('E.2',p,row,[None,v['width'],v['r'],get(p),get(p,'final'),get(p,'area_err',mean),get(p,'seconds',mean)])
for p,row in zip(['burgersscale','burgerssfr','transportscale','transportsfr'],rows('scale_control')):
    check('Sec. E.3',p,row,[None,None,get(p),get(p,'est',max),get(p,'updates',mean),get(p,'changes',mean),get(p,'seconds',mean)])
mt=defaultdict(list)
for a in recs('rev20/timing'):
    m=a['config']['width']; assert len(a['matrices'])==3
    for z in a['matrices']:
        assert all(z[p]['original_check']['passed'] and z[p]['compressed_check']['passed'] and len(z[p]['ms'])==6 for p in ('gpu','full','reduced'))
        assert med(z['reduced']['ms'])<min(med(z['gpu']['ms']),med(z['full']['ms']))
        mt[m].append(z)
for w,row in zip([250,500,1000],rows('equal_timing')):
    v=mt[w];assert len(v)==9
    sel,secs=[],[]
    for p in ['gpu','full','reduced']:
       sel.append(mean(len(z[p]['ids'])for z in v));secs.append(med(med(z[p]['ms'])for z in v))
    check('E.1',w,row,[w]+sel+secs+[secs[1]/secs[2]])
# r* and r0 from development, before final refinements of N. Confirm seeds are disjoint.
for p,dev,r0,rs in [('junction','junction_scale',.3,1.2),('helix','helix_scales',1.,2.)]:
    rates=defaultdict(list); seeds=set()
    for a in recs('jcp21/'+dev):
        t=a['task'];assert t['method']=='fixed'
        rates[t['r']].append(a);seeds.add(t['seed'])
    print('dev',p,sorted(rates),seeds)
    for fld,r in [('initial',r0),('est',rs)]:
       assert min(rates,key=lambda j:gm(a[fld]for a in rates[j]))==r
    assert all(groups[k].keys().isdisjoint(seeds)for k in groups if k.startswith(p))
# Keep extra validations out of the current paper's numbered tables.
supplemental = [v for v in values if v[0].startswith(('legacy-', 'Sec.', 'Fig.'))]
values = [v for v in values if not v[0].startswith(('legacy-', 'Sec.', 'Fig.'))]
assert all(v[-1] for v in supplemental)
with (here/'diagnostics.csv').open('w', newline='') as f:
    w=csv.writer(f)
    w.writerow(['source','case','column','reference','from_runs','deviation_units_last_digit','match'])
    w.writerows(supplemental)
for filename,header,items in [('table_cells.csv',['table','case','column','printed','from_runs','deviation_units_last_digit','match'],values),('trajectory_metrics.csv',['batch','id','seed','series','recalculated_est','reported_est','recalculated_final','reported_final','recorded_seconds','updates'],recalc)]:
    with (here/filename).open('w',newline='')as f:
        w=csv.writer(f);w.writerow(header);w.writerows(items)
print('table cells',len(values),Counter(v[0] for v in values))
print('trajectory metrics',len(recalc),Counter(r[0]for r in recalc))
print('max relative discrepancy',max(abs(q[4]/q[5]-1)for q in recalc),max(abs(q[6]/q[7]-1)for q in recalc))
assert all(v[-1]for v in values)

# Additional checks. Keep separate since ten sigma controls repeat other tests.
values.clear()
s=iter(rows('network_details'))
sigma_runs=[]
for name,batch,start,sigma in [('burgers','ranking','RankB_',.06),('front','cost_front','CostF_',.08)]:
    d=sd(batch)
    y={r['id']:r for r in d['rows'] if r['id'].startswith(start)and r['id'].endswith('_omp')}
    assert len(y)==5
    for r in recs('jcp21/probe_'+name):
        assert r['matched_control'] and r['raw_sha']==r['control_sha']==y[r['control_id']]['raw_sha']
    vals=defaultdict(dict)
    for r in y.values():
        est,last=norm(np.square(r['err']),np.square(d['norm'][name]))
        dx=norm(np.square(r['dx_err']),np.square(d['dx_norm'][name]))[0] if name=='front' else None
        assert math.isclose(est,r['est']) and math.isclose(last,r['final'])
        vals[1][r['config']['seed']]=(est,dx,r['updates'])
    for r in recs('jcp21/sigma_'+name):
        v=r['task']; f=v['factor']; c=y[r['control_id']]
        assert c['raw_sha']==r['control_sha']and r['status']=='completed'and r['step']==r['config']['steps']
        assert all(a==r['config'][k]for k,a in c['config'].items()if k not in ('id','sigma'))
        assert sigma*f==r['config']['sigma']==v['sigma']
        est,last=norm(r['err2'],r['den2'])
        assert math.isclose(est,r['est']) and math.isclose(last,r['final'])
        dx=norm(r['dxerr2'],r['dxden2'])[0] if name=='front' else None
        if dx:assert math.isclose(dx,r['dx_est'])
        vals[f][v['seed']]=(est,dx,r['updates'])
    for f in (.5,1,2):
        assert vals[1].keys()==vals[f].keys()
        sigma_runs.extend([name,seed,f,*measure] for seed,measure in vals[f].items())
        e,dx,n=zip(*vals[f].values())
        check('Fig. 15',name+str(f),next(s),[None,sigma*f,gm(e),gm(e)/gm(r[0]for r in vals[1].values()),max(e),gm(dx) if name=='front'else None,mean(n)])
assert all(v[-1] for v in values)
with (here/'sigma_runs.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['problem','seed','factor','est','dx_est','updates'])
    w.writerows(sigma_runs)
with (here/'sigma_cells.csv').open('w',newline='')as f:
    w=csv.writer(f);w.writerow(['table','case','column','printed','from_runs','deviation_units_last_digit','match']);w.writerows(values)
d=sd('trigger_dev')
X={r['id'].rsplit('_',1)[0]:r for r in d['rows']if r['id'].endswith('trigger')}
Y={r['id'].rsplit('_',1)[0]:r for r in d['rows']if r['id'].endswith('relative')}
assert X.keys()==Y.keys()and len(X)==12 and sum(X[k]['est']>Y[k]['est']for k in X)==11
for q,n,m in [(X,2131,1801),(Y,1112,0)]:
    assert sum(t['updates']for t in q.values())==n and sum(t['unchanged']for t in q.values())==m
assert wins('CostFloose18','CostFomp')==4
for p,t,e,m in [('FollowFomp',21.53,1.33e-5,3.17e-3),('FollowFloose18',19.76,5.71e-6,1.42e-5)]:
    assert round(get(p,'wall',mean,12),2)==t and float('%.3g'%get(p,n=12))==e and float('%.3g'%get(p,'est',max,12))==m
for p,b in [('flower','rotateDev19'),('phase','phase19dev')]:
    d=js(data/'followup19'/b/'export/manifest.json')
    assert len(d['plan'])==len(d['rows'])==168
    for net,v in d['selected'].items():
        for arm in ('fixed','sfr'):
            opts=defaultdict(list);ss=set()
            for t,r in zip(d['plan'],d['rows']):
                if t['net']!=net or t['arm']!=arm:continue
                ss.add(t['seed'])
                if r['status']!='ok':
                    assert(p,net,arm,t['alpha'],d['policies'][t['index']])==('phase','gaussian','sfr',.55,[.65,100.])
                    continue
                opts[t['index']].append(r['est'])
            key=min((i for i in opts if len(opts[i])==4),key=lambda i:gm(opts[i]))
            assert math.isclose(gm(opts[key]),v[arm+'_score'],rel_tol=1e-12)
            if arm=='fixed':assert d['scales'][key]==v['tuned_r']
            else:assert d['policies'][key]==[v['sigma'],v['kappa']]
            for dom in ('0','55'):
                g=groups[p+net+dom+arm]
                assert ss.isdisjoint(g)
                for row in g.values():
                    z=row['param'];assert [z['r'],z['sigma'],z['kappa']]==[v['tuned_r'],v['sigma'],v['kappa']]
d=js(data/'followup19/e19dev/export/manifest.json')
for net,v in d['selected'].items():
    for arm in ('fixed','sfr'):
        opts=defaultdict(list);ss=set()
        for t,r in zip(d['cases'],d['rows']):
            if t['net']!=net:continue
            ss.add(t['seed']);assert r[arm]['status']=='ok'
            opts[t['r']].append(r[arm]['est'])
        key=min(opts,key=lambda i:gm(opts[i]))
        assert len(opts)==7 and all(len(w)==2 for w in opts.values())
        assert key==v[arm]['r'] and math.isclose(gm(opts[key]),v[arm]['est'])
        g=groups['e'+net+('tuned' if net!='gaussian'and arm=='fixed' else arm)]
        assert ss.isdisjoint(g)and all(q['r']==key for q in g.values())
print('Additional checks passed: sigma, trigger, parameter selection for 16 and D.1')

# For the ball, compute errors directly from all archived field snapshots, using
# the closed form in the manuscript. No integration, fitting or new data.
centers=defaultdict(dict)
snaps=[]
for key in ('helix_confirm','helix_initial'):
    for a in recs('jcp21/'+key):
        t=a['task']; file=data/'jcp21'/key/(t['id']+'_snap.npz')
        assert hashlib.sha256(file.read_bytes()).hexdigest()==a['snap_sha']
        with np.load(file,allow_pickle=False)as q:
            z3=q['Z'];x,y,z=z3.T;d=1-(x*x+y*y+z*z)
            all_u=q['U'];ids=range(101) if len(all_u)==101 else (0,50,100)
            for n,U in zip(ids,all_u):
                theta=(np.pi*(1+z)/2)*(n/100);c,s=np.cos(theta),np.sin(theta)
                b=x*c+y*s;v=2*d*b;h=math.exp(-3.4*n/100)
                rad=v*v+(1-v*v)*h;exact=v/np.sqrt(rad)
                err=math.sqrt(np.sum((U-exact)**2));ref=math.sqrt(np.sum(exact**2))
                de=abs(err-math.sqrt(a['err2'][n]));dh=abs(ref-math.sqrt(a['den2'][n]))
                assert de<1e-12 and dh<1e-12
                snaps.append((key,t['id'],n,err,ref,de,dh))
            dv=-4*z3*b[:,None]+2*d[:,None]*np.column_stack((c,s,np.pi*(y*c-x*s)/2))
            grad=(h/(rad**1.5))[:,None]*dv
            ge=math.sqrt(np.sum((q['grad']-grad)**2)/np.sum(grad**2))
            assert abs(ge-a['gradient'])<1e-12
            p=q['par'][-1]; c=q['c'][-1,:-1]
            centers[t['seed'],t['r']][t['method']]=math.fsum(c*p[:,1]/np.cosh(p[:,3])**2)
assert len(snaps)==1070 and len(centers)==15
assert all(abs(d['sfr']-2*math.exp(1.7))<abs(d['fixed']-2*math.exp(1.7)) for d in centers.values())
assert [round(mean(d[m]for (k,r),d in centers.items()if r==1),2)for m in ('fixed','sfr')]==[6.50,7.10]
with (here/'ball_fields.csv').open('w',newline='')as f:
    w=csv.writer(f);w.writerow(['batch','id','frame','error_norm','reference_norm','abs_delta_error_norm','abs_delta_ref_norm']);w.writerows(snaps)
print('Ball snapshot comparisons',len(snaps),max(z[-2]for z in snaps),max(z[-1]for z in snaps))

# Auxiliary inputs to Appendices D--E. Check the actual stored finite-element
# arrays against one another, without regenerating any reference solution.
for dom,dt,dx in [(0,2.35e-5,4.16e-5),(55,2.59e-5,9.13e-5)]:
    folder=data/'followup19/fem19'
    ref={}
    for item in js(folder/f'ref{dom}.json'):
        f=folder/item['file']
        assert hashlib.sha256(f.read_bytes()).hexdigest()==item['file_sha']
        if item['k']==24:continue
        assert item['dof']=={40:18961,64:48769}[item['k']]
        ref[item['k'],item['N']]=np.load(f)['reference']
    for u,v,goal in [(ref[40,600],ref[40,1200],dt),(ref[40,1200],ref[64,1200],dx)]:
        ratio=norm(np.sum((u-v)**2,axis=1),np.sum(v*v,axis=1))[0]
        assert float('%.3g'%ratio)==goal
for p,dev,r0,n,inc in [('junction','junction_scale',1.2,1000,82.4),('helix','helix_scales',2,300,5.1)]:
    vals=defaultdict(list)
    for batch in(dev,p+'_mesh'):
        for a in recs('jcp21/'+batch):
            t=a['task']
            if t['r']!=r0:continue
            est,last=norm(a['err2'],a['den2'])
            vals[t['method'],t['N']].append(est)
    for m in ('fixed','sfr'):
        assert len(vals[m,n])==len(vals[m,n*2])==2
        delta=100*(gm(vals[m,n*2])/gm(vals[m,n])-1)
        if m=='fixed':assert abs(delta)<.001
        else:assert round(delta,1)==inc
for a in recs('jcp21/junction_check'):
    assert a['step_count']==2*a['original_steps']and abs(a['est']/a['adaptive_est']-1)<.003
# Two-dimensional stored fields, five snapshots per run.
snap2=[]
folder=data/'jcp21/junction_confirm'
baseline=js(folder/'manifest.json')['tests']
truth=folder/'truth.npz'
assert hashlib.sha256(truth.read_bytes()).hexdigest()==baseline['ref_snap_sha']
ref=np.load(truth)['ref']
for batch in ['junction_confirm','junction_initial','vortex_confirm']:
    folder=data/'jcp21'/batch
    if batch.startswith('junction'):assert js(folder/'manifest.json')['tests']['reference']==baseline['reference']
    for a in recs('jcp21/'+batch):
        t=a['task'];f=folder/(t['id']+'_snap.npz')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==a['snap_sha']
        with np.load(f)as q:
            for i,v in enumerate(q['u']):
                if batch.startswith('junction'):
                    er=np.linalg.norm(v[0]-ref[i,0])
                    grad=np.linalg.norm(v[1:]-ref[i,1:])
                    gd=abs(grad-math.sqrt(a['grad']['err2'][25*i]))
                    assert gd<1e-11
                else:
                    z=q['test'];d=1-np.abs(z)**2;theta=4*np.pi*math.sin(np.pi*i/4)*d
                    exact=2*d*(z.real*np.cos(theta)+z.imag*np.sin(theta))
                    er=np.linalg.norm(exact-v); gd=None
                diff=abs(er-math.sqrt(a['err2'][25*i]));assert diff<1e-11,(batch,diff)
                snap2.append((batch,t['id'],i*25,er,diff,gd))
assert len(snap2)==200
with (here/'square_disk_fields.csv').open('w',newline='')as f:
    w=csv.writer(f);w.writerow(['batch','id','frame','error_norm','abs_delta_error_norm','abs_delta_gradient_error_norm_square']);w.writerows(snap2)
rat=[r['d'][1]/r['d'][0]for r in groups['vortexsfr'].values()]
assert [round(x,2)for x in(min(rat),max(rat))]==[1.16,1.63]
rr=defaultdict(list)
for a in recs('jcp21/devad1'):
    r=norm(a['err2'],a['den2'])[0]
    assert a['task']['seed']not in groups['ddad']
    rr[a['task']['N']].append(r)
assert [float('%.3g'%gm(rr[i]))for i in(500,1000)]==[5.52e-5,1.51e-5]
assert round(math.log2(gm(rr[500])/gm(rr[1000])),2)==1.87
for b in ('compare1','devad1'):
    folder=data/'jcp21'/b;mf=js(folder/'manifest.json')
    assert mf['status']=='complete'and len(mf['plan'])==len(mf['runs'])
    opt=mf['tests']['options']
    assert opt['m']==700 and opt['n']==1500 and opt['start']=='IMEX Euler'
    for u,v in zip(mf['plan'],mf['runs']):
        f=folder/(u['id']+'.json')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==v['sha'] and js(f)['task']==u
for k,name,secs in [('ddad','learn',40.06),('ddad','resolves',67.61),('sfr','refresh',4.87)]:
    assert round(mean(u['timings'][name]for u in groups[k].values()),2)==secs
for k in groups['ddad']:
    a,b=groups['sfr'][k],groups['ddad'][k]
    assert a['config']['width']==500 and a['config']['n']==4097
    assert a['solver']['solves']==10001+a['updates']and len(b['path'])==1000+b['updates']
    np.testing.assert_allclose(a['den2'],b['den2'],rtol=1e-14)
print('Square, disk, reference and timing checks passed',len(snap2),max(q[4]for q in snap2),max(q[5]or 0 for q in snap2))

