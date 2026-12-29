"""Recompute SDTM C/D aggregates from immutable compact packets on a separate host."""
from pathlib import Path
import sys,json,math,hashlib,statistics as stats,csv
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE)]
import reference
from reference import np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=HERE.parents[2]
O=root/'output/experiments-2026-12-19'
R=root/'experiments/results/followup19'
NAMES={'fixed':'Fixed','fft':'FFT-R','omp':'SFR'}
COLORS={'fixed':'#465d7c','fft':'#ca6223','omp':'#008479'}
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':10.5,'pdf.fonttype':42,'axes.linewidth':.55,
                     'axes.labelcolor':'#182c40','axes.edgecolor':'#637484','text.color':'#182c40'})
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
    with open(O/(name+'.csv'),'w',newline='',encoding='utf8') as fp:
        w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def check_metrics(q,truth):
    a=np.array(q['err_norm']);b=np.linalg.norm(truth,axis=1)
    assert len(a)==len(b)
    np.testing.assert_allclose(b,q['ref_norm'],atol=2e-12,rtol=1e-13)
    s=lambda x:np.sum(x[:-1]**2+x[1:]**2)
    np.testing.assert_allclose([np.sqrt(s(a)/s(b)),a[-1]/b[-1],a[0]/b[0],max(a/b)],
                               [q['est'],q['final'],q['initial'],q['peak']],rtol=2e-13,atol=1e-16)
def load(task,stage):
    d=R/(task+'19'+stage)/'export'
    meta=read(d/'finished.json')
    path=d/'manifest.json'
    assert sha(path)==meta['sha']
    man=read(path)
    assert man['source']['driver']==sha(HERE/'studies.py')
    assert man['source']['main']==sha(HERE.parent/'main500.json')
    assert man['source']['solver']==read(R/'cap19_checks.json')['solver']
    assert man['status']=='complete' and len(man['rows'])==len(man['cases'])==meta['count']
    if task=='rough':
        rp=R/'refc19'
        refdata=read(rp/'checks.json')
        assert man['ref']==refdata['data']==sha(rp/'reference.npz')
        assert man['source']['rough']==refdata['sha']==sha(HERE/'rough_ref.py')
        a=np.load(rp/'reference.npz')
        ref=a['truth'][[0]+list(range(5,105))]
        ix=abs(a['x'])>.9
    else:
        refs={eq:reference.truth(eq,4096) for eq in ('burgers','transport')}
    ids=set();initials={};rows=[]
    for c,row in zip(man['cases'],man['rows']):
        p=c['config']
        assert p==row['config'] and row['id']==p['id'] and row['id'] not in ids
        ids.add(row['id']);eq=c['eq']
        if p['arm']=='omp':assert p['K']==p['width'] and p['backend']=='relative9999'
        key=(eq,p['width'],p['seed'],p['r'])
        if row['initial']:
            val=row['initial'],row.get('initial_u')
            assert val==initials.setdefault(key,val)
        entry=dict(id=p['id'],problem=eq,seed=p['seed'],method=NAMES[p['arm']],index=c['index'],M=p['width'],r=p['r'],
                   cap=p['cap'] if p['arm']=='fft' else '',status=row['status'],step=row['step'],seconds=row['wall'],
                   updates=row['updates'],reason=row.get('error'))
        if row['status']=='completed':
            assert row['step']==p['steps']
            assert row['solver']['factorizations']==row['updates']+1
            q=row['metrics']
            if task=='rough':
                h=row['startup_errors']
                assert h['initial_target']<1e-13 and h['bdf']<1.e-12
                check_metrics(h['error'],a['truth'][:4])
                check_metrics(row['edge'],ref[:,ix]);check_metrics(row['inside'],ref[:,~ix])
                check_metrics(row['late'],ref[1:])
                entry.update(early_1=h['error']['err_norm'][1]/h['error']['ref_norm'][1],
                     early_2=h['error']['err_norm'][2]/h['error']['ref_norm'][2],early_3=h['error']['final'],
                     startup_edge_max=max(h['edge_max']),startup_derivative_jump=max(abs(x) for x in h['derivative_jump']),
                     est_edge=row['edge']['est'],est_interior=row['inside']['est'],est_after_001=row['late']['est'])
            else:ref=refs[eq]
            check_metrics(q,ref)
            entry.update({k:q[k] for k in ('initial','est','final','peak','maxabs')})
        rows.append(entry)
    write(task+'_'+stage+'_runs',rows)
    return man,rows
def rough_figure(man,labels):
    fig,axes=plt.subplots(1,2,figsize=(7,2.75),gridspec_kw={'width_ratios':[1,1.5]})
    handles=[]
    for label in labels:
        runs=[row for c,row in zip(man['cases'],man['rows']) if c['label']==label and row['status']=='completed']
        if not runs:continue
        p=runs[0]['config'];m=p['arm']
        line=NAMES[m]+(' ($r=%g$)'%p['r'] if m!='fft' else ' ($r_{\\max}=%g$)'%p['cap'])
        kind='--' if m=='fixed' else '-'
        clr=COLORS[m]
        if m=='fixed' and len([q for q in labels if 'fixed' in q])>1 and next(q for q in labels if 'fixed' in q)!=label:clr='#a683ac';kind=':'
        handles.append(Line2D([],[],color=clr,lw=1.4,ls=kind,label=line))
        for ax,k in zip(axes,('early','full')):
            arr=[v['startup_errors']['error'] if k=='early' else v['metrics'] for v in runs]
            curves=np.array([np.array(a['err_norm'])/a['ref_norm'] for a in arr])
            times=np.arange(4) if k=='early' else np.arange(101)[1:]/100
            if k!='early':curves=curves[:,1:]
            low,high=np.quantile(curves,[.25,.75],axis=0)
            ax.fill_between(times,low,high,color=clr,alpha=.11,lw=0)
            ax.semilogy(times,np.exp(np.mean(np.log(curves),0)),lw=1.3,ls=kind,c=clr,marker='o' if k=='early' else None,ms=3)
    for ax in axes:
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.grid(axis='y',lw=.45,alpha=.3);ax.tick_params(labelsize=9)
    axes[0].set_xticks([0,1,2,3]);axes[0].set_xlabel('Startup step');axes[0].set_ylabel('Relative $L^2$ error')
    axes[1].set_xlabel('$t$');axes[1].set_xlim(0.,1.)
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,-.055),ncol=len(handles),frameon=False,fontsize=9.5,columnspacing=1)
    fig.subplots_adjust(wspace=.3,bottom=.29)
    for ext in ('.png','.pdf'):fig.savefig(O/('rough_errors'+ext),dpi=300,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)
def analyze(task,devonly):
    dev,rows=load(task,'dev')
    if devonly:
        for key in dict.fromkeys(c['label'] for c in dev['cases']):
            print(key,[format(q['est'],'.4g') if 'est' in q else q['status'] for q,c in zip(rows,dev['cases']) if c['label']==key])
        return
    man,rr=load(task,'test')
    assert not {r['seed'] for r in rows}&{r['seed'] for r in rr}
    summary=[];labels=[]
    for k,choices in man['selected'].items():
        candidates=[]
        for ix in range(3 if task=='rough' else 2):
            q=[r for r,c in zip(rows,dev['cases']) if c['label']==f"{k}_{ix}"]
            assert len(q)==2
            if all(r['status']=='completed' for r in q):candidates.append((ix,stats.geometric_mean(r['est'] for r in q),max(r['est'] for r in q),stats.mean(r['seconds'] for r in q)))
        for sel in choices:
            label=k+'_'+str(sel['index'])
            if label not in labels:labels.append(label)
            z=[r for r,c in zip(rr,man['cases']) if c['label']==label]
            assert len(z)==5
            good=[r for r in z if r['status']=='completed']
            d={x:z[0][x] for x in ('problem','method','M','r','cap')}
            d.update(total=len(z),completed=len(good))
            if task=='cost':
                target=sel['goal']
                valid=[q for q in candidates if q[2]<=target]
                expected=min(valid,key=lambda q:q[3]) if valid else min(candidates,key=lambda q:q[2])
                assert sel['index']==expected[0] and sel['met_dev']==bool(valid)
                reached=[r for r in good if r['est']<=target]
                d.update(tolerance=target,development_qualified=sel['met_dev'],success=len(reached),
                         mean_time_if_success=stats.mean(r['seconds'] for r in reached) if reached else None)
            else:
                if not sel.get('match'):assert min(candidates,key=lambda q:q[1])[0]==sel['index']
                d['control']='same_r' if sel.get('match') else 'selected'
            if good:
                d.update(mean_seconds=stats.mean(r['seconds'] for r in good),mean_updates=stats.mean(r['updates'] for r in good),
                    worst=max(r['est'] for r in good),median=stats.median(r['est'] for r in good))
                for measure in ['est','final','initial','early_3','est_edge','est_interior','est_after_001']:
                    if measure in good[0]:d[measure]=stats.geometric_mean(r[measure] for r in good)
            summary.append(d)
            print(d['problem'],d['method'],d['M'],d.get('tolerance'),d.get('success'),d['completed'],d.get('est'),d.get('mean_seconds'))
    write(task+'_summary',summary)
    if task=='rough':rough_figure(man,labels)
if __name__=='__main__':analyze(sys.argv[1],'--dev' in sys.argv)
