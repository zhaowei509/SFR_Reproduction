"""Choose Fixed widths from development times only. The test plan is written
before the held-out solves. Use with phase20.run, single-threaded BLAS."""
from study import *
import phase20 as P
from phase20 import task, DEV, TEST, fem, f, deep, A
import statistics as st
RS=[3.,4.,6.]
def build_dev(widths):
    plan=[]
    for i,seed in enumerate(DEV):
        plan.append(dict(task(seed,'timed',180,4.),id='before_'+str(seed)))
        for w in widths[::1 if not i else -1]:
            for r in RS[::1 if not i else -1]:plan.append(task(seed,'fixed',w,r))
        plan.append(dict(task(seed,'timed',180,4.),id='after_'+str(seed)))
    return plan
def choose(paths):
    fixed={}
    times=[]
    summary={}
    for path in paths:
        a=read(path)
        assert a['status']=='complete' and all(row['status']=='ok' for row in a['runs'])
        for t,row in zip(a['plan'],a['runs'],strict=True):
            if t['rule']=='fixed':
                fixed.setdefault(t['width'],{}).setdefault(t['r'],[]).append(row)
            else:times.append(row['seconds'])
    for w,arms in fixed.items():
        assert set(arms)==set(RS) and all(len(v)==2 for v in arms.values())
        scores={r:st.geometric_mean(x['est'] for x in group) for r,group in arms.items()}
        r=min(scores,key=scores.get)
        summary[w]=dict(r=r,seconds=st.mean(x['seconds'] for x in arms[r]),scores=scores)
    return st.mean(times),summary
def build_test(target,rows):
    def dt(w):return rows[w]['seconds']-target
    a=[w for w in rows if dt(w)<=0]
    b=[w for w in rows if dt(w)>0]
    widths=sorted([max(a,key=dt),min(b,key=dt)]) if a and b else sorted(rows,key=lambda w:abs(dt(w)))[:2]
    arms=[('fixed',180,4.),('timed',180,4.)]+[('fixed',w,rows[w]['r']) for w in widths]
    return [task(seed,*arms[(i+j)%4]) for i,seed in enumerate(TEST) for j in (0,1,3,2)]
def main(mode):
    assert not set(TEST)&set(DEV+P.SEEDS+A.SEEDS+A.DEV)
    deep.validate_source()
    P.ref=A.prep_ref(CROSS/'fem19',False)[.55]
    P.z=fem.testpoints(1600,.55,80957)
    assert not np.intersect1d(P.z,P.ref['test']).size
    o=P.options(task(DEV[0],'timed',180,4.))
    checks={'preflight':P.P.preflight(o),'fem':P.ref['sha']}
    paths=[Path(__file__).resolve()]+[m.__file__ for m in (A,P,P.P,fem,deep,f)]
    # Include both paths in warm-up, without evaluating test-seed solutions.
    for m in ('fixed','sfr'):
        v=P.P.solve(o,m,P.z,P.ref['test'])
        checks[m]=A.metrics(v,o,P.ref,m)
    if mode=='phase_dev':
        campaign(mode,paths,build_dev([240,320,400]),checks,P.runner)
        return
    inputs=[RESULTS/'phase_dev/manifest.json']
    if mode=='phase_extra':
        target,rows=choose(inputs)
        if max(t['seconds'] for t in rows.values())<=target:widths=[480,560]
        elif min(t['seconds'] for t in rows.values())>target:widths=[200,220]
        else:
            lo=max((t['seconds'],w) for w,t in rows.items() if t['seconds']<=target)
            hi=min((t['seconds'],w) for w,t in rows.items() if t['seconds']>target)
            wm=lo[1]+(hi[1]-lo[1])*(target-lo[0])/(hi[0]-lo[0])
            widths=[max(min(lo[1],hi[1])+10,min(max(lo[1],hi[1])-10,10*round(wm/10)))]
            assert widths[0] not in rows
        print('development',target,rows,'supplement',widths,flush=True)
        campaign(mode,paths,build_dev(widths),checks,P.runner)
        return
    assert mode=='phase_budget'
    extra=RESULTS/'phase_extra/manifest.json'
    if extra.exists():inputs.append(extra)
    target,rows=choose(inputs)
    plan=build_test(target,rows)
    checks.update(sfr_time=target,fixed=rows,manifests=[digest(v) for v in inputs])
    print('locked',target,rows,plan[:4],flush=True)
    campaign(mode,paths,plan,checks,P.runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
