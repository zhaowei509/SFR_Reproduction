"""Four matched configurations per new seed. No solver changes; no test-dependent choices."""
from study import *
from statistics import geometric_mean as gm
def main(key):
    if key=='helix_initial':
        import helix as P
        batch='helix_scales'
        seeds=range(872321,872326)
        config=(1,2)
    elif key=='junction_initial':
        import junction as P
        batch='junction_scale'
        seeds=range(872421,872426)
        config=(.3,1.2)
    else:raise ValueError(key)
    old=P.previous(batch)
    assert len(old)==2*len(P.SCALES) and all(x['status']=='completed' for x in old)
    init=lambda r:gm(a['initial'] for a in old if a['task']['r']==r)
    r0=min(P.SCALES,key=init)
    r=P.select()
    assert (r0,r)==config
    n=P.resolution(r)
    methods=[(r0,'fixed'),(r0,'sfr'),(r,'fixed'),(r,'sfr')]
    tests=P.tests()
    tests.update(scales={'initial':r0,'full':r},basis='same base draws',source_batch=batch,
                 original_sha=digest(RESULTS/batch/'manifest.json'))
    files=[__file__,P.__file__,P.F.__file__,HOME/'dynamic_protocol.md']
    if key=='junction_initial':
        P.truth,tests['reference']=P.J.checked(P.PARAM['test'])
        files.append(P.J.__file__)
    plan=[P.task(seed,n,*methods[(i+j)%4]) for i,seed in enumerate(seeds) for j in (0,1,3,2)]
    print('locked',key,'r0',r0,'r*',r,'N',n,flush=True)
    campaign(key,files,plan,tests,P.runner)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
