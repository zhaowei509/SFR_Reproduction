"""Spacing-only follow-up to the advection decomposition, using identical QR and inputs."""
from study import *
import advqr20 as A
import modes20 as F
def main(key):
    assert key=='gap'
    out,raw=folder(key)
    src=read(RESULTS/'advection_qr/manifest.json')
    assert src['status']=='complete' and src['tests']['rcond']==0.0
    original=A.S.configure
    def configure(*a,**kw):
        cfg=original(*a,**kw)
        cfg.set('optim.linear_solver.rcond',0.)
        return cfg
    A.S.configure=configure
    params=A.params
    def updated(t):
        p=params(t)
        # The preflight uses its own short settings.
        if 'gap' in t:p['gap']=t['gap']
        return p
    A.params=updated
    checks=A.smoke(raw)
    checks.update(rcond=0.,source=digest(RESULTS/'advection_qr/manifest.json'))
    def run(t,raw):
        # Save the summary and modal data to this follow-up directory.
        old=A.RESULTS
        class Redirect:
            def __truediv__(self,name):return out if name=='advection_qr' else old/name
        A.RESULTS=Redirect()
        try:r=A.runner(t,raw)
        finally:A.RESULTS=old
        ref=read(old/'advection_qr'/f"a{t['seed']}_8000_base.json")
        a,b=[dict(q['config']) for q in (ref,r)]
        assert {k for k in a if a[k]!=b[k]}=={'id','gap'}
        assert ref['initial_u']==r['initial_u'] and ref['events'][0]==r['events'][0]
        return r
    plan=[dict(A.config(s,8000,'base'),id=f'g{s}_m{m}',gap=m)
          for i,s in enumerate(A.SEEDS) for m in ((10,1) if i%2==0 else (1,10))]
    campaign(key,[m.__file__ for m in (A,A.D,A.S,A.O,F)]+[Path(__file__).resolve()],plan,checks,run)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
