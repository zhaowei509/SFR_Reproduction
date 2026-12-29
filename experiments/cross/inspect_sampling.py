"""Diagnose a failed fixed-budget SDTM trajectory. No replacement sampling law."""
from pathlib import Path
import sys, math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sdtm_run as D
from sdtm_run import torch,P,threadpool_limits

def mass(scores):
    weights=torch.nan_to_num(scores.detach().abs().reshape(-1).float(),nan=0.,posinf=0.,neginf=0.)
    return float(weights.sum())

def bind():
    original=D.setup
    def setup(p,*args,**kw):
        tr=original(p,*args,**kw)
        if p['arm']!='omp':return tr
        ev=tr.feature_evolver
        assert ev.parent_temperature==1
        sample=ev._mixed_evolve_hidden_layer
        def observe(hidden_layer,elite_indices,elite_scores,current_loss=None):
            total=mass(elite_scores)
            if not math.isfinite(total):
                peak=float(tr.value.detach().abs().max())
                high=float(elite_scores.abs().max())
                whole=float(elite_scores.abs().double().sum())
                raise P.NumericalFailure(f'normalizer fp32 {total}, fp64 {whole:.9g}, max score {high:.9g}, '
                    f'peak solution {peak:.9g}, mse {current_loss}, step {tr.t}')
            return sample(hidden_layer,elite_indices,elite_scores,current_loss=current_loss)
        ev._mixed_evolve_hidden_layer=observe
        return tr
    D.setup=setup

def check(device='cpu'):
    assert math.isinf(mass(torch.full((100,),1.e37,dtype=torch.float64,device=device)))
    assert mass(torch.arange(4,dtype=torch.float64,device=device))==6
    p=D.parameters('examine',n=513,width=70,net='ms',tau=0.,gap=3,K=30)
    d=D.here/'short_mass';d.mkdir(exist_ok=True)
    _,raw,_=D.run(d,p,device,steps=6)
    bind()
    _,new,_=D.run(d,p,device,steps=6)
    for key in ('u','states','loss'):D.np.testing.assert_array_equal(raw[key],new[key])
    print('unchanged when the normalizing sum is finite')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        if sys.argv[1]=='check':check(sys.argv[2])
        else:
            bind()
            D.main(sys.argv[1])
