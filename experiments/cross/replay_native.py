"""Reproduce one of the source SDTM runs, or check the saved errors without a GPU."""
from pathlib import Path
import argparse,hashlib,sys,os,json,math,zlib
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import native_results as R

def archived(name):
    assert name.isidentifier()
    return R.unpack(R.out/(name+'.z'))

def check_archive():
    import numpy as np
    studies=sorted(p.stem for p in R.out.glob('*.z')if (here/(p.stem+'.json')).is_file())
    result={}
    for s in studies:
        obj=archived(s)
        rows=R.accept(s,False,False)
        if 'ac2_exporter' in obj:
            assert obj['ac2_exporter']==R.sha(here/'sdtm2_results.py')
            assert obj['coeffs']==R.sha(R.out/'ac2_modes.npy')
        if 'extra_exporter' in obj:
            import extra_results
            extra_results.accept(s,False,False)
        result[s]={'size':len(rows),'completed':sum(r['status']=='completed'for r in rows)}
        for p,norm in obj['norm'].items():
            if p=='ac2':
                import ac2_truth
                u=ac2_truth.truth().reshape(101,-1)
            elif p.startswith('move'):
                from shifted import shifted
                u=shifted(p,4096)
                assert obj['moving_exporter']==R.sha(here/'moving_results.py')
            elif p=='hj' or p.startswith('front'):
                from extra_truth import fields
                u,g=fields(p,4096)
                np.testing.assert_allclose(np.linalg.norm(g,axis=1),obj['dx_norm'][p],rtol=1.e-13)
            else:u=R.ref(p,4096)
            np.testing.assert_allclose(np.linalg.norm(u,axis=1),norm,rtol=1.e-13)
    for pkt in sorted(R.out.glob('*_part.z')):
        study=pkt.stem[:-5]
        if (R.out/(study+'.z')).exists():continue
        archive=R.unpack(pkt)
        if archive['job']['status']!='interrupted':continue
        entries=R.accept(study,True,False)
        if archive.get('moving_exporter'):
            assert archive['moving_exporter']==R.sha(here/'moving_results.py')
            from shifted import shifted
            for key,norm in archive['norm'].items():
                np.testing.assert_allclose(np.linalg.norm(shifted(key,4096),axis=1),norm,rtol=1.e-13)
        print(study,'interrupted after',len(entries),'records')
    print(json.dumps(result,indent=2))
    return result

def run_cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true',help='check the plan and reduced data without torch')
    parser.add_argument('--check',action='store_true',help='run the short SDTM integration tests')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    parser.add_argument('--study',help='study name as in its JSON file')
    parser.add_argument('--case',help='case ID from that plan')
    parser.add_argument('--out',type=Path,default=Path('replay'))
    parser.add_argument('--limit',type=float,default=2400.,help='seconds per trajectory')
    args=parser.parse_args()
    dest=args.out.resolve()
    if args.verify:check_archive()
    if not (args.check or args.case):
        if not args.verify:parser.print_help()
        return
    assert (here.parent/'SDTM-master').is_dir(),'Run prepare.py with --upstream PATH, then work in the prepared directory.'
    import sdtm_run as D
    from sdtm_check import check
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        source=D.P.verify_solver()
        print('SDTM runtime fingerprint',source)
        if args.check:
            print(json.dumps(check(args.device),indent=1))
            if not args.case:
                import residual_omp
                print(json.dumps(residual_omp.check(args.device),indent=1))
                import moving_run,extra_run,sdtm_check,sdtm_omp
                import sdtm2_run as plane
                # The bindings replace only process-local callbacks. Restore between tests.
                hooks=((D,('setup','Record','run','parameters','score')),
                       (sdtm_check,('check',)),(sdtm_omp,('operator_jet','rhs')))
                saved=[(obj,k,getattr(obj,k))for obj,fields in hooks for k in fields]
                for module in (moving_run,plane,extra_run):
                    try:
                        module.bind()
                        print(module.__name__,json.dumps(module.check(args.device),indent=1))
                    finally:
                        for obj,k,f in saved:setattr(obj,k,f)
                return
        assert args.study and args.study.isidentifier()
        study=args.study
        spec=R.load(here/(study+'.json'))
        for file,digest in spec['source'].items():assert R.sha(here/file)==digest
        (item,)=[case for case in spec['cases']if case['id']==args.case]
        if item['config']['problem']=='ac2':
            import sdtm2_run as plane
            plane.bind()
        elif 'extra_run.py' in spec['source']:
            import extra_run
            extra_run.bind()
        elif 'moving_run.py' in spec['source']:
            import moving_run
            moving_run.bind()
        if 'inspect_sampling.py' in spec['source']:
            import inspect_sampling
            inspect_sampling.bind()
        if item['config'].get('backend','').startswith('trigger'):
            import trigger_omp
            trigger_omp.bind()
        elif item['config'].get('backend','').startswith('relative'):
            import residual_omp
            residual_omp.bind()
        config=D.parameters(item['id'],**item['config'])
        which=dest/study/item['id']
        which.mkdir(exist_ok=False,parents=True)
        result=D.run(which,config,device=args.device,limit=args.limit)
        D.save(which/(item['id']+'.json'),result)
        if (R.out/(study+'.z')).is_file():
            obj=archived(study)
            assert D.P.archive_manifest()==obj['job']['sdtm']
            prev=next(r for r in obj['rows'] if r['id']==args.case)
            assert config==prev['config']
            obs=result.get('metrics',{})
            report={'runtime_fingerprint':source,'archived_manifest':obj['job']['sdtm'],
                'same_raw_sha':prev['raw_sha']==result['raw_sha'],'device':args.device,'reference_device':spec['device'],
                'recorded':[prev['status'],prev.get('est'),prev['updates'],prev['wall']],
                'replayed':[result['status'],obs.get('est'),result['updates'],result['wall']]}
            if 'err' in prev and 'errors' in obs:
                curve=np.asarray(prev['err'])/np.asarray(obj['norm'][config['problem']])
                report['largest_error_curve_change']=float(np.max(np.abs(curve-obs['errors'])))
            D.save(which/'comparison.json',report)
            print(json.dumps(report,indent=2))
        else:print(result['status'],result.get('metrics',{}).get('est'))
        print(which)
if __name__=='__main__':run_cli()
