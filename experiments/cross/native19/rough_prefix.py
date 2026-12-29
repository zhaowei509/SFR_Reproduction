"""C time-quadrature check. Replay exactly the first 100 steps of each locked run.
Require bitwise matches to the stored fields at all available checkpoints.
This is a quadrature diagnostic, not extra evidence from independent trajectories.
"""
from pathlib import Path
import sys,os,math,gc,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import studies as T
from studies import BASE,D,torch,threadpool_limits,np,READ,O
def main():
    root=BASE/'rough19dense';exp=root/'export'
    exp.mkdir(exist_ok=True,parents=True)
    origin=BASE/'rough19test';src=origin/'export'/'manifest.json'
    man=READ(src);ref,sha=T.ref_rough()
    assert READ(src.parent/'finished.json')['sha']==D.sha(src)
    assert man['source']==T.source() and man['status']=='complete' and man['ref']==sha
    trace=T.instrument(ref);O.bind()
    path=exp/'manifest.json'
    plan=dict(parent=D.sha(src),driver=D.sha(Path(__file__)),count=len(man['rows']))
    if path.exists():
        packet=READ(path)
        assert all(packet[k]==v for k,v in plan.items())
    else:
        packet=dict(**plan,status='running',rows=[])
        D.save(path,packet)
    for original in man['rows'][len(packet['rows']):]:
        if (BASE/'STOP').exists() or (root/'STOP').exists():raise InterruptedError()
        p=original['config'];name=p['id']
        file=origin/(name+'.npz')
        assert original['status']=='completed' and D.sha(file)==original['raw_sha']
        row,rec,tr=D.run(root,p,'cuda',steps=100)
        assert trace['index']==[0,1,2,3] and row['step']==100 and row['initial']==original['initial']
        np.testing.assert_allclose(rec['states'][:,0],np.arange(101)*1.e-4,rtol=0.,atol=1.e-14)
        u=rec['u']
        with np.load(file) as g:
            assert np.array_equal(u[[0,100]],g['u'][:2])
        assert np.array_equal(u[:4],np.load(origin/(name+'_startup.npy')))
        f=exp/(name+'.npz')
        np.savez_compressed(f,u=u)
        packet['rows'].append(dict(id=name,sha=D.sha(f),updates=row['updates']))
        D.save(path,packet)
        print(name,'verified',flush=True)
        del tr,rec,u
        gc.collect();torch.cuda.empty_cache()
    packet['status']='complete';D.save(path,packet)
if __name__=='__main__':
    lock=BASE/'in_progress.lock'
    with lock.open('x') as fp:fp.write(str(os.getpid())+' rough19dense')
    try:
        with threadpool_limits(limits=1):main()
    finally:lock.unlink()
