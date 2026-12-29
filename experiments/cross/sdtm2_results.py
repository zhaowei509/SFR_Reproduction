"""Export the SDTM two-dimensional records, with times expressed as t/T."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import native_results as io
import ac2_truth
import numpy as np

def ref(eq,n):
    assert eq=='ac2' and n==128**2
    return ac2_truth.truth().reshape(101,-1)

if __name__=='__main__':
    io.ref=ref
    action,name=sys.argv[1:3]
    part='--partial' in sys.argv
    if action=='export':
        obj=io.export(name,part)
        obj['ac2_exporter']=io.sha(Path(__file__))
        obj['coeffs']=io.sha(io.base/'ac2_modes.npy')
        obj['T']=10.
        io.send(obj)
    elif action=='accept':
        x=io.unpack(io.out/(name+('_part' if part else '')+'.z'))
        assert x['coeffs']==io.sha(io.out/'ac2_modes.npy') and x['ac2_exporter']==io.sha(Path(__file__))
        rows=io.accept(name,part)
        print(name,'complete',sum(r['status']=='completed' for r in rows),'/',len(rows))
    elif action=='snapshots':
        assert name.isidentifier()
        item=next(a for a in io.load(io.base/(name+'.json'))['cases'] if a['id']==sys.argv[3])
        row,u=io.read_case(io.base/name,item)
        ts=[0,20,40,60,80,100]
        # Include full precision cross sections and the error field to plotting precision.
        delta=u.reshape(101,128,128)-ac2_truth.truth()
        import io as mem
        z=mem.BytesIO()
        np.savez_compressed(z,id=item['id'],sha=row['raw_sha'],steps=ts,error=delta[ts].astype('float32'),
                            sections=u.reshape(101,128,128)[ts,:,95])
        sys.stdout.buffer.write(z.getvalue())
    else:raise ValueError(action)
