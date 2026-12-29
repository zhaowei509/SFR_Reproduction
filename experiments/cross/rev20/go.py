"""Entry point from cross/ with python -IB -u rev20/go.py PROGRAM MODE."""
import os,sys,runpy,traceback,time
from pathlib import Path
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home))
program=sys.argv.pop(1)
assert program.isidentifier() and program!='go'
sys.argv[0]=str(home/(program+'.py'))
out=home/'logs'
out.mkdir(exist_ok=True)
class Log:
    def __init__(self,f):self.f=f
    def write(self,s):
        self.f.write(s);self.f.flush()
        try:sys.__stdout__.write(s)
        except (BrokenPipeError,OSError):pass
        return len(s)
    def flush(self):
        self.f.flush()
        try:sys.__stdout__.flush()
        except (BrokenPipeError,OSError):pass
with (out/(program+'_'+sys.argv[1]+'.log')).open('a',encoding='utf-8') as log:
    orig=sys.stdout
    sys.stdout=Log(log)
    try:
        print('start',time.time(),os.getpid(),sys.argv,flush=True)
        runpy.run_path(sys.argv[0],run_name='__main__')
        print('finished',time.time())
    except BaseException:
        traceback.print_exc(file=log)
        raise
    finally:sys.stdout=orig
