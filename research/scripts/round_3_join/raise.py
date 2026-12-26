import sys,time,shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from neurogenesis.mind.benchmark import get_mind,JOINED
from neurogenesis.mind.readings import learn_gist
def go(seed):
    t=time.time(); m=get_mind(seed,JOINED,Path('/tmp/joined')); m.gist=None
    for c in (m.listener.wants,m.switch.calls):
        try: del c.ROOMY
        except AttributeError: pass
    learn_gist(m,seed); m.save(Path(f'/tmp/joined2/minds/{seed}-{JOINED}.npz')); return seed,round(time.time()-t)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:
        for r in p.map(go,map(int,sys.argv[1:])): print(r,flush=True)
