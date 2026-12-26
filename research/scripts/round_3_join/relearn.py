"""Learn the loose way again on a raised brain, keeping every sentence it tried."""
import sys,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from neurogenesis.mind.benchmark import get_mind,JOINED
from neurogenesis.mind import readings as R
from neurogenesis.mind.lessons import HOW,WHY,MAKE
from neurogenesis.world.sensory_world import CORE_CONCEPTS
from neurogenesis.conversation.events import OTHER
sys.path.insert(0,'/tmp/w')
from collect import so
OPP={a:b for x,y in (("hot","cold"),("soft","hard"),("smooth","rough"),("wet","dry"),("loud","quiet")) for a,b in((x,y),(y,x))}
def go(seed):
    t0=time.time(); m=get_mind(seed,JOINED,Path('/tmp/joined')); old=m.gist; m.gist=None
    for c in (m.listener.wants,m.switch.calls):
        try: del c.ROOMY
        except AttributeError: pass
    log=[]
    def tr(mind,gist,tried,n,rng,other):
        keep=frozenset({*mind._deeds(),"it"}); mine=np.random.default_rng(seed)
        for i in rng.integers(len(tried),size=n):
            wants,words=tried[int(i)]
            words=gist.ear.plain(words if rng.random()<0.4 else R._garbled(gist,words,other,keep))
            if not any(w.isalnum() for w in words): continue
            wants,around=gist.imagined(wants,words); mind.start_over()
            for _ in range(R.TRIES):
                mind.scene=[str(x) for x in rng.choice(CORE_CONCEPTS,2,replace=False)]
                if around and mind._names_something(words): mind.scene[int(rng.integers(2))]=mind._thing_in(words)
                if around is None or mind._around(words)==around: break
            mind.last=mind.scene[-1]
            wants=mind._as_things_are(wants,words)
            f,s,case=mind._both_readings(words)
            old_=[f.wants,f.lead,s.wants,s.lead,list(case),bool(mind._is_plain(f.wants,s.wants,words)),s.instead]
            if not mind._same(f.wants,s.wants) and not old_[5]: gist.trust.note(case,mind._same(f.wants,wants),mind._same(s.wants,wants))
            # now with things as somebody would say it of
            th,q=mind._thing_in(words),next(iter(mind._qualities(words)),None)
            is_=so(mind,words)
            if is_ is not None and wants in(WHY,HOW,MAKE,'tell') and mine.random()>gist.ODD:
                need=wants==WHY
                if (is_>0)!=need: mind.changed[th]=[q if need else OPP.get(q,q)]; is_=so(mind,words)
            keeph=gist.hunch; res={}
            for name,bad in(('hw',set() if is_ is None else {WHY} if is_<=0 else {HOW}),('none',set())):
                gist.hunch=lambda w,p,a: keeph(w,p-bad,a)
                f2,s2,c2=mind._both_readings(words); res[name]=[f2.wants,f2.lead,s2.wants,s2.lead,list(c2),bool(mind._is_plain(f2.wants,s2.wants,words)),s2.instead]
            del gist.hunch
            log.append([wants,' '.join(words),is_,old_,res])
        mind.start_over()
    R._try=tr
    R.learn_gist(m,seed)
    same=sorted(map(str,old.trust.tally.items()))==sorted(map(str,m.gist.trust.tally.items()))
    json.dump(log,open(f'/tmp/w/tried{seed}.json','w')); return seed,round(time.time()-t0),same,len(log)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:
        for r in p.map(go,(1,2,3,4)): print(r,flush=True)
