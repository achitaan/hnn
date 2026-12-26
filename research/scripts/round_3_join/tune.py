"""python tune.py NAME [policy]  -> marks on practice brains. Policies patch Readings."""
import sys,json,copy,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from neurogenesis.mind.benchmark import get_mind,JOINED,Examiner,talker
from neurogenesis.conversation.benchmark import make_up,hold,WORDINGS
from neurogenesis.mind import held_out_wordings as H, free_talk_benchmark as FB, free_talk as FT
from neurogenesis.mind.readings import Readings
sys.path.insert(0,'/tmp/w')
def job(a):
    seed,part,policy=a
    import policies
    m=get_mind(seed,JOINED,Path(__import__('os').environ.get('B','/tmp/joined')))
    if policy=='off': m.gist=None
    elif policy!='now': getattr(policies,policy)(m)
    seen=[]
    if m.gist is not None:
        old=type(m)._choose; 
        def ch(self,words):
            r=old(self,words); seen.append((' '.join(words),r)); return r
        type(m)._choose=ch
        ob=type(m)._both_readings
        def both(self,words):
            r=ob(self,words); 
            seen.append((r[0].wants,round(r[0].lead,2),r[1].wants,round(r[1].lead,2),r[2],[round(x,2) for x in self.gist.trust.of(r[2])])); return r
        type(m)._both_readings=both
    out=[]
    if part.startswith('small'):
        w,r=WORDINGS[part[6:]]
        for k in range(20):
            say=talker(m)()
            turns=make_up(1000*seed+k+500_000,w,r)
            for i,t in enumerate(turns):
                seen.clear(); log=[]; hold(say,[t],log); out.append(['small:'+log[0][0],bool(log[0][1]),log[0][2],log[0][3],list(seen),k])
    elif part.startswith('plans'):
        e=Examiner(m,seed,False); e.words=getattr(H,part[6:])
        on=e.note
        def note(kind,exp,s,right):
            seen.clear(); r=on(kind,exp,s,right); out.append(['skill:'+kind,bool(e.log[-1][1]),s,r,list(seen),0]); return r
        e.note=note
        for _ in range(40): e.plans()
        for _ in range(24): e.events(False)
    else:
        wd,ins=FB.SETS[part[5:]]
        items=FB.Scenes(seed,wd).items(ins if part=='free dev' else 'valid_seen',1,15)
        out=[['free:'+r['kind'],r['mark']=='right',r['text'],r['said'],r['took it for'],r['mark'],r['in the end']] for r in FB.examine(m,items)]
    return a,out
PARTS=['small final','small third','plans SEVENTH','plans SIXTH','free dev','free final']
if __name__=='__main__':
    n=sys.argv[1]; pol=sys.argv[2]; parts=sys.argv[3].split(',') if len(sys.argv)>3 else PARTS; seeds=(1,2,3,4)
    t=time.time()
    with ProcessPoolExecutor(4) as p: R=list(p.map(job,[(s,x,pol) for x in parts for s in seeds]))
    json.dump(R,open(f'/tmp/w/{n}.json','w'),default=str); print('took',round(time.time()-t))
