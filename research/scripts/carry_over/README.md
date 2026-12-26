# Carry over

These scripts are historical records. Some rely on old code, local files or untrusted input. For supported commands, see the [research index](../../README.md).

## `what_carries_over_today.py`

```python
"""What is taught in one skill: does another one have it? Practice seeds only."""
import sys,copy,json,time
from pathlib import Path
import numpy as np
from neurogenesis.mind.mind import Mind
from neurogenesis.mind.benchmark import workshop
from neurogenesis.brain.tool_use import NotUnderstood
from neurogenesis.brain.acting import Actor
from neurogenesis.transformer.tool_talk_benchmark import a_scene
from neurogenesis.training.tool_practice import bench_with
from neurogenesis.transformer.trying_benchmark import real_state,has
from neurogenesis.world.events import EVENTS,happen_in_turn
from neurogenesis.world.home_world import HomeWorld,Goal,has_qualities
from neurogenesis.world.sensory_world import CORE_CONCEPTS,EmbodiedWorld
from neurogenesis.world.workbench import TOOLS,Workbench
s=int(sys.argv[1]); base=Mind.load(Path('/tmp/brains/minds')/f'{s}-all.npz',home=HomeWorld.large(s).copy(s+7),workshop=workshop(s))
out={}; log=[]
QS=("hot","cold","hard","wet","loud","quiet","soft"); INV=dict(zip(QS,("plomy","tarvy","kibbish","zumpy","drofty","melky","fendy")))
taught=copy.deepcopy(base)
for q,w in INV.items(): log.append(taught.say(f"{w} means {q} .").text)
taught.start_over()
rng=np.random.default_rng(s+5)
def score(mind,word):
    r={}
    # talk: yes/no
    ok=[]
    for q in QS:
        for c in rng.choice(CORE_CONCEPTS,6,replace=False):
            t=has(real_state(c),q)
            if t is None: continue
            mind.start_over(); mind.say(f"i see a {c} ."); a=mind.say(f"is it {word(q)} ?").text
            ok.append(a.split()[:1]==["yes" if t else "no"])
    r['talk']=np.mean(ok)
    ok=[]
    for q in ("hot","cold","hard","wet"):
        n=0
        for c in rng.permutation(CORE_CONCEPTS):
            st=real_state(c)
            if has(st,q) is not False or not any(has(happen_in_turn(st,[e]),q) for e in EVENTS): continue
            mind.start_over(); mind.say(f"i see a {c} ."); a=mind.say(f"how do i make it {word(q)} ?").text
            steps=[w for w in a.split() if w in EVENTS]; ok.append(0<len(steps)<=2 and has(happen_in_turn(st,steps),q) is True); n+=1
            if n==6: break
    r['plan']=np.mean(ok)
    ok=[]
    for q in QS:
        for k in range(4):
            sense={'loud':'listen','quiet':'listen','sweet':'taste'}.get(q,'touch')
            g=Goal(sense,() if q in('hot','cold') else (q,),q if q in('hot','cold') else None)
            home=HomeWorld.large(s).copy(900+k); home.new_day(g); mind.start_over(); mind.actor.move_to(home)
            a=mind.say(f"i want something {word(q)} .").text
            ok.append(a.startswith('here is') and home.held is not None and has_qualities(home.things[home.held],g) and (g.temperature is None or (home.temperature[home.held]>=.66 if q=='hot' else home.temperature[home.held]<=.31)))
    r['fetch']=np.mean(ok)
    return r
def compare(mind,word):
    ok=[]; W=EmbodiedWorld(seed=s); B=Workbench(s)
    for q,(sense,i,d) in {"hot":("touch",0,1),"cold":("touch",0,-1),"loud":("sound",0,1),"quiet":("sound",0,-1),"hard":("touch",1,1),"soft":("touch",1,-1)}.items():
        for _ in range(8):
            things,sensed=a_scene(W,rng,"clear",[None,None],CORE_CONCEPTS)
            real=[t.really(sense,i) for t in things]
            if abs(real[0]-real[1])<.1: continue
            mind.meet([sensed[0],sensed[1]],bench_with(B,TOOLS,things,rng))
            a=mind.say(f"which one is {word(q)} ?").text; ok.append(("first","second")[int(d*(real[1]-real[0])>0)] in a)
    return np.mean(ok)
out['known words']=score(copy.deepcopy(base),lambda q:q); out['new words, taught in talk']=score(copy.deepcopy(taught),INV.get); out['new words, never taught']=score(copy.deepcopy(base),INV.get)
COMP={"hot":"hotter","cold":"colder","loud":"louder","quiet":"quieter","hard":"harder","soft":"softer"}
out['known words']['compare']=compare(copy.deepcopy(base),COMP.get)
out['new words, taught in talk']['compare']=compare(copy.deepcopy(taught),lambda q:"more "+INV[q])
out['known quality word, compared as "more hot"']={'compare':compare(copy.deepcopy(base),lambda q:"more "+q)}
# lived in the home only: does talk know how to heat? and the other way: tools->talk
act=copy.deepcopy(base); act.model.consequences=None; act.start_over()
act.say("i see a apple ."); out['home only']={"how do i make it hot":act.say("how do i make it hot ?").text}
act=copy.deepcopy(base); act.start_over(); out['asks about home']={q:act.say(q).text for q in ("where is the stove ?","how do you make things hot at home ?","is the cupboard locked ?","what opens the cupboard ?")}
json.dump(dict(out=out,log=log),open(f'/tmp/scratch/p{s}.json','w'),default=float,indent=1); print(json.dumps(dict(out=out,log=log),default=float,indent=1))
```
