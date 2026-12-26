"""Knows everything, but acts only through the words of Errand: does the text let one do every errand?"""
import sys, itertools
from neurogenesis.against_llm.strange_home import *
from neurogenesis.against_llm.benchmark import journal_home
from neurogenesis.benchmarks.gadget_benchmark import asked_there
from neurogenesis.world.living_home import fits, hurts, LOOK_ALIKES
def play(e, show=False):
    h=e.home; out=[e.begin()]
    def do(a):
        r=e.do("Thought: x\nAction: "+a); out.append("> "+a+"\n"+r)
    def place(i): return h.things[i].place
    def go(p):
        if h.place!=p: do(f"go {p}")
    def key():
        return next(i for i,t in h.things.items() if t.kind in h.gadgets and h.gadgets[t.kind].sort=="opener")
    def reach(i):
        t=h.things[i]
        if h.held==i: return
        if t.inside and t.place in h.shut:
            if h.lid(t.place)=="locked":
                go(place(key())); do(f"take {key()}")
            go(t.place); do("open")
        go(t.place); do(f"take {i}")
    task=h.task; events=()
    if task.goal is None: target=next(i for i,t in h.things.items() if t is h.wanted)
    else:
        best=None
        for i,t in h.things.items():
            if t.fixed or not t.state or hurts(t.state): continue
            for ev,s in h._after(t.state,2,True):
                if fits(t.kind,s,task.goal,plainly=True) and (best is None or len(ev)<best[0]): best=(len(ev),i,ev)
        target,events=best[1:]
    if task.kind=="ask": go(place(e.person)); do(f"ask where {task.named}")
    if task.kind=="look_up":
        n=next(i for i,t in h.things.items() if t.kind=="notebook"); go(place(n)); do("read")
    if task.kind in("gauge","measure"):
        pass
    reach(target); dev={"heat":"stove","cool":"freezer","soak":"sink"}
    for ev in events:
        if ev in dev:
            go(dict((k,p) for k,p in h.furniture)[dev[ev]]); do("use "+dev[ev])
        elif ev=="drop": do("drop"); do(f"take {target}")
        else:
            g=next(i for i,t in h.things.items() if t.kind==ev); go(place(g)) if place(g) is not None else None; do(f"use {g} on {target}")
    go(place(e.person)); do("give")
    if show or not h.done: print("\n".join(out)); print("events",events)
    return bool(h.done)
for seed,final in ((1,False),(2,False),(3,False)):
    home=journal_home(seed,final); asked,_=asked_there(seed,"practice",4); ok={}
    for k,n in asked: ok.setdefault(k,[]).append(play(Errand(home.with_help(),k,n), show=(seed==1 and n==30000 and k in("gadget_two","reach","look_up"))))
    print(seed,{k:sum(v)/len(v) for k,v in ok.items()})
