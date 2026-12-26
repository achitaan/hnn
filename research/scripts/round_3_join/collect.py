"""What each way of listening makes of every practice sentence, for trying rules on paper."""
import sys,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from neurogenesis.mind.benchmark import get_mind,JOINED,Examiner
from neurogenesis.conversation.benchmark import make_up,WORDINGS
from neurogenesis.mind import held_out_wordings as H, free_talk_benchmark as FB
from neurogenesis.mind.gist import Hunch
from neurogenesis.mind.lessons import HOW,WHY,MAKE,WISH
from neurogenesis.conversation.conversation import NEW
from neurogenesis.language.instructions import NOTHING,TAKE
SM={'scene':'add','describe':'describe','yes or no':'confirm','unknown word':'confirm','which one':'identify','new word used':'identify','same question, other thing':'same','thing arrives':'add','thing leaves':'remove','thing changes':'tell','word explained':'define','new thing described':'define','ask about new thing':'confirm'}
FR={'ask':'confirm','ask in other words':'confirm','describe':'describe','which':'identify','tell':'tell','gone':'remove','new':'add','how':'how','why':'why','make':'make','wish':'wish','wish for a thing':'wish','nothing':'nothing'}
def so(m,words):
    q=next(iter(m._qualities(words)),None); t=m._thing_in(words)
    if q is None or t is None or m.name(t) not in m._nouns: return None
    s=m._now(t)
    return None if s is None else float(m._fit(t,q)(s))
def look(m,text):
    from neurogenesis.mind.gist import words_of
    words=m.listener.plain(words_of(text))
    skip=m.puzzle is not None or bool(m.unknown) or m.newcomer is not None
    if skip: return None
    if m._is_about_events(words) or m._asks_for_what_was_said(words) or m._asks_who_did(words): return ['elsewhere']
    f,s,case=m._both_readings(words)
    o=so(m,words)
    keep=m.gist.hunch
    def h(w,p,a):
        bad=set() if o is None else {WHY} if o<=0 else {HOW,MAKE}
        return keep(w,p-bad,a)
    m.gist.hunch=h
    try: f2,s2,case2=m._both_readings(words)
    finally: del m.gist.hunch
    return [f.wants,f.lead,s.wants,s.lead,list(case),list(m.gist.trust.of(case)),bool(m._is_plain(f.wants,s.wants,words)),o,s2.wants,s2.lead,list(case2),list(m.gist.trust.of(case2)),bool(m._is_plain(f2.wants,s2.wants,words)),words[-1],s.instead,s2.instead,f.instead]
def job(a):
    seed,part=a; t0=time.time(); m=get_mind(seed,JOINED,Path('/tmp/joined')); out=[]; g=m.gist
    import copy
    if part.startswith('small'):
        w,r=WORDINGS[part[6:]]
        for k in range(20):
            c=copy.deepcopy(m); c._choose=lambda words: None
            for t in make_up(1000*seed+k+500_000,w,r):
                l=look(c,t.text); rep=c.say(t.text).text
                if t.answer and rep.startswith('what does'): c.say(t.answer)
                out.append([part,t.kind,SM[t.kind],t.text,l])
    elif part.startswith('plans'):
        m._choose=lambda words: None
        e=Examiner(m,seed,False); e.words=getattr(H,part[6:]); on=e.note
        def note(kind,exp,s,right):
            if kind in('how','make','why','happen') : out.append([part,kind,kind,s,look(m,s)])
            return on(kind,exp,s,right)
        e.note=note
        for _ in range(30): e.plans()
        for _ in range(24): e.events(False)
    else:
        wd,ins=FB.SETS[part[5:]]
        for kind,text,begin,ok,means in FB.Scenes(seed,wd).items('valid_seen',1,12):
            def one():
                begin(m); return look(m,text)
            k=kind.removeprefix('real ').removeprefix('instructions: '); tr=FR.get(k,k.removeprefix('do: '))
            out.append([part,kind,tr,text,FB.aside(one)])
    return seed,part,time.time()-t0,out
if __name__=='__main__':
    parts=['free dev','free final','small final','small third','plans SEVENTH','plans SIXTH']
    with ProcessPoolExecutor(4) as p: R=list(p.map(job,[(s,x) for x in parts for s in (1,2,3,4)]))
    json.dump(R,open('/tmp/w/cases.json','w')); print([(r[0],r[1],round(r[2]),len(r[3])) for r in R])
