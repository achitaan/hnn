# Round 3 join

These scripts are historical records. Some rely on old code, local files or untrusted input. For supported commands, see the [research index](../../README.md).

## `build2.py`

```python
import json,os,sys; sys.path.insert(0,'/home/user/hnn')
from neurogenesis.shared.scoring import paired
L=lambda p:json.load(open(p)); S=list(range(1001,1009)); R={}; G='/tmp/g/'
def row(part,k,a,b=None,name='main'):
    r={'now':a}
    if b is not None: r[name]=b; r['difference']=paired(a,b)._asdict()
    R.setdefault(part,{})[k]=r
seed=lambda d:{r['seed']:r for r in d}
a,b=seed(L(G+'talk2.json')['per_seed']),seed(L(G+'talkmain2.json')['per_seed'])
for sec in b[1001]:
    if sec=='seed' or sec not in a[1001]: continue
    for k in b[1001][sec]:
        try: row('one talk, fresh sentences',f'{sec}: {k}',[a[s][sec][k] for s in S],[b[s][sec][k] for s in S])
        except (KeyError,TypeError): pass
a,b=L(G+'memory2.json')['per_seed'],L(G+'memorymain2.json')['per_seed']
for k in a['1001']['remembers']: row('memory, fresh sentences',k,[a[str(s)]['remembers'][k] for s in S],[b[str(s)]['remembers'][k] for s in S])
b=seed(L('/mnt/project-files/qwen-comparison/brain_language_final.json')['results'][0]['per_seed']); a=seed(L(G+'language.json')['results'][0]['per_seed'])
row('language test','overall',[a[s]['overall'] for s in S],[b[s]['overall'] for s in S])
for k in b[1001]['sections']: row('language test',k,[a[s]['sections'][k] for s in S],[b[s]['sections'][k] for s in S])
def rd(p): return {(r[0],r[1]):r[2] for r in map(json.loads,open(p))}
q,b=rd(G+'qwen.jsonl'),rd('/mnt/project-files/qwen-comparison/brain_final.jsonl'); m=lambda d:sum(sum(v)/len(v) for v in d.values())/len(d); T="Qwen's questions"
row(T,'which thing is meant',[m(q['which',s]) for s in S],[m(b['which',s]) for s in S])
for k in('every turn','flawless conversations'): row(T,'talk, '+k,[q['talk',s][k] for s in S],[b['talk',s][k] for s in S])
row(T,'never told, right',[q['untold',s]['correct_description'] for s in S],[b['untold',s]['correct_description'] for s in S])
if os.path.exists(G+'memory4.ok'):
    a,b=L(G+'memory4.json')['per_seed'],L('/tmp/f/memory2.json')['per_seed']
    for k in a['1001']['remembers']: row('memory, the sentences before',k,[a[str(s)]['remembers'][k] for s in S],[b[str(s)]['remembers'][k] for s in S],'before the mend')
if os.path.exists(G+'hearing.ok'):
    A,B=L(G+'hearing.json')['per_seed'],L('/tmp/f/hearing.json')['per_seed']
    for p in dict.fromkeys(r['part'] for r in A):
        a,b=({r['seed']:r['scores'] for r in X if r['part']==p} for X in(A,B))
        for w in a[1001]:
            v=a[1001][w]
            for k in (v if isinstance(v,dict) else ()):
                try: row('spoken to',f'{p}, {w}: {k}',[a[s][w][k] for s in S],[b[s][w][k] for s in S],'before the mend')
                except (KeyError,TypeError): pass
if os.path.exists(G+'old.ok'):
    a=seed(L(G+'old.json')); g={r['seed']:r['scores'] for r in L('/tmp/fin/results/gadgets_final_old_skills.json')['per_seed'] if r['life']=='resident'}
    for k in g[1001]:
        if not k.endswith(': n') and k in a[1001]['scores']: row('older skills after 20 days alone',k,[a[s]['scores'][k] for s in S],[g[s][k] for s in S])
out={'what':'the joined brain of round 3 (PRs 51 to 58) after its everyday listener was mended, against main at 339dc3f, 8 final brains. "Fresh" sentences were written before looking for the cause and used once; a few that the lessons had too were replaced unseen and everything fresh was scored again (these are the second scores).','seeds':S,'scores':R}
if os.path.exists(G+'stories.ok'): out['stories']=L(G+'stories.json').get('summary')
json.dump(out,open('results/round_3_mended_final.json','w'),indent=1)
c=lambda f,t:open('results/'+t,'w').write(open(G+f).read())
a,b=L(G+'free2.json'),L(G+'freeoff2.json'); json.dump({'with the everyday listener':a,'without it':b},open('results/round_3_mended_free_talk_final.json','w'),indent=1)
c('ledger.jsonl','language_test_final_uses.jsonl')
if os.path.exists(G+'photos.ok'): c('photos.json','round_3_mended_photos_final.json')
for p,x in R.items():
    print('==',p)
    for k,r in x.items():
        d=r.get('difference'); av=lambda v:100*sum(v)/len(v)
        if not d or k in('all','overall') or d['low']>0 or d['high']<0: print(f"{k:55s}{av(r['now']):6.1f}"+(f"  {100*d['mean']:+.1f} ({100*d['low']:+.1f} to {100*d['high']:+.1f})" if d else ''))
```

## `cmp.py`

```python
import json,sys
A,B=[{(s,p):r for (s,p,_),r in json.load(open(f'/tmp/w/{n}.json'))} for n in sys.argv[1:3]]
for k in A:
    if k[1].startswith('free')!=('free' in sys.argv): continue
    for a,b in zip(A[k],B[k]):
        if a[1] and not b[1] and a[2]==b[2]:
            d=[x for x in b[4] if len(x)==6][:1]; c=[x[1] for x in b[4] if len(x)==2][:1]
            print(k[0],a[0][6:],'|',a[2],'|',a[3],'|',b[3],'|',*[f"{x[0]}@{x[1]} {x[2]}@{x[3]} {x[5]}" for x in d],c)
```

## `collect.py`

```python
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
```

## `fin.py`

```python
import json,sys; sys.path.insert(0,'/tmp')
from cmpr import *
def cmp(a,b):
    B={r['seed']:r for r in json.load(open(b))['per_seed']}; A={r['seed']:r for r in json.load(open(a))['per_seed']}
    for s in B[1001]:
        if s!='seed':
            for k in B[1001][s]:
                if all(k in X[q][s] for X in(A,B) for q in B): show(s[10:]+': '+k,[A[q][s][k] for q in B],[B[q][s][k] for q in B])
if __name__=='__main__': cmp('/tmp/g/talk.json','/tmp/g/talkmain.json')
```

## `free.py`

```python
import json,sys; sys.path.insert(0,'/tmp')
from cmpr import *
A,B=[{r['seed']:r['scores'] for r in json.load(open(f'/tmp/g/{f}.json'))['per_seed']} for f in('free','freeoff')]
for k in A[1001]:
    for m in(('right','asks','wrong','in the end') if k[0]=='=' else('right',)): show(k+': '+m,[A[s][k][m] for s in A],[B[s][k][m] for s in A])
```

## `freeoff.py`

```python
import sys
from neurogenesis.mind import free_talk_benchmark as F
g=F.get_mind
def off(*a,**k):
    m=g(*a,**k); m.gist=None; return m
F.get_mind=off
if __name__=='__main__': F.main(sys.argv[1:])
```

## `miss.py`

```python
import json,sys
want=sys.argv[2].split(','); parts=sys.argv[3].split(',')
for (s,p,_),rows in json.load(open(f'/tmp/w/{sys.argv[1]}.json')):
    if p in parts:
        for r in rows:
            if not r[1] and any(r[0].endswith(w) for w in want):
                d=[x for x in r[4] if len(x)==6][:1]; c=[x[1] for x in r[4] if len(x)==2][:1]
                print(s,r[0][6:],'|',r[2],'|',r[3],'|',*[f"{x[0]}@{x[1]} {x[2]}@{x[3]} {'/'.join(x[4])} {x[5]}" for x in d],c)
```

## `p2.py`

```python
import sys; sys.path.insert(0,'/tmp/w')
from paper import *
for a,b in((.4,.7),(.35,.5),(.4,.5),(.3,.5),(.3,.4)):
    D=defaultdict(list); A=defaultdict(list)
    for s,p,_,items in R:
        for part,kind,tr,text,c in items:
            if c and len(c)>5:
                v=0 if (c[7] is not None and c[7]>0 and c[2]=='make') else 1
                w=pick(c,v,base(a,b)); k=kind if part[:4]=='plan' else part[:4]
                D[k].append(w!='ask' and good(tr,w,kind)); A[k].append(w=='ask')
    print(a,b,{k:(round(100*np.mean(D[k]),1),round(100*np.mean(A[k]),1)) for k in D})
print('small talk lost against as taught:')
for s,p,_,items in R:
    for part,kind,tr,text,c in items:
        if part[:4]=='smal' and c and len(c)>5:
            v=0 if (c[7] is not None and c[7]>0 and c[2]=='make') else 1
            w=pick(c,v,base(.3,.5)); a=w!='ask' and good(tr,w,kind); b=good(tr,c[0],kind)
            if a!=b: print('+' if a else '-',s,kind,'|',text,'|',f"{c[0]}@{c[1]:.2f} -> {w} (loose {c[8]}@{c[9]:.2f}) {[round(x,2) for x in c[11]]} so={c[7]}")
```

## `p3.py`

```python
import sys; sys.path.insert(0,'/tmp/w')
from paper import *
def v_of(c): return 0 if (c[7] is not None and c[7]>0 and c[2]=='make') else 1
DO={'heat','cool','soak','drop'}
T={}
class Tr:
    W=4.0
    def __init__(s): s.t={}
    def note(s,case,a,b):
        for n in range(len(case)+1):
            k=s.t.setdefault(tuple(case[:n]),[0,0,0]); k[0]+=a;k[1]+=b;k[2]+=1
    def of(s,case):
        a=b=.5
        for n in range(len(case)+1):
            x,y,z=s.t.get(tuple(case[:n]),(0,0,0)); a,b=(x+s.W*a)/(z+s.W),(y+s.W*b)/(z+s.W)
        return a,b
grp=lambda w:'do' if w in DO else w
TALK={'describe','confirm','identify','same','add','remove','tell','define'}
lev=lambda v,st:str(sum(v>=x for x in st))
def feats(t,tl,l,ll,case,mode):
    first=grp(t)
    rel=case[2]; fam=case[4]
    if mode=='old': return tuple(case)
    if mode=='kind': return (*case,)[:2]+(first,)+tuple(case[2:])
    if mode=='kind0': return (first,case[1],lev(tl,(.3,1,2,3)),case[0],rel,fam)
    if mode=='diff': return (first,case[1],lev(tl-ll,(-1,-.3,0,.3,1,2)),fam,rel)
    if mode=='diff1': return (lev(tl-ll,(-1,-.3,0,.3,1,2)),first,case[1],fam,rel)
    if mode=='diff2': return (lev(tl-ll,(-1,-.3,0,.3,1,2)),grp(l) if l not in TALK else 'talk','talk' if t in TALK else first,first,case[1],fam)
def make(mode,which='hw'):
    out={}
    for s in(1,2,3,4):
        tr=Tr()
        for wants,text,is_,old,res in json.load(open(f'/tmp/w/tried{s}.json')):
            t,tl,l,ll,case,plain,_=res[which] if which else old
            if not same(t,l) and not plain: tr.note(feats(t,tl,l,ll,case,mode),same(t,wants),same(l,wants))
        out[s]=tr
    return out
def run(name,mode,A,B,cap=99,which='hw',minf=0):
    tr=make(mode,which) if mode else None
    D=defaultdict(lambda:defaultdict(list)); ask=defaultdict(list)
    for s,p,_,items in R:
        for part,kind,truth,text,c in items:
            if not c or len(c)<5: continue
            v=v_of(c)
            t,tl=c[0],c[1]; l,ll,case,(ft,lt),plain=(c[2],c[3],c[4],c[5],c[6]) if v==0 else (c[8],c[9],c[10],c[11],c[12])
            if same(t,l) or plain or tl>=cap: w=t
            else:
                if tr: ft,lt=tr[s].of(feats(t,tl,l,ll,case,mode))
                w=base(A,B)(t,tl,l,ll,ft,lt,case,c)
            g=['small' if part.startswith('small') else 'free' if part.startswith('free') else kind]
            if part.startswith('free') and('real' in kind or 'instr' in kind): g.append('real')
            for x in g: D[x][(s,kind if x in('free','real') else 0)].append(w!='ask' and good(truth,w,kind)); ask[x].append(w=='ask')
    print(f'{name:40}'+''.join(f"{k}:{100*np.mean([np.mean(x) for x in D[k].values()]):5.1f}/{100*np.mean(ask[k]):4.1f}  " for k in('how','make','why','small','free','real')))
if __name__=='__main__':
    for cap in(99,3,2.5,2,1.5): run(f'saved trust cap {cap}',None,.3,.5,cap)
    for m in('old','kind','kind0','diff','diff1','diff2'):
        for w in('hw','none'):
            run(f'{m} {w}',m,.3,.5,99,w)
        run(f'{m} cap 2',m,.3,.5,2)
```

## `p4.py`

```python
from p3 import *
for A,B in((.4,.7),(.4,.6),(.4,.5),(.3,.6),(.3,.5),(.5,.5),(.2,.4)): run(f'diff2 {A} {B}','diff2',A,B)
tr=make('diff2')
from collections import Counter
for s,p,_,items in R:
    for part,kind,truth,text,c in items:
        if not c or len(c)<5 or not part.startswith('small'): continue
        v=v_of(c); t,tl=c[0],c[1]; l,ll,case,plain=(c[2],c[3],c[4],c[6]) if v==0 else (c[8],c[9],c[10],c[12])
        if same(t,l) or plain: continue
        ft,lt=tr[s].of(feats(t,tl,l,ll,case,'diff2')); w=base(.3,.5)(t,tl,l,ll,ft,lt,case,c); a=w!='ask' and good(truth,w,kind)
        if a!=good(truth,t,kind) : print('+' if a else '-',s,kind,'|',text,'|',f'{t}@{tl:.2f} {l}@{ll:.2f} -> {w} {ft:.2f} {lt:.2f}')
```

## `p5.py`

```python
from p3 import *
tr=make('diff2')
def run5(name,rule):
    D=defaultdict(lambda:defaultdict(list)); ask=defaultdict(list)
    for s,p,_,items in R:
        for part,kind,truth,text,c in items:
            if not c or len(c)<5: continue
            v=v_of(c); t,tl=c[0],c[1]; l,ll,case,plain=(c[2],c[3],c[4],c[6]) if v==0 else (c[8],c[9],c[10],c[12])
            if same(t,l) or plain: w=t
            else: w=rule(t,tl,l,ll,*tr[s].of(feats(t,tl,l,ll,case,'diff2')))
            g=['small' if part.startswith('small') else 'free' if part.startswith('free') else kind]
            if part.startswith('free') and('real' in kind or 'instr' in kind): g.append('real')
            if kind in('new','thing arrives'): g.append('add')
            if kind[:4]=='wish': g.append('wish')
            for x in g: D[x][(s,kind if x in('free','real') else 0)].append(w!='ask' and good(truth,w,kind)); ask[x].append(w=='ask')
    print(f'{name:30}'+''.join(f"{k}:{100*np.mean([np.mean(x) for x in D[k].values()]):5.1f}/{100*np.mean(ask[k]):4.1f}  " for k in('how','make','why','small','free','real','add','wish')))
def rule(A=.3,B=.5,margin=0,Bw=None,fall=False,act=0):
    def r(t,tl,l,ll,ft,lt):
        b=Bw if Bw and l=='wish' and t=='add' else B
        first=ft>=lt-(margin if t in TALK else 0); w=t if first else l
        sure=ft>=A if first else lt>=b
        if not sure and (w not in TELLS or 'wish' in(t,l)): return 'ask' if not(fall and t in TALK) else t
        return w
    return r
run5('now',rule())
for m in(.1,.2,.3,.4,.5): run5(f'margin {m}',rule(margin=m))
for b in(.6,.7,.8): run5(f'wish over add {b}',rule(Bw=b))
for b in(.6,.7,.8): run5(f'wish over add {b}, else taught',(lambda b:lambda t,tl,l,ll,ft,lt: t if t=='add' and l=='wish' and lt<b else rule()(t,tl,l,ll,ft,lt))(b))
for b in(1,1.5,2,2.5): run5(f'add lead {b} ahead',(lambda b:lambda t,tl,l,ll,ft,lt: t if t=='add' and l=='wish' and tl-ll>=b else rule()(t,tl,l,ll,ft,lt))(b))
for b in(1,1.5,2,2.5): run5(f'any talk lead {b} ahead of wish',(lambda b:lambda t,tl,l,ll,ft,lt: t if t in TALK and l=='wish' and tl-ll>=b else rule()(t,tl,l,ll,ft,lt))(b))
```

## `paper.py`

```python
import json,numpy as np
from collections import defaultdict
R=json.load(open('/tmp/w/cases.json'))
HARM={'add','same','take','nothing'}; TELLS={'describe','confirm','identify'}
def same(a,b): return a==b or a in HARM and b in HARM
def good(tr,w,kind):
    if tr=='same': return w in('same','describe','confirm')       # done in the way last asked
    return same(tr,w)
def pick(c,v,rule):
    """what it goes by, or 'ask'"""
    t,tl=c[0],c[1]
    l,ll,case,(ft,lt),plain,ins=(c[2],c[3],c[4],c[5],c[6],c[14]) if v==0 else (c[8],c[9],c[10],c[11],c[12],c[15])
    if same(t,l) or plain: return t
    return rule(t,tl,l,ll,ft,lt,case,c)
def base(A=.4,B=.7):
    def r(t,tl,l,ll,ft,lt,case,c):
        first=ft>=lt; w=t if first else l; sure=ft>=A if first else lt>=B
        if not sure and (w not in TELLS or 'wish' in(t,l)): return 'ask'
        return w
    return r
def table(rows):
    G=['how','make','why','small','free','free real','S7']
    print(' '*34+''.join(f'{g:>16}' for g in G))
    for name,v,rule in rows:
        D=defaultdict(lambda:defaultdict(list))
        for s,p,_,items in R:
            for part,kind,tr,text,c in items:
                if not c or len(c)<5:
                    continue
                w=c[0] if v is None else pick(c,v,rule); k='ask' if w=='ask' else 'ok' if good(tr,w,kind) else 'bad'
                g=[ 'small' if part.startswith('small') else 'free' if part.startswith('free') else kind]
                if part.startswith('free') and('real' in kind or 'instr' in kind): g.append('free real')
                for x in g: D[x][(s,kind if x[:4]=='free' else 0)].append(k)
        out=''
        for g in G[:-1]:
            f=lambda k: 100*np.mean([np.mean([x==k for x in v]) for v in D[g].values()])
            out+=f"{f('ok'):8.1f}/{f('ask'):4.1f}   "
        print(f'{name:34}'+out)
if __name__=='__main__':
    table([('as taught',None,None),('now',0,base()),('as things are',1,base()),
      *[(f'as things are {a} {b}',1,base(a,b)) for a in(.3,.4) for b in(.5,.6,.8)]])
```

## `queue3.sh`

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NEUROGENESIS_BRAINS=/tmp/joined2 PYTHONPATH=/tmp/fin BRAINS=/tmp/joined2
J=/tmp/joined2; S=1001,1002,1003,1004,1005,1006,1007,1008
while pgrep -f w/raise.py >/dev/null; do sleep 2; done
r(){ n=$1; shift; [ -f /tmp/g/$n.ok ] && return; echo "$n start $(date +%T)" >> /tmp/g/q; "$@" > /tmp/g/$n.log 2>&1 && touch /tmp/g/$n.ok; echo "$n end $? $(date +%T)" >> /tmp/g/q; }
cd /tmp/fin
r talk python /tmp/mb.py /tmp/g/talk.json 4 "one talk"
cd /tmp/main; PYTHONPATH=/tmp/main BRAINS=/tmp/brains r talkmain python /tmp/mb.py /tmp/g/talkmain.json 4 "one talk"
cd /tmp/fin
r free python -m neurogenesis.mind.free_talk_benchmark --final --wordings final_3 --dir $J --workers 4 --out /tmp/g/free.json
r freeoff python /tmp/w/freeoff.py --final --wordings final_3 --dir $J --workers 4 --out /tmp/g/freeoff.json
r memory python -m neurogenesis.mind.memory_benchmark --final --with-stories --dir $J --workers 3 --out /tmp/g/memory.json
cd /tmp/main; PYTHONPATH=/tmp/main r memorymain python -m neurogenesis.mind.memory_benchmark --final --dir /tmp/brains --workers 4 --out /tmp/g/memorymain.json
cd /tmp/fin
r qwen python /tmp/lm/brain_extra.py which,talk,untold $S 4 /tmp/g/qwen.jsonl
r language python -m neurogenesis.language_test.run every_skill --final --workers 4 --note "round 3 joined, everyday listener mended" --out /tmp/g/language.json
r hearing python -m neurogenesis.hearing.whole_benchmark --final --ways typed asks --dir $J --workers 3 --keep /tmp/g/hearing.d --out /tmp/g/hearing.json
r photos python -m neurogenesis.photos.asking_benchmark --final --minds $J/minds --photos /tmp/sight --conditions whole --workers 4 --out /tmp/g/photos.json
r stories python -m neurogenesis.speaking.fuller_benchmark --final --dir $J --workers 4 --out /tmp/g/stories.json
```

## `raise.py`

```python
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
```

## `relearn.py`

```python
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
```

## `show.py`

```python
import json,sys,numpy as np
from collections import defaultdict
def load(n): return json.load(open(f'/tmp/w/{n}.json'))
def tab(n):
    D=defaultdict(lambda: defaultdict(list))
    for (seed,part,_),rows in load(n):
        for r in rows:
            k=part+' | '+r[0]; D[k][seed].append(r[1])
            if part.startswith('small'): D[part+' | ALL'][seed].append(r[1])
            if part.startswith('free'):
                D[part+' |= right'][seed].append(r[1]); D[part+' |= wrong'][seed].append(r[5]=='wrong'); D[part+' |= end'][seed].append(r[6])
                if 'real' in r[0] or 'instr' in r[0]: D[part+' |= real'][seed].append(r[1])
        if part.startswith('small'):
            c=defaultdict(list)
            for r in rows: c[r[5]].append(r[1])
            D[part+' | flawless'][seed]=[all(v) for v in c.values()]
    return {k:float(np.mean([np.mean(x) for x in v.values()])) for k,v in D.items()}
N=sys.argv[1:]; T=[tab(n) for n in N]
print(' '*52+''.join(f'{n[:9]:>10}' for n in N))
for k in dict.fromkeys(k for t in T for k in t):
    if 'free' in k and '=' not in k and 'v' not in N[0]: continue
    print(f'{k[:52]:52}'+''.join(f"{100*t[k]:10.1f}" if k in t else ' '*10 for t in T))
```

## `tune.py`

```python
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
```
