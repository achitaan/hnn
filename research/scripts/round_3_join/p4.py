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
