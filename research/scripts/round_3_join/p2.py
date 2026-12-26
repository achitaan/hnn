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
