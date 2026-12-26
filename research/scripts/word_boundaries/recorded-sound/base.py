from ev import *
import math
def tps(tr):
    uni=collections.Counter();bi=collections.Counter();last=collections.Counter()
    for s,_ in tr:
        uni.update(s);bi.update(zip(s,s[1:]))
    L=collections.Counter();R=collections.Counter()
    for (a,b),n in bi.items():L[a]+=n;R[b]+=n
    return (lambda a,b:bi[a,b]/L[a] if L[a] else 0),(lambda a,b:bi[a,b]/R[b] if R[b] else 0)
def rel(f,s):
    v=[f(a,b) for a,b in zip(s,s[1:])]
    return [int((i>0 or 0) and i<len(v)-1 and v[i]<v[i-1] and v[i]<v[i+1]) for i in range(len(v))]
class Puddle:
    def __init__(s): s.lex=collections.Counter();s.b=set();s.e=set()
    def seg(s,u,learn=True,w=2):
        n=len(u);out=[];a=0;i=0
        while i<n:
            best=None
            c=[(s.lex[tuple(u[i:j])],j) for j in range(i+1,n+1) if tuple(u[i:j]) in s.lex]
            c.sort(reverse=True)
            ok=False
            for f,j in c:
                pre=(i==0 or tuple(u[max(0,i-w):i]) in s.e) ; post=(j==n or tuple(u[j:j+w]) in s.b)
                if pre and post:
                    if i>a: out.append((a,i))
                    out.append((i,j)); a=i=j; ok=True;break
            if not ok:i+=1
        if a<n: out.append((a,n))
        if learn:
            for x,y in out:
                t=tuple(u[x:y]);s.lex[t]+=1
                if len(t)>=w:s.b.add(t[:w]);s.e.add(t[-w:])
        b=[0]*(n-1)
        for x,y in out:
            if y<n:b[y-1]=1
        return b
if __name__=='__main__':
  for lv in('syl','pho'):
    tr=items(lv,TR);dv=items(lv,DV);print(lv)
    g=[x for s,b in dv for x in b];rate=sum(g)/len(g);random.seed(0)
    show('all',score(dv,[[1]*len(b) for s,b in dv]));show('none',score(dv,[[0]*len(b) for s,b in dv]))
    show('random',score(dv,[[int(random.random()<rate) for _ in b] for s,b in dv]))
    f,bk=tps(tr)
    show('ftp rel',score(dv,[rel(f,s) for s,b in dv]));show('btp rel',score(dv,[rel(bk,s) for s,b in dv]))
    for n,h in(('ftp abs',f),('btp abs',bk)):
        vals=sorted(h(a,b) for s,_ in tr for a,b in zip(s,s[1:]));m=sum(vals)/len(vals)
        show(n,score(dv,[[int(h(a,b)<m) for a,b in zip(s,s[1:])] for s,_ in dv]))
    for w in ((1,2) if lv=='syl' else (2,)):
        P=Puddle();[P.seg(s,w=w) for s,_ in tr];show(f'puddle w{w}',score(dv,[P.seg(s,False,w) for s,_ in dv]))
