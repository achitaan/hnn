from lex import *
import math
from ev import show
from ev import score as sc_
def seglist(u,e):
    at=[0]+[i for i,x in enumerate(e,1) if x]+[len(u)];return [tuple(u[a:b]) for a,b in zip(at,at[1:])]
def resegment(U,S,rounds,alpha,beta,ps=.35,L=12,big=True):
    """words compete again for every utterance, given how often each was found, and after which"""
    C=Counter(w for s in S for w in s);B=Counter();H=Counter()
    for s in S:
        q=['<']+s+['>'];B.update(zip(q,q[1:]));H.update(q[:-1])
    ph=Counter(p for u in U for p in u);n=sum(ph.values());lp={p:math.log(c/n) for p,c in ph.items()}
    N=sum(C.values());le=math.log(1-ps);ls=math.log(ps)
    def P0(w): return math.exp(sum(lp[p] for p in w)+(len(w)-1)*le+ls)
    for r in range(rounds):
        ch=0
        for ui,u in enumerate(U):
            s=S[ui];q=['<']+s+['>']
            for w in s:C[w]-=1
            N-=len(s)
            for a,b in zip(q,q[1:]):B[a,b]-=1;H[a]-=1
            n=len(u);best=[dict() for _ in range(n+1)];best[0]['<']=(0.,None,None)
            pu={}
            for i in range(n):
                if not best[i]:continue
                it=sorted(best[i].items(),key=lambda x:-x[1][0])[:4]
                for j in range(i+1,min(n,i+L)+1):
                    w=tuple(u[i:j]);c=C[w]
                    if c<=0 and j-i>1 and i>0 and j<n and j-i>6:continue
                    p1=(max(c,0)+alpha*P0(w))/(N+alpha)
                    for a,(v,_,_) in it:
                        p=(max(B[a,w],0)+beta*p1)/(max(H[a],0)+beta) if big else p1
                        x=v+math.log(p)
                        if w not in best[j] or best[j][w][0]<x:best[j][w]=(x,i,a)
            e=None
            for a,(v,i,p) in best[n].items():
                x=v+(math.log((max(B[a,'>'],0)+beta*.2)/(max(H[a],0)+beta)) if big else 0)
                if e is None or x>e[0]:e=(x,a)
            o=[];j=n;w=e[1]
            while j>0:
                _,i,a=best[j][w];o.append(w);j=i;w=a
            o=o[::-1];ch+=o!=s;S[ui]=o;q=['<']+o+['>']
            C.update(o);N+=len(o);B.update(zip(q,q[1:]));H.update(q[:-1])
        yield r,ch,S,C,B
if __name__=='__main__':
    n=int(sys.argv[1]);G=childes()[:n];U=[[p for w in u for p in w] for u in G];f=WordFinder(1,2.3);f.listen(U[:20000]);br=f.breaks(U)
    gold=[(u,[i==len(w)-1 for w in g for i in range(len(w))][:-1]) for u,g in zip(U,G)];show('finder',sc_(gold,br))
    for alpha,beta in eval(sys.argv[2]):
        S=[seglist(u,e) for u,e in zip(U,br)];t=time.time()
        for r,ch,S,C,B in resegment(U,S,2,alpha,beta):
            show(f'{alpha} {beta} round {r} changed {ch} {time.time()-t:.0f}s',sc_(gold,[[i==len(w)-1 for w in s for i in range(len(w))][:-1] for s in S]))
