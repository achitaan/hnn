from inc import *
class Sounds:
    """which sound follows which inside the words known so far (each word counted once), with start and end"""
    def __init__(s,lp,g=50.):s.c=Counter();s.h=Counter();s.lp=lp;s.g=g;s.pe=.25
    def add(s,w,k):
        q=('#',)+w+('#',)
        for a,b in zip(q,q[1:]):s.c[a,b]+=k;s.h[a]+=k
    def p(s,a,b):
        z=s.pe if b=='#' else (1-s.pe if a!='#' else 1)*math.exp(s.lp[b])
        return (s.c[a,b]+s.g*z)/(s.h[a]+s.g)
def parse2(u,C,N,B,H,M,alpha,beta,L=14,keep=4,vow=True):
    n=len(u);best=[{} for _ in range(n+1)];best[0]['<']=(0.,None,None);hv=[p in VOW for p in u];ends=[M.p(p,'#') for p in u];into=[1.]+[M.p(a,b) for a,b in zip(u,u[1:])];st=[M.p('#',p) for p in u]
    for i in range(n):
        if not best[i]:continue
        it=sorted(best[i].items(),key=lambda x:-x[1][0])[:keep];s=st[i];v=False
        for j in range(i+1,min(n,i+L)+1):
            if j>i+1:s*=into[j-1]
            v=v or hv[j-1]
            if vow and not v and not(i==0 and j==n):continue
            w=tuple(u[i:j]);p1=(C.get(w,0)+alpha*s*ends[j-1])/(N+alpha);bj=best[j]
            for a,(x0,_,_) in it:
                x=x0+math.log((B.get((a,w),0)+beta*p1)/(H.get(a,0)+beta))
                if w not in bj or bj[w][0]<x:bj[w]=(x,i,a)
    if not best[n]:return [tuple(u)]
    w=max(best[n],key=lambda a:best[n][a][0]+math.log((B.get((a,'>'),0)+beta*.2)/(H.get(a,0)+beta)));o=[];j=n
    while j>0:
        _,i,a=best[j][w];o.append(w);j=i;w=a
    return o[::-1]
def compete2(U,S,C,B,H,M,al,d,beta,vow=True):
    N=sum(C.values());ty=sum(c>0 for c in C.values());O=[]
    for i,u in enumerate(U):
        for s,k in ((S[i] if S else None,-1),(None,1)):
            if k==1:s=parse2(u,C,N,B,H,M,al+d*ty,beta,vow=vow);O.append(s)
            if s is None:continue
            q=['<']+s+['>']
            for w in s:
                c=C[w];C[w]=c+k
                if k==1 and c==0:M.add(w,1);ty+=1
                elif k==-1 and c==1:M.add(w,-1);ty-=1
            for a,b in zip(q,q[1:]):B[a,b]+=k;H[a]+=k
            N+=k*len(s)
    return O
if __name__=='__main__':
    nc,ns,al,d,be,ag=eval(sys.argv[1]);Gc=childes()[:nc];Gs=pickle.load(open('/tmp/stories.pkl','rb'))[:ns];fl=lambda G:[[p for w in u for p in w] for u in G];Uc,Us=fl(Gc),fl(Gs);t=time.time()
    ph=Counter(p for u in Uc for p in u);n=sum(ph.values());lp={p:math.log((ph[p]+1)/(n+40)) for p in {p for u in Uc+Us for p in u}};T=sys.argv[1]+' '
    cache=f'/tmp/f{nc}.pkl';import os
    if not os.path.exists(cache):
        f=WordFinder(1,2.3);f.listen(Uc[:20000]);pickle.dump([seglist(u,e) for u,e in zip(Uc,f.breaks(Uc))],open(cache,'wb'))
    S=pickle.load(open(cache,'rb'));C,B,H=counts(S);M=Sounds(lp);[M.add(w,1) for w in C]
    S=compete2(Uc,S,C,B,H,M,al,d,be);show(T+f'cds {time.time()-t:.0f}',ev(Gc,S));Gx=Gc+Gs;Ux=Uc+Us
    R=compete2(Us,None,C,B,H,M,al,d,be);show(T+f'stories {time.time()-t:.0f}',ev(Gs,R));h=ns//2;show(T+' second half',ev(Gs[h:],R[h:]))
    for _ in range(ag):S=compete2(Uc,S,C,B,H,M,al,d,be);R=compete2(Us,R,C,B,H,M,al,d,be);show(T+f'stories again {time.time()-t:.0f}',ev(Gs,R));show(T+f'cds again {time.time()-t:.0f}',ev(Gc,S))
    C=+C;print([''.join(w) for w,c in C.most_common(400)[-60:]])
    if len(sys.argv)>2:pickle.dump((C,+B),open(f'/tmp/lex_{sys.argv[2]}.pkl','wb'))
