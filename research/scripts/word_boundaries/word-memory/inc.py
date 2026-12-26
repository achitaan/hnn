from ref import *
VOW=set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())
def parse(u,C,N,B,H,lp,alpha,beta,ps,vow,L=12,keep=4):
    le=math.log(1-ps);ls=math.log(ps);n=len(u);best=[{} for _ in range(n+1)];best[0]['<']=(0.,None,None);hv=[p in VOW for p in u]
    for i in range(n):
        if not best[i]:continue
        it=sorted(best[i].items(),key=lambda x:-x[1][0])[:keep];s=ls-le;v=False
        for j in range(i+1,min(n,i+L)+1):
            s+=lp[u[j-1]]+le;v=v or hv[j-1]
            if vow and not v and not(i==0 and j==n):continue
            w=tuple(u[i:j]);c=C.get(w,0);p1=(c+alpha*math.exp(s))/(N+alpha)
            bj=best[j]
            for a,(x0,_,_) in it:
                x=x0+math.log((B.get((a,w),0)+beta*p1)/(H.get(a,0)+beta))
                if w not in bj or bj[w][0]<x:bj[w]=(x,i,a)
    if not best[n]:return [tuple(u)]
    w=max(best[n],key=lambda a:best[n][a][0]+math.log((B.get((a,'>'),0)+beta*.2)/(H.get(a,0)+beta)));o=[];j=n
    while j>0:
        _,i,a=best[j][w];o.append(w);j=i;w=a
    return o[::-1]
def compete(U,S,C,B,H,lp,alpha,beta,ps=.35,vow=False):
    """S: earlier cuts (or None). C,B,H counts are updated in place"""
    N=sum(C.values());O=[]
    def add(s,k):
        q=['<']+s+['>']
        for w in s:C[w]+=k
        for a,b in zip(q,q[1:]):B[a,b]+=k;H[a]+=k
    for i,u in enumerate(U):
        if S:add(S[i],-1);N-=len(S[i])
        s=parse(u,C,N,B,H,lp,alpha,beta,ps,vow);add(s,1);N+=len(s);O.append(s)
    return O
def ev(G,S): return sc_([([p for w in g for p in w],[k==len(w)-1 for w in g for k in range(len(w))][:-1]) for g in G],[[k==len(w)-1 for w in s for k in range(len(w))][:-1] for s in S])
def counts(S):
    C=Counter(w for s in S for w in s);B=Counter();H=Counter()
    for s in S:q=['<']+s+['>'];B.update(zip(q,q[1:]));H.update(q[:-1])
    return C,B,H
if __name__=='__main__':
    nc,ns,al,be,ps,vow=eval(sys.argv[1]);Gc=childes()[:nc];Gs=pickle.load(open('/tmp/stories.pkl','rb'))[:ns];fl=lambda G:[[p for w in u for p in w] for u in G];Uc,Us=fl(Gc),fl(Gs);t=time.time()
    ph=Counter(p for u in Uc for p in u);n=sum(ph.values());lp={p:math.log((ph[p]+1)/(n+40)) for p in {p for u in Uc+Us for p in u}}
    f=WordFinder(1,2.3);f.listen(Uc[:20000]);S=[seglist(u,e) for u,e in zip(Uc,f.breaks(Uc))];T=sys.argv[1]+' '
    C,B,H=counts(S);show('finder cds',ev(Gc,S))
    S=compete(Uc,S,C,B,H,lp,al,be,ps,vow);show(T+f'cds {time.time()-t:.0f}',ev(Gc,S))
    R=compete(Us,None,C,B,H,lp,al,be,ps,vow);show(T+f'stories {time.time()-t:.0f}',ev(Gs,R));h=ns//2;show(T+' second half',ev(Gs[h:],R[h:]))
    if len(sys.argv)<=2:R=compete(Us,R,C,B,H,lp,al,be,ps,vow);show(T+f'stories again {time.time()-t:.0f}',ev(Gs,R));C=+C
    print([''.join(w) for w,c in C.most_common(400)[-60:]])
    if len(sys.argv)>2:pickle.dump((C,+B),open(f'/tmp/lex_{sys.argv[2]}.pkl','wb'))
