# Word memory

These scripts are historical records. Some rely on old code, local files or untrusted input. For supported commands, see the [research index](../../../README.md).

## `ada.py`

```python
from ear import *
import multiprocessing as mp
def adapt(e,Xs,rounds=2,ridge=2000.,sc=.6,paths=None):
    """an affine turn of this voice's moments towards the remembered ones it seemed to match"""
    Z0=[X@e.W for X in Xs];A=np.eye(Z0[0].shape[1]);b=np.zeros(len(A));dd=len(A)
    for r in range(rounds):
        G=np.zeros((dd+1,dd+1));H=np.zeros((dd+1,dd))
        for i,Z in enumerate(Z0):
            Y=Z@A+b;p=paths[i] if (paths is not None and r==0) else vit(llz(e,Y,sc),e.A)
            d=-.5*((Y**2).sum(1)[:,None]-2*Y@e.C.T+(e.C**2).sum(1))+e.lw
            for c in np.unique(p):
                m=np.flatnonzero(p==c);o=np.flatnonzero(e.own==c)
                if len(o)==0:continue
                q=d[np.ix_(m,o)];q=np.exp(q-q.max(1,keepdims=True));q/=q.sum(1,keepdims=True);t=q@e.C[o]
                z=np.c_[Z[m],np.ones(len(m))];G+=z.T@z;H+=z.T@t
        P=np.r_[np.eye(dd),np.zeros((1,dd))];S=np.linalg.solve(G+ridge*np.eye(dd+1),H+ridge*P);A,b=S[:-1],S[-1]
        # regression shrinks: put the spread along each direction back
        Zc=np.concatenate(Z0);g=(Zc.std(0)/((Zc@A).std(0)));mid=(Zc@A+b).mean(0);A=A*g;b=mid-(Zc@A).mean(0)
    return A,b
def llz(e,Z,sc):
    d=-.5*((Z**2).sum(1)[:,None]-2*Z@e.C.T+(e.C**2).sum(1))+e.lw;o=np.full((len(Z),3*K),-1e3,np.float64)
    for c in np.unique(e.own):
        q=d[:,e.own==c];mx=q.max(1);o[:,c]=mx+np.log(np.exp(q-mx[:,None]).sum(1))
    return sc*o
@nb.njit(cache=True)
def vit(o,A):
    n,m=o.shape;bp=np.zeros((n,m),np.int16);v=o[0].copy();w=np.zeros(m);AT=A.T.copy()
    for t in range(1,n):
        for j in range(m):
            k=0;x=-1e300;r=AT[j]
            for i in range(m):
                y=v[i]+r[i]
                if y>x:x=y;k=i
            bp[t,j]=k;w[j]=x+o[t,j]
        v,w=w,v
    p=np.zeros(n,np.int64);p[n-1]=v.argmax()
    for t in range(n-1,0,-1):p[t-1]=bp[t,p[t]]
    return p
def job(a):
    s,ridge,rounds=a;e=G_['e'];V=[x for x in G_['D'] if x[0].split('-')[0]==s];test=V[::4]
    # listening time: at most 5 minutes of the voice
    L=[];n=0
    for x in V:
        if n>30000:break
        L.append(x[1]);n+=len(x[1])
    A,b=adapt(e,L,rounds,ridge) if rounds else (np.eye(e.W.shape[1]),0.)
    er=nn_=ok=tot=0
    for k,X,y,T in test:
        p=vit(llz(e,(X@e.W)@A+b,.6),e.A);h=[q for _,_,q in segs(p) if q!=K-1];r=[ix[q] for _,_,q in lab(T) if q!='sil'];er+=edit(r,h);nn_+=len(r);m=y!=K-1;ok+=(p[m]//3==y[m]).sum();tot+=m.sum()
    return s,er,nn_,ok,tot
G_={}
if __name__=='__main__':
    e=Ear();e.__dict__=pickle.load(open('/tmp/ear900.pkl','rb'));G_['e']=e;G_['D']=feat(DEVS);t=time.time()
    with mp.Pool(4) as p:
        for ridge,rounds in((0,0),(1000,1),(10000,1),(3000,2),(10000,3)):
            R=p.map(job,[(s,ridge,rounds) for s in sorted(DEVS)],chunksize=1);r=np.array([x[1:] for x in R]).sum(0);print(ridge,rounds,f'sound error {r[0]/r[1]:.3f} frames {r[2]/r[3]:.3f}',[round(x[1]/x[2],2) for x in R],round(time.time()-t),flush=True)
```

## `gut.py`

```python
import subprocess,re,pickle,os,cmudict,random
from collections import Counter
ids=[11,12,16,45,55,74,76,120,113,146,236,271,289,500,514,98,1400,1342,1260,1661,345,35,36,43,1874,778,1597,2591,158,161,730,766,2852,1155,244,164,103,768,174,60]
ps=[]
for i in ids:
    p=f'/tmp/gut/{i}.txt'
    if not os.path.exists(p) or os.path.getsize(p)<5000:ps.append(subprocess.Popen(['curl','-sS','-m','90','-o',p,f'https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt']))
    if len(ps)==5:[q.wait() for q in ps];ps=[]
[q.wait() for q in ps]
A=pickle.load(open('/tmp/audio.pkl','rb'));test=set();nt=0
from a1 import D
for k,X,T in D:
    w=[x[2].lower() for x in T[0] if x[2]!='<eps>'];test|={tuple(w[i:i+6]) for i in range(len(w)-5)}
print('test 6-grams',len(test));d=cmudict.dict();O=[]
for i in ids:
    s=open(f'/tmp/gut/{i}.txt',encoding='utf8',errors='ignore').read()
    m=re.search(r'\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF',s,re.S);s=(m.group(1) if m else s).replace('’',"'").replace('\r','')
    w=re.findall(r"[a-z']+",s.lower());hit=sum(tuple(w[j:j+6]) in test for j in range(len(w)-5))
    t=re.search(r'Title: (.*)',open(f'/tmp/gut/{i}.txt',errors='ignore').read());print(i,t and t.group(1),len(w),'overlap',hit)
    if hit>15:continue
    P=[]
    for x in re.split(r'[.,;:!?()"“”\[\]_—*]|--|\n\s*\n',s):
        z=[a.strip("'") for a in re.findall(r"[a-z']+",x.lower())];z=[a for a in z if a]
        if z and len(z)<=25 and all(a in d for a in z):P.append([[re.sub(r'\d','',p) for p in d[a][0]] for a in z])
    O+=[P[j:j+200] for j in range(0,len(P),200)]
random.Random(0).shuffle(O);O=[x for y in O for x in y];print(len(O),sum(map(len,O)));pickle.dump(O,open('/tmp/stories.pkl','wb'))
```

## `inc.py`

```python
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
```

## `inc2.py`

```python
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
```

## `lat.py`

```python
from wd import *
from a2 import tshow
@nb.njit(cache=True,fastmath=True)
def lattice(O,ph,par,wend,lm,Aself,Anext,Askip,cost_w,filler_in,filler_step,silc,KK,M):
    # tree nodes (ph,par), 3 states each. O: frames x 3K. Word ends -> root. returns boundary frames + word ids
    T=len(O);N=len(ph);S=3*N;NI=-1e30
    v=np.full(S,NI);nv=np.full(S,NI);b=np.zeros(S,np.int32);nbk=np.zeros(S,np.int32)   # b: frame the current word was entered
    # filler: phone loop 3 states each; silence phone KK-1 lives in the filler too
    F=np.full(3*KK,NI);nF=np.full(3*KK,NI);fb_=np.zeros(3*KK,np.int32);nfb=np.zeros(3*KK,np.int32)
    root=np.full(T+1,NI);rb=np.zeros(T+1,np.int32);rw=np.zeros(T+1,np.int32);root[0]=0.
    aw=np.full((T+1,M),-9,np.int32);as_=np.zeros((T+1,M),np.int32);ac=np.full((T+1,M),NI);cw=np.full(N+KK,-9,np.int32);cs=np.zeros(N+KK,np.int32);cz=np.zeros(N+KK)
    for t in range(T):
        o=O[t]
        r=root[t]
        # tree, children after parents (nodes sorted by depth, parent index smaller): use old v
        best=NI;bw=0;bf=0;m=0
        for n in range(N):
            p=ph[n];s=3*n
            q=par[n]
            if q<0:e=r;eb=t
            else:
                e=v[3*q+2]+Anext[3*ph[q]+2];eb=b[3*q+2]
                e2=v[3*q+1]+Askip[3*ph[q]+1]
                if e2>e:e=e2;eb=b[3*q+1]
            x=v[s]+Aself[3*p];
            if x>=e:nv[s]=x+o[3*p];nbk[s]=b[s]
            else:nv[s]=e+o[3*p];nbk[s]=eb
            x=v[s+1]+Aself[3*p+1];y=v[s]+Anext[3*p]
            if x>=y:nv[s+1]=x+o[3*p+1];nbk[s+1]=b[s+1]
            else:nv[s+1]=y+o[3*p+1];nbk[s+1]=b[s]
            x=v[s+2]+Aself[3*p+2];y=v[s+1]+Anext[3*p+1]
            if x>=y:nv[s+2]=x+o[3*p+2];nbk[s+2]=b[s+2]
            else:nv[s+2]=y+o[3*p+2];nbk[s+2]=b[s+1]
            if wend[n]>=0:
                z=nv[s+2]+Anext[3*p+2]+lm[wend[n]]-cost_w
                if z>best:best=z;bw=wend[n];bf=nbk[s+2]
                if z>best-60:cw[m]=wend[n];cs[m]=nbk[s+2];cz[m]=z;m+=1
        fm=NI;fbk=0
        for p in range(KK-1):
            z=F[3*p+2]+Anext[3*p+2]
            if z>fm:fm=z;fbk=fb_[3*p+2]
        for p in range(KK):
            s=3*p;sil=p==KK-1
            e=(r-(silc if sil else filler_in));eb=t
            if not sil and fm-filler_step>e:e=fm-filler_step;eb=fbk
            x=F[s]+Aself[s]
            if x>=e:nF[s]=x+o[s];nfb[s]=fb_[s]
            else:nF[s]=e+o[s];nfb[s]=eb
            for h in(1,2):
                x=F[s+h]+Aself[s+h];y=F[s+h-1]+Anext[s+h-1]
                if x>=y:nF[s+h]=x+o[s+h];nfb[s+h]=fb_[s+h]
                else:nF[s+h]=y+o[s+h];nfb[s+h]=fb_[s+h-1]
            z=nF[s+2]+Anext[s+2]
            if z>best:best=z;bw=-2 if sil else -1;bf=nfb[s+2]
            if z>best-60:cw[m]=-2 if sil else -1;cs[m]=nfb[s+2];cz[m]=z;m+=1
        for h in range(min(M,m)):
            j=np.argmax(cz[:m]);
            if cz[j]<NI/2:break
            aw[t+1,h]=cw[j];as_[t+1,h]=cs[j];ac[t+1,h]=cz[j]-root[cs[j]];cz[j]=2*NI
        root[t+1]=best;rb[t+1]=bf;rw[t+1]=bw
        v,nv=nv,v;b,nbk=nbk,b;F,nF=nF,F;fb_,nfb=nfb,fb_
    return aw,as_,ac

@nb.njit(cache=True)
def rescore(aw,as_,ac,lmw_uni,key,val,W,lmw,buni,bow,wc,eos):
    # states: (time, arc) ; previous word = word of arc. W = vocabulary size; ids -1 filler -2 silence -> context W (start)
    T,M=aw.shape;T-=1;V=np.full((T+1,M),-1e30);P=np.full((T+1,M),-1,np.int32)
    for t in range(1,T+1):
        for h in range(M):
            w=aw[t,h]
            if w==-9:break
            s=as_[t,h];c=ac[t,h]
            if w>=0:c-=lmw_uni[w]
            if s==0:
                V[t,h]=c+(lk(key,val,W,w,buni,bow)*lmw-wc if w>=0 else 0.);P[t,h]=-1;continue
            b=-1e30;bi=-1
            for q in range(M):
                a=aw[s,q]
                if a==-9:break
                x=V[s,q]
                if w>=0:x+=lk(key,val,a if a>=0 else W,w,buni,bow)*lmw-wc
                elif w==-2 and a>=0:x+=eos[a]*lmw
                if x>b:b=x;bi=q
            V[t,h]=c+b;P[t,h]=bi
    out=[];t=T;h=int(np.argmax(V[T]))
    while t>0 and h>=0:
        s=as_[t,h];out.append((s,t,aw[t,h]));h=P[t,h];t=s
    return out[::-1]
@nb.njit(cache=True)
def lk(key,val,a,w,buni,bow):
    k=np.int64(a)*1000003+w;i=np.searchsorted(key,k)
    if i<len(key) and key[i]==k:return val[i]
    return bow[a]+buni[w]
def bigrams(ws,C,B,beta):
    id={w:i for i,w in enumerate(ws)};W=len(ws);N=sum(C[w] for w in ws);p1=np.array([C[w]/N for w in ws]);H=np.zeros(W+1);E=np.zeros(W+1);D={}
    for (a,b),c in B.items():
        i=W if a==('<') else id.get(a,-1)
        if i<0:continue
        H[i]+=c
        if b==('>'):E[i]+=c
        j=id.get(b,-1) if b!='>' else -1
        if j>=0:D[i*1000003+j]=c
    k=np.array(sorted(D),np.int64);i=k//1000003;j=k%1000003
    v=np.log((np.array([D[x] for x in k])+beta*p1[j])/(H[i]+beta));return k,v,W,np.log(p1),np.log(beta/(H+beta)),np.log((E+.1*beta)/(H+beta))
def oo(k,X,sc):
    e=G_['e'];
    if not G_.get('ada'):return e.ll(X,sc)
    from ada import llz
    A,b=G_['ada'][(k.split('-')[0],)+G_['akey']];return llz(e,(X@e.W)@A+b,sc)
def two(a):
    i,sc,(l1,w1,fi,fs,si),prs=a;ws,ph,par,we,lm=G_['t'];k,X,y,T=G_['D'][i];O=oo(k,X,sc)
    aw,as_,ac=lattice(O,ph,par,we,lm*l1,*G_['A'],w1,fi,fs,si,K,20);o=[]
    for lmw,wc,beta in prs:
        ke,v,W,bu,bo,eo=G_['b'][beta];o.append(rescore(aw,as_,ac,lm*l1-w1,ke,v,W,lmw,bu,bo,wc,eo))
    return i,o
if __name__=='__main__':
    e=Ear();e.__dict__=pickle.load(open('/tmp/ear900.pkl','rb'));D_=feat(DEVS)[int(sys.argv[5])::int(sys.argv[6])];G_['e']=e;G_['A']=aux(e);G_['D']=D_
    import os;NV=int(os.environ.get("NV",8000));C,B=pickle.load(open(f'/tmp/lex_{sys.argv[1]}.pkl','rb'));G_["t"]=tree(C,int(sys.argv[2]),NV);first=eval(sys.argv[3]);prs=eval(sys.argv[4]);G_['b']={b:bigrams(G_['t'][0],C,B,b) for b in {p[2] for p in prs}};t=time.time()
    if len(sys.argv)>7:G_['ada']=pickle.load(open('/tmp/ada.pkl','rb'));G_['akey']=eval(sys.argv[7])
    for sc,f in first:
        with mp.Pool(4) as p:R=list(p.imap(two,[(i,sc,f,prs) for i in range(len(D_))],chunksize=2))
        for j,pr in enumerate(prs):tshow(f'{sc} {f[:2]} {pr}',bscore(D_,[r[1][j] for r in R]))
        print([' '.join('?' if w==-1 else '_' if w==-2 else ''.join(G_['t'][0][w]) for _,_,w in R[3][1][1][:24])],round(time.time()-t),flush=True)
```

## `ref.py`

```python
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
```

## `ref3.py`

```python
from ref import *
nc,ns,hs,tag=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),sys.argv[4];al,be=(eval(sys.argv[5]) if len(sys.argv)>5 else (3000,1000))
ST=pickle.load(open('/tmp/stories.pkl','rb'));Gs=ST[:ns];Gc=childes()[:nc];r=random.Random(0);bl=[Gc[i:i+200] for i in range(0,nc,200)]+[Gs[i:i+200] for i in range(0,ns,200)];r.shuffle(bl);G=[x for b in bl for x in b]
U=[[p for w in u for p in w] for u in G];t=time.time();f=WordFinder(1,hs);f.listen(U[:40000]);br=f.breaks(U)
val=[i for i in range(len(G)) if len(G[i])>0][:20000]
gold=[(U[i],[k==len(w)-1 for w in G[i] for k in range(len(w))][:-1]) for i in val];show(f'{tag} finder {time.time()-t:.0f}s',sc_(gold,[br[i] for i in val]));S=[seglist(u,e) for u,e in zip(U,br)]
for r,ch,S,C,B in resegment(U,S,1,al,be):
    show(f'{tag} round {r} {time.time()-t:.0f}s',sc_(gold,[[k==len(w)-1 for w in S[i] for k in range(len(w))][:-1] for i in val]))
C=+C;B=+B;pickle.dump((C,B),open(f'/tmp/lex_{tag}.pkl','wb'));print([(''.join(w),c) for w,c in C.most_common(60)])
```

## `unt.py`

```python
from inc2 import *
import inc
from neurogenesis.listening.recordings_benchmark import *
from neurogenesis.listening.recordings_benchmark import score as sco,_as_heard
kind=sys.argv[1];L,T=pickle.load(open(f'/tmp/rb_{kind}.pkl','rb'))
while L and isinstance(L[0],list):L=[x for r in L for x in r]
while T and isinstance(T[0],list):T=[x for r in T for x in r]
print(kind,len(L),len(T));tt=time.time()
f=WordFinder(1,HEAD_START[kind]);f.trust_in_expectation=2;f.hearings=8
look=lambda s:s.stretch.sounds
for _ in range(2):f.listen([look(s) for s in L])
bL,bT=f.breaks([look(s) for s in L]),f.breaks([look(s) for s in T]);print('finder',sco(T,bT),round(time.time()-tt),flush=True)
UL,UT=[list(s.stretch.guess) for s in L],[list(s.stretch.guess) for s in T]
ph=Counter(p for u in UL for p in u);n=sum(ph.values());lp={p:math.log((ph[p]+1)/(n+60)) for p in {p for u in UL+UT for p in u}}
cut=lambda S:[[k==len(w)-1 for w in s for k in range(len(w))][:-1] for s in S]
for al,d,be,vow in eval(sys.argv[2]):
    S=[seglist(u,e) for u,e in zip(UL,bL)];C,B,H=counts(S);M=Sounds(lp);[M.add(w,1) for w in C];o=[]
    for r in range(3):
        S=compete2(UL,S,C,B,H,M,al,d,be,vow)
        if r in(0,2):R=[parse2(u,C,sum(C.values()),B,H,M,al+d*sum(c>0 for c in C.values()),be,vow=vow) for u in UT];o.append({k:round(v,1) for k,v in sco(T,cut(R)).items()})
    print((al,d,be,vow),o,round(time.time()-tt),flush=True)
```
