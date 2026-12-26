# Recorded sound

These scripts are historical records. Some rely on old code, local files or untrusted input. For supported commands, see the [research index](../../../README.md).

## `a1.py`

```python
from lb import *
import pickle
D=pickle.load(open('/tmp/audio.pkl','rb'))
sp=sorted({k.split('-')[0] for k,_,_ in D});random.Random(0).shuffle(sp)
FIN,DEVS,TRS=set(sp[:10]),set(sp[10:16]),set(sp[16:])
def utts(T,minp=.1):
    W,P=T; out=[];s=[];b=[]
    ends=sorted(round(y,3) for x,y,w in W if w!='<eps>');E=set(ends)
    for x,y,p in P:
        if p in('sil','sp',''):
            if y-x>=minp and s: out.append((s,b));s,b=[],[]
        else:
            s.append(re.sub(r'\d','',p));b.append(int(round(y,3) in E))
    if s:out.append((s,b))
    return [(s,b[:-1]) for s,b in out]
import re
tr=[u for k,_,T in D if k.split('-')[0] in TRS for u in utts(T)];dv=[u for k,_,T in D if k.split('-')[0] in DEVS for u in utts(T)]
if __name__=='__main__':
    print(len(tr),len(dv),sum(len(s) for s,_ in tr),dv[:2])
    from base import *
    g=[x for s,b in dv for x in b];rate=sum(g)/len(g);random.seed(0);print('len word',1/rate, 'utt', len(g)/len(dv))
    show('random',score(dv,[[int(random.random()<rate) for _ in b] for s,b in dv]))
    f,bk=tps(tr);show('ftp rel',score(dv,[rel(f,s) for s,b in dv]))
    P=Puddle();[P.seg(s,w=2) for s,_ in tr];show('puddle',score(dv,[P.seg(s,False,2) for s,_ in dv]))
    R=grid(tr,dv,dict(p0=.5,ref=1),wp=(0,.5,1),th=(-5,-4,-3,-2.5,-2,-1,0,1),pr=(2,),burn=(500,))
    for r,k,n in R[:8]:show(str(list(k.values())),r)
```

## `a2.py`

```python
from a1 import *
from scipy.ndimage import gaussian_filter1d as gf, minimum_filter1d
FS=200.
def prep(X,cs=2.0,cw=4):
    E=gf(np.log(np.exp(X).sum(1)),3);lo=np.percentile(E,3);hi=np.percentile(E,95)
    sil=E<lo+.25*(hi-lo)
    st=[];a=0;n=len(X)
    runs=[];i=0
    while i<n:
        j=i
        while j<n and sil[j]==sil[i]:j+=1
        runs.append((i,j,sil[i]));i=j
    cut=[0];
    pau=[(a,b) for a,b,s in runs if s and b-a>=20]
    Y=X-X[~sil].mean(0)
    # spectral shape + energy
    F=gf(Y,cs,axis=0);d=np.zeros(n);d[cw:n-cw]=np.sqrt(((F[2*cw:]-F[:-2*cw])**2).sum(1))
    d=gf(d,1.5);pk=[i for i in range(1,n-1) if d[i]>=d[i-1] and d[i]>d[i+1] ]
    out=[];p=0
    ed=[(0,0)]+[x for x in pau]+[(n,n)]
    for (a0,a),(b,b0) in zip(ed,ed[1:]):
        if b-a<10:continue
        q=[a];
        for t in pk:
            if a+4<=t<=b-4 and t-q[-1]>=4:q.append(t)
        q.append(b);out.append(q)
    return Y,d,out
def feats(Y,q):
    # mean of first, second half + duration
    r=[]
    for a,b in zip(q,q[1:]):
        m=(a+b)//2 if b-a>1 else b
        r.append(np.r_[Y[a:m].mean(0) if m>a else Y[a],Y[m:b].mean(0) if b>m else Y[a],4*np.log(b-a)])
    return np.array(r)
def gold(T):
    e=set();W=T[0]
    for (x,y,w),(x2,y2,w2) in zip(W,W[1:]):
        if w!='<eps>' : e.add(y)
        elif w2!='<eps>':e.add(y)
    return sorted(e)
def tscore(G,Pr,tol):
    # G,Pr lists of (stretch) lists of sorted times incl edges -> internal boundaries
    hit=0;np_=0;ng=0;tok=0;tp=0;tg=0
    for g,p,(s,e) in G_iter(G,Pr):
        used=set();m={}
        i=0
        for x in p:
            c=[(abs(x-y),j) for j,y in enumerate(g) if j not in used and abs(x-y)<=tol+1e-9]
            if c: j=min(c)[1];used.add(j);m[x]=j;hit+=1
        np_+=len(p);ng+=len(g)
        gp=[-1]+[m.get(x,-9) for x in p]+[len(g)]
        tok+=sum(b==a+1 and a!=-9 for a,b in zip(gp,gp[1:]));tp+=len(p)+1;tg+=len(g)+1
    f=lambda t,a,b:(100*t/max(a,1),100*t/max(b,1),200*t/max(a+b,1))
    return f(hit,np_,ng),f(tok,tp,tg)
def G_iter(G,Pr):
    return ((g,p,(0,0)) for g,p in zip(G,Pr))
def tshow(n,r):print(f"{n:36s} bnd P{r[0][0]:.1f} R{r[0][1]:.1f} F{r[0][2]:.1f}   tok F{r[1][2]:.1f}",flush=True)
def kmeans(X,k,it=15,seed=0):
    r=np.random.default_rng(seed);C=X[r.choice(len(X),k,False)]
    for _ in range(it):
        a=assign(X,C);
        for c in range(k):
            if (a==c).any():C[c]=X[a==c].mean(0)
    return C
def assign(X,C): return ((X**2).sum(1)[:,None]-2*X@C.T+(C**2).sum(1)[None]).argmin(1)
def build(D,spk):
    R=[]
    for k,X,T in D:
        if k.split('-')[0] not in spk:continue
        Y,d,st=prep(X);g=gold(T)
        for q in st:
            t=[x/FS+.0125 for x in q]
            R.append((feats(Y,q),t,[x for x in g if t[0]+.04<x<t[-1]-.04],[d[min(x,len(d)-1)] for x in q]))
    return R
if __name__=='__main__':
    import time;t=time.time()
    A=build(D,TRS);B=build(D,DEVS);print(len(A),len(B),sum(len(a[0]) for a in A),sum(len(b[0]) for b in B),sum(len(b[2]) for b in B),time.time()-t)
    pickle.dump((A,B),open('/tmp/seg.pkl','wb'))
    G=[b[2] for b in B];ng=sum(map(len,G));rng=random.Random(0)
    for tol in(.02,.03):
        tshow(f'all segs {tol}',tscore(G,[b[1][1:-1] for b in B],tol))
        r=ng/sum(len(b[1])-2 for b in B)
        tshow('random segs',tscore(G,[[x for x in b[1][1:-1] if rng.random()<r] for b in B],tol))
        ds=sorted((x for b in B for x in b[3][1:-1]),reverse=True)[ng]
        tshow('strongest change',tscore(G,[[x for x,y in zip(b[1][1:-1],b[3][1:-1]) if y>ds] for b in B],tol))
```

## `a4.py`

```python
from a2 import *
from scipy.fft import dct
mode,K=sys.argv[1],int(sys.argv[2])
def phones(T): return [(x,y,re.sub(r'\d','',p)) for x,y,p in T[1]]
sX={}
for k,X,T in D: sX.setdefault(k.split('-')[0],[]).append(X)
norm={s:(np.concatenate(v).mean(0),np.concatenate(v).std(0)) for s,v in sX.items()}
def build2(spk):
    R=[]
    for k,X,T in D:
        s=k.split('-')[0]
        if s not in spk:continue
        Y,d,st=prep(X);Z=dct((X-norm[s][0])/norm[s][1],norm='ortho',axis=1)[:,:13]
        Z=np.c_[Z];g=gold(T);ph=phones(T);n=len(Z)
        if mode=='goldseg':
            st=[];q=None
            for x,y,p in ph:
                if p in('sil','sp','') and y-x>=.1:
                    if q and len(q)>2:st.append(q)
                    q=None
                else:
                    a,b=int(max(0,(x-.0125)*FS)),int(min(n,(y-.0125)*FS));q=(q or [a]);q.append(max(b,q[-1]+1))
            if q and len(q)>2:st.append(q)
        for q in st:
            q=[min(x,n) for x in q]
            f=[]
            for a,b in zip(q,q[1:]):
                a=min(a,n-1);b=max(b,a+1);L=b-a;th=[a,a+L//3,a+(2*L)//3,b]
                f.append(np.r_[[Z[u:max(v,u+1)].mean(0) for u,v in zip(th,th[1:])]].ravel().tolist()+[1.5*np.log(L)])
            t=[x/FS+.0125 for x in q];lab=[]
            for a,b in zip(t,t[1:]):
                m=(a+b)/2;lab.append(next((p for x,y,p in ph if x<=m<y),'sil'))
            R.append((np.array(f),t,[x for x in g if t[0]+.02<x<t[-1]-.02],lab))
    return R
A=build2(TRS);B=build2(DEVS);G=[b[2] for b in B]
XA=np.concatenate([a[0] for a in A]);C=kmeans(XA[np.random.default_rng(1).choice(len(XA),min(len(XA),25000),False)],K)
f=lambda R:[([int(x) for x in assign(r[0],C)],[0]*(len(r[0])-1)) for r in R]
a,b=f(A),f(B)
la=[l for r in A for l in r[3]];ua=[u for s,_ in a for u in s];ct=collections.Counter(zip(ua,la));top={}
for (u,l),n in ct.most_common():top.setdefault(u,l)
print(mode,K,'units name the right phone',round(100*np.mean([top.get(u)==l for r,(s,_) in zip(B,b) for u,l in zip(s,r[3])]),1))
ng=sum(map(len,G));rng=random.Random(0);r=ng/sum(len(x[1])-2 for x in B)
tshow('  random',tscore(G,[[x for x in q[1][1:-1] if rng.random()<r] for q in B],.03))
def go(a,b,name):
    res=[]
    for wp in(.5,1):
        for th in(-6,-5,-4.5,-4,-3.5,-3,-2.5,-2):
            p,n=model(a,b,p0=.5,ref=1,wp=wp,th=th);z=sum(map(sum,p))/sum(map(len,p))
            res.append((tscore(G,[[x for x,y in zip(q[1][1:-1],pp) if y] for q,pp in zip(B,p)],.03),(wp,th,'rate%.2f'%z)))
    m=[x for x in res if abs(float(x[1][2][4:])-r)<.5*r];m.sort(key=lambda x:-x[0][1][2])
    for rr,k in m[:2]:tshow('  '+name+str(k),rr)
    if not m:print('  no match',[(k,round(q[0][2])) for q,k in res])
go(a,b,'units')
if mode=='goldseg':
  for noise in(0,.1,.2,.3,.5):
    inv=sorted(set(la));R=random.Random(5);nz=lambda RR:[([inv.index(l) if R.random()>noise else R.randrange(len(inv)) for l in r[3]],[0]*(len(r[3])-1)) for r in RR]
    go(nz(A),nz(B),f'phones, {noise:.0%} misheard')
```

## `a6.py`

```python
from ear import *
import soft
from a2 import tscore,tshow,gold
import multiprocessing as mp
def stretches(e,rows,sc,pen,N=8,seed=0):
    out=[];r=np.random.default_rng(seed)
    for k,X,y,T in rows:
        p,g=e.hear(X,sc,pen);S=segs(p);G=gold(T);cur=[]
        for a,b,s in S+[(len(p),len(p)+99,K-1)]:
            if s==K-1 and b-a<10:continue          # short silence: skip (closure)
            if s==K-1:
                if len(cur)>1:
                    w=np.array([g[a:b,:K-1].mean(0)+1e-9 for a,b,_ in cur]);w/=w.sum(1,keepdims=True)
                    t=[.0075+cur[0][0]*FR]+[.0075+(u[1]+v[0])/2*FR for u,v in zip(cur,cur[1:])]+[.0075+cur[-1][1]*FR]
                    out.append((w,np.array([c[2] for c in cur]),t,[x for x in G if t[0]+.03<x<t[-1]-.03]))
                cur=[]
            else:cur.append((a,b,s))
    return out
def job(a):
    tr,te,(np_,dim,sc,pen)=a;e=Ear().fit(feat(tr),np_,dim);return stretches(e,feat(te),sc,pen)
def ev(a,b,G,Ts,name,tol=.03,wps=(1,2),ths=(-6,-5,-4.5,-4,-3.5,-3,-2.5,-2)):
    res=[]
    for wp in wps:
        for th in ths:
            p=soft.model(a,b,th,wp);res.append((tscore(G,[[x for x,y in zip(t[1:-1],q) if y] for t,q in zip(Ts,p)],tol),(wp,th)))
    res.sort(key=lambda x:-x[0][1][2]);tshow('  '+name+str(res[0][1]),res[0][0]);res.sort(key=lambda x:-x[0][0][2]);tshow('    best breaks '+str(res[0][1]),res[0][0]);sys.stdout.flush()
if __name__=='__main__':
    cfg=(900,80,.6,0.);tr=sorted(TRS);J=[(set(tr)-set(tr[i::4]),set(tr[i::4]),cfg) for i in range(4)]+[(set(tr),DEVS,cfg)]
    import os
    with mp.Pool(4) as pool:R=pool.map(job,J,chunksize=1)
    A=sum(R[:4],[]);B=R[4];pickle.dump((A,B),open('/tmp/heard.pkl','wb'))
    G=[b[3] for b in B];Ts=[b[2] for b in B];n=sum(map(len,G));m=sum(len(b[1])-1 for b in B);print(len(A),len(B),'places',m,'words end',n)
    rg=np.random.default_rng(0)
    tshow('random',tscore(G,[[x for x in t[1:-1] if rg.random()<n/m] for t in Ts],.03));tshow('all',tscore(G,[t[1:-1] for t in Ts],.03))
    ev([a[1][:,None] for a in A],[b[1][:,None] for b in B],G,Ts,'best guess')
    for q in(1.,.6,1.6):
        f=lambda R:[(a[0]**q)/(a[0]**q).sum(1,keepdims=True) for a in R]
        ev(soft.draw(f(A),8),soft.draw(f(B),8),G,Ts,f'8 hearings ^{q}')
```

## `a7.py`

```python
from a6 import *
A,B=pickle.load(open(sys.argv[1] if len(sys.argv)>1 else '/tmp/heard.pkl','rb'));G=[b[3] for b in B];Ts=[b[2] for b in B]
f=lambda R,q:[(a[0]**q)/(a[0]**q).sum(1,keepdims=True) for a in R]
SA={};
def one(a):
    N,q,pr,wp,th=a
    if (N,q) not in SA:SA[N,q]=(soft.draw(f(A,q),N),soft.draw(f(B,q),N))
    p=soft.model(*SA[N,q],th,wp,pr);return a,tscore(G,[[x for x,y in zip(t[1:-1],z) if y] for t,z in zip(Ts,p)],.03)
if __name__=='__main__':
    J=eval(sys.argv[2])
    with mp.Pool(4) as pool:
        R={}
        for a,r in pool.imap_unordered(one,J,chunksize=3):R.setdefault(a[:4],[]).append((r,a))
    for k,v in sorted(R.items(),key=lambda x:-max(r[1][2] for r,_ in x[1])):
        r,a=max(v,key=lambda x:x[0][1][2]);r2,a2=max(v,key=lambda x:x[0][0][2]);tshow(str(a),r);print('      best breaks th',a2[-1],round(r2[0][2],1))
```

## `audio.py`

```python
import numpy as np,glob,os,re,pickle
from multiprocessing import Pool
from scipy.io import wavfile
R='/home/user/montrealcorpustools/aligned-librispeech/'
SR=16000;HOP=80;WIN=400   # 5 ms
def mel(n=24):
    m=lambda f:2595*np.log10(1+f/700);im=lambda x:700*(10**(x/2595)-1)
    e=im(np.linspace(m(80),m(7600),n+2));f=np.linspace(0,8000,257)
    return np.array([np.clip(np.minimum((f-a)/(b-a),(c-f)/(c-b)),0,None) for a,b,c in zip(e,e[1:],e[2:])])
M=mel()
def tiers(p):
    t=open(p,encoding='utf8').read().split('item [')[2:];out=[]
    for x in t: out.append([(float(a),float(b),c) for a,b,c in re.findall(r'xmin = ([\d.]+) *\n\s*xmax = ([\d.]+) *\n\s*text = "(.*?)"',x)])
    return out
def one(p):
    k=os.path.basename(p)[:-4];sp=k.split('-')[0];tg=R+f'librispeech_aligned/{sp}/{k}.TextGrid'
    if not os.path.exists(tg):return None
    _,x=wavfile.read(p);x=x.astype(float)/32768;x=np.append(x[0],x[1:]-.97*x[:-1])
    n=(len(x)-WIN)//HOP+1;ix=np.arange(WIN)[None]+HOP*np.arange(n)[:,None]
    P=np.abs(np.fft.rfft(x[ix]*np.hamming(WIN),512))**2
    return k,np.log(P@M.T+1e-8).astype(np.float32),tiers(tg)
if __name__=='__main__':
    fs=sorted(glob.glob(R+'librispeech_test_clean/*/*.wav'))
    with Pool(4) as pool: D=[d for d in pool.imap(one,fs,chunksize=20) if d]
    pickle.dump(D,open('/tmp/audio.pkl','wb'));print(len(fs),len(D),D[0][2],D[0][1].shape)
```

## `base.py`

```python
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
```

## `c1.py`

```python
from ear import *
C=pickle.load(open('/tmp/cells.pkl','rb'))
def al(rows):
    o=[]
    for k,X,y,T in rows:
        t,c,d=C[k];q=np.arange(len(y))*10+12.5;i=np.clip(np.searchsorted(t,q-5),0,len(t)-1);o.append((k,X,y,T,c[i],d[i]))
    return o
TR=al(feat(TRS));DV=al(feat(DEVS))
N=np.ones((2500,K))*.05
for k,X,y,T,c,d in TR:np.add.at(N,(c,y[:,None]),1)
N*=1;P=N/N.sum(1,keepdims=True);pr=N.sum(0)/N.sum();L=np.log(P/pr)
if __name__=='__main__':
    for s in(.1,.2,.4,1):
        a=np.concatenate([((s*L[c].sum(1)+np.log(pr)).argmax(1)==y)[y!=K-1] for k,X,y,T,c,d in DV]);print('cells by counting, scale',s,'frames',a.mean().round(3))
    g=lambda R:[(k,np.c_[X,L[c].mean(1)].astype(np.float32),y,T) for k,X,y,T,c,d in R]
    h=lambda R:[(k,np.c_[L[c].mean(1)[np.clip(np.arange(len(y))[:,None]+np.array([-8,-4,0,4,8]),0,len(y)-1)].reshape(len(y),-1)].astype(np.float32),y,T) for k,X,y,T,c,d in R]
    for name,m in(('cells',h),('both',g),('mine',lambda R:[r[:4] for r in R])):
        A,B=m(TR),m(DV);e=Ear().fit(A,384,70)
        er=nn=ok=tot=0
        for k,X,y,T in B[::12]:
            p,_=e.hear(X,.6,0.);q=[s for _,_,s in segs(p) if s!=K-1];r=[ix[z] for _,_,z in lab(T) if z!='sil'];er+=edit(r,q);nn+=len(r);w=y!=K-1;ok+=(p[w]//3==y[w]).sum();tot+=w.sum()
        print(name,f'sound error {er/nn:.3f} frames {ok/tot:.3f}',flush=True)
```

## `d1.py`

```python
import sys,pickle,numpy as np,numba as nb,multiprocessing as mp
from numba.typed import Dict
from numba import types
import soft
from neurogenesis.listening.recordings_benchmark import score
L,T=pickle.load(open('/tmp/rb_taught.pkl','rb'));ix={}
def W(R):
    o=[]
    for s in R:
        w=np.zeros((len(s.stretch.sounds),64))
        for i,d in enumerate(s.stretch.sounds):
            for k,v in d.items():w[i,ix.setdefault(k,len(ix))]=v
        o.append(w)
    return o
WL,WT=W(L),W(T)
dur=lambda R:[np.diff(s.stretch.edges) for s in R];bg=lambda R:[np.array([ix.setdefault(g,len(ix)) for g in s.stretch.guess]) for s in R]
DL,DT,BL,BT=dur(L),dur(T),bg(L),bg(T)
ad,ab=np.concatenate(DL),np.concatenate(BL)
Q={g:np.quantile(ad[ab==g],[.2,.4,.6,.8]) for g in np.unique(ab)}
cl=lambda D,B:[np.array([np.searchsorted(Q[g],x) if g in Q else 2 for x,g in zip(d,b)]) for d,b in zip(D,B)]
CL,CT=cl(DL,BL),cl(DT,BT)
@nb.njit(cache=True)
def run(S,LEN,off,W,cnt,th,burn,learn,out,pr,bi,uni,wp,wl,LB,LF):
    N=S.shape[1];it=1.0/N;NT=0.
    for x in uni:NT+=uni[x]
    ks=np.zeros((N,6),np.int64);m=np.zeros(N,np.int64)
    for u in range(len(off)-1):
        s=S[off[u]:off[u+1]];l=LEN[off[u]:off[u+1]];n=len(s)
        for i in range(0,n+1):
            z=0.
            for h in range(N):
                q=0
                for side in range(2):
                    key=np.int64(0);p=.5
                    for k in range(1,4):
                        j=i-k if side==0 else i+k-1
                        if j<0 or j>=n:break
                        key=key*256+s[j,h];kk=(key*8+k)*2+side
                        if kk in cnt:p=W[kk]/cnt[kk]
                        elif learn:cnt[kk]=pr;W[kk]=pr*p
                        else:break
                        ks[h,q]=kk;q+=1
                    z+=it*np.log(p/(1-p))
                m[h]=q
                if i>0 and i<n:
                    a=s[i-1,h];b=s[i,h]
                    z-=it*wp*np.log((bi.get(a*256+b,0.)+.1)*(NT+1)/((uni.get(a,0.)+1)*(uni.get(b,0.)+1)))
            G=np.log(LB.sum()/LF.sum())
            if i>0 and i<n:
                z+=wl[0]*(np.log(LB[0,l[i-1]]/LF[0,l[i-1]])-np.log(LB[0].sum()/LF[0].sum()))+wl[1]*(np.log(LB[1,l[i]]/LF[1,l[i]])-np.log(LB[1].sum()/LF[1].sum()))
            pause=(i==0 or i==n)
            br=1 if pause else int(z>th and (not learn or u>burn))
            if not pause:out[off[u]+i]=br
            if learn:
                if i>0:
                    if br:LB[0,l[i-1]]+=1
                    else:LF[0,l[i-1]]+=1
                if i<n:
                    if br:LB[1,l[i]]+=1
                    else:LF[1,l[i]]+=1
                for h in range(N):
                    for q in range(m[h]):cnt[ks[h,q]]+=it;W[ks[h,q]]+=it*br
                    if i<n:
                        x=s[i,h];uni[x]=uni.get(x,0.)+it
                        if i>0:
                            k=s[i-1,h]*256+x;bi[k]=bi.get(k,0.)+it
                if i<n:NT+=1
F=types.float64;I=types.int64
def model(N,th,wp,wl,pr=2.,rep=1):
    A,B=soft.draw(WL,N),soft.draw(WT,N);pk=lambda X:(np.concatenate(X).astype(np.int64),np.cumsum([0]+[len(x) for x in X]))
    D1,C,bi,uni=[Dict.empty(I,F) for _ in range(4)];A,B=pk(A*rep),pk(B);LB,LF=np.ones((2,5)),np.ones((2,5))
    for X,l,le in((A,CL*rep,True),(B,CT,False)):
        o=np.zeros(len(X[0])+1,np.int64);run(X[0],np.concatenate(l),X[1],D1,C,float(th),500,le,o,pr,bi,uni,wp,np.array(wl,float),LB,LF)
    return score(T,[list(o[B[1][i]+1:B[1][i+1]]) for i in range(len(B[1])-1)]),(LB/LF).round(2).tolist()
def go(a):return a,model(*a)
if __name__=='__main__':
    J=eval(sys.argv[1]);R={}
    with mp.Pool(4) as p:
        for a,(r,l) in p.imap_unordered(go,J):R.setdefault((a[0],)+a[2:],[]).append((r['words'],r['breaks'],a[1],r['breaks_right'],r['breaks_found'],l))
    for k,v in sorted(R.items(),key=lambda x:-max(x[1])[0]):b=max(v);print(k,[round(x,1) for x in b[:5]],'best breaks',round(max(x[1] for x in v),1),b[5] if k[2]!=(0,0) else '')
```

## `d2.py`

```python
from d1 import *
from neurogenesis.listening.speech import said_to_babies
KL=dict(zip("iIEe@acoUuRx^YWO","IY IH EH EY AE AA AO OW UH UW ER AH AH AY AW OY".split()))|dict(zip("ptkbdgCJsSzZfTvDhnmGlrwyj","P T K B D G CH JH S SH Z ZH F TH V DH HH N M NG L R W Y Y".split()))
def pre(N,n):
    o=[]
    for h in said_to_babies('sound')[:n]:
        a=np.array([ix[KL[x]] for x in h.sounds]);o.append(np.repeat(a[:,None],N,1))
    return o
def m2(N,th0,th,wp,npre,rep=1,burn=500):
    A,B=soft.draw(WL,N),soft.draw(WT,N);P=pre(N,npre) if npre else []
    pk=lambda X:(np.concatenate(X).astype(np.int64),np.cumsum([0]+[len(x) for x in X]))
    D,C,bi,uni=[Dict.empty(I,F) for _ in range(4)];LB,LF=np.ones((2,5)),np.ones((2,5));z=np.zeros(2)
    seq=([(P,th0,500,True)] if P else [])+[(A,th,-1 if P else 500,True)]*rep+[(B,th,0,False)]
    for X,h,bu,le in seq:
        X=pk(X);o=np.zeros(len(X[0])+1,np.int64);run(X[0],np.zeros(len(X[0]),np.int64),X[1],D,C,float(h),bu,le,o,2.,bi,uni,wp,z,LB,LF)
    return score(T,[list(o[X[1][i]+1:X[1][i+1]]) for i in range(len(X[1])-1)])
def go2(a):return a,m2(*a)
if __name__=='__main__':
    J=[(8,-2.1,th,wp,n,rep) for n,rep in((0,1),(0,2),(0,3),(20000,0),(20000,1),(20000,2)) for wp in(1.,2.) for th in(-4.5,-4.,-3.6,-3.2,-2.8,-2.4,-2.)];R={}
    with mp.Pool(4) as p:
        for a,r in p.imap_unordered(go2,J):R.setdefault(a[3:],[]).append((r['words'],r['breaks'],a[2],r['breaks_right'],r['breaks_found']))
    for k,v in sorted(R.items(),key=lambda x:-max(x[1])[0]):print(k,[round(x,1) for x in max(v)],'best breaks',round(max(x[1] for x in v),1))
```

## `d3.py`

```python
import d2
from d2 import *
import cmudict,re,random
from neurogenesis.listening.benchmark import puddle
from neurogenesis.listening.recordings_benchmark import _as_heard
from neurogenesis.listening.speech import Heard
def chi():
    d=cmudict.dict();o=[]
    for l in open('/home/user/phueb/BabyBERTa/data/corpora/aochildes.txt'):
        ws=[w for w in l.lower().split() if any(c.isalpha() for c in w)]
        if ws and all(w in d for w in ws):
            o.append([[re.sub(r'\d','',p) for p in d[w][0]] for w in ws])
    r=random.Random(0);bl=[o[i:i+200] for i in range(0,len(o),200)];r.shuffle(bl);return [x for b in bl for x in b]
CH=chi() if __name__=='__main__' or True else 0
def pre(N,n): return [np.repeat(np.array([ix.setdefault(p,len(ix)) for w in u for p in w])[:,None],N,1) for u in CH[:n]]
d2.pre=pre
if __name__=='__main__':
    print(len(CH))
    J=[(4,t0,th,wp,n,2) for n in(30000,150000) for t0 in(-2.1,-2.6) for wp in(1.,2.) for th in(-3.,-2.5,-2.,-1.5,-1.,-.5)];R={}
    with mp.Pool(4) as p:
        for a,r in p.imap_unordered(go2,J):R.setdefault((a[1],)+a[3:],[]).append((r['words'],r['breaks'],a[2],r['breaks_right'],r['breaks_found']))
    for k,v in sorted(R.items(),key=lambda x:-max(x[1])[0]):print(k,[round(x,1) for x in max(v)],'best breaks',round(max(x[1] for x in v),1),flush=True)
    for n in(0,30000):
        h=[Heard(tuple(p for w in u for p in w),()) for u in CH[:n]];r=score(T,puddle(h+_as_heard(L),_as_heard(T),2));print('puddle',n,r)
```

## `dp.py`

```python
import subprocess,sys,time
from ev import *
def dpseg(lv,ngram,its,tr,dv,seed=1,tag=''):
    sy={};c=lambda x:chr(sy.setdefault(x,len(sy)+0x4e00) if lv=='syl' else ord(x))
    for n,X in(('t',tr),('d',dv)):
        open(f'/tmp/dp/{lv}{ngram}{tag}.{n}','w',encoding='utf8').write(''.join(' '.join([''.join(c(x) for x in s)])+'\n' for s,_ in X))
    f=f'/tmp/dp/{lv}{ngram}{tag}';a=['--b1','3000','--b2','100'] if ngram==2 else ['--b1','20']
    r=subprocess.run(['/tmp/dp/dpseg','--data-file',f+'.t','--eval-file',f+'.d','-o',f+'.o','--ngram',str(ngram),'--a1','0','--a2','0',*a,'--estimator','T','--mode','batch','--burnin-iterations',str(its),'--anneal-iterations',str(its),'--anneal-start-temperature','10','--anneal-a','10','--hypersamp-ratio','0','--init-pboundary','0.5','--eval-maximize','1','--randseed',str(seed),'-d','0'],capture_output=True,text=True)
    out=open(f+'.o',encoding='utf8').read().strip('\n').split('\n')
    P=[]
    if len(out)<len(dv): return r.stderr[-500:]+r.stdout[-500:]
    for l,(s,b) in zip(out[-len(dv):],dv):
        p=[]
        for w in l.split(): p+=[0]*(len(w)-1)+[1]
        P.append(p[:-1]); assert len(p)==len(s),(l,s)
    return P
if __name__=='__main__':
    lv,ng,its=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);t=time.time()
    P=dpseg(lv,ng,its,items(lv,TR),items(lv,DV))
    if isinstance(P,str):print(P)
    else:show(f'dpseg {lv} {ng}gram {its}it {time.time()-t:.0f}s',score(items(lv,DV),P))
```

## `dpf.py`

```python
# Goldwater's Bayesian segmenter (dpseg from bootphon/wordseg) on exactly what the fresh brains heard and were tested on
import sys,json
from multiprocessing import Pool
from dp import dpseg
from neurogenesis.listening.benchmark import speech_for,score
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS,FINAL_SEEDS
def f(j):
    s,ng,seed,final=j
    if s.startswith('sounds read'):raise SystemExit
    L,T,_=speech_for(s,seed,final);lv='syl' if s.startswith('syl') else 'pho'
    P=dpseg(lv,ng,100,[(h.sounds,0) for h in L],[(h.sounds,h.ends) for h in T],seed,f'_{seed}')
    return j,P if isinstance(P,str) else score(T,P)
if __name__=='__main__':
    final='--final' in sys.argv;S=FINAL_SEEDS if final else DEV_SEEDS;A,B='syllables to babies','sounds to babies'
    J=[(B,2,s,final) for s in S[:4]]+[(x,1,s,final) for x in(A,B) for s in S]+[(A,2,s,final) for s in S[:4]]
    R=[]
    with Pool(4) as p:
        for j,r in p.imap_unordered(f,J,chunksize=1):
            R.append([j,r]);print(j,r,flush=True);json.dump(R,open('dpseg_%s.json'%('final' if final else 'dev'),'w'))
```

## `ear.py`

```python
import numba as nb
import numpy as np,pickle,re,time,sys
from scipy.fft import dct
from a1 import D,TRS,DEVS,FIN
def lab(T): return [(x,y,'sil' if p in('sil','sp','','spn') else re.sub(r'\d','',p)) for x,y,p in T[1]]
inv=sorted({p for k,X,T in D for _,_,p in lab(T)}-{'sil'})+['sil'];ix={p:i for i,p in enumerate(inv)};K=len(inv)
FR=.01
def feat(spk):
    sX={}
    for k,X,T in D:
        s=k.split('-')[0]
        if s in spk:sX.setdefault(s,[]).append((k,X[::2],T))
    out=[]
    for s,v in sX.items():
        C=[dct(X,norm='ortho',axis=1)[:,:16] for _,X,_ in v];A=np.concatenate(C);m,sd=A.mean(0),A.std(0)
        for (k,X,T),c in zip(v,C):
            c=(c-m)/sd;n=len(c);t=np.arange(n)*FR+.0125
            idx=np.clip(np.arange(n)[:,None]+np.array([-10,-7,-5,-3,-2,-1,0,1,2,3,5,7,10]),0,n-1)
            y=np.full(n,K-1)
            for a,b,p in lab(T):y[(t>=a)&(t<b)]=ix[p]
            out.append((k,c[idx].reshape(n,-1).astype(np.float32),y,T))
    return out
def km(X,k,r,it=8):
    C=X[r.choice(len(X),k,False)].copy()
    for _ in range(it):
        a=((C**2).sum(1)-2*X@C.T).argmin(1)
        for c in range(k):
            m=a==c
            if m.any():C[c]=X[m].mean(0)
    return C,np.bincount(a,minlength=k)/len(X)
class Ear:
    def fit(e,TR,nproto=48,dim=40,seed=0):
        r=np.random.default_rng(seed);X=np.concatenate([a[1] for a in TR]);y=np.concatenate([a[2] for a in TR])
        # three thirds of each sound as sub-classes
        y3=np.concatenate([e.thirds(a[2]) for a in TR]);e.pr=np.bincount(y,minlength=K)/len(y)
        mu=np.array([X[y3==c].mean(0) if (y3==c).any() else X.mean(0) for c in range(3*K)]);n=np.bincount(y3,minlength=3*K)
        Sw=np.zeros((X.shape[1],)*2)
        for c in range(3*K):
            if n[c]:Z=X[y3==c]-mu[c];Sw+=Z.T@Z
        Sw/=len(X);Sw+=1e-2*np.eye(len(Sw));L=np.linalg.inv(np.linalg.cholesky(Sw))
        M=(mu-X.mean(0))@L.T;U,s,Vt=np.linalg.svd(M*np.sqrt(n[:,None]/len(X)),full_matrices=False);e.W=(Vt[:dim]@L).T.astype(np.float32)
        Z=X@e.W;e.C=[];e.lw=[];e.own=[]
        for c in range(3*K):
            i=np.flatnonzero(y3==c)
            if len(i)<nproto:continue
            if len(i)>12000:i=r.choice(i,12000,False)
            C,w=km(Z[i],nproto//3,r);e.C.append(C);e.lw.append(np.log(w+1e-6));e.own+=[c]*len(C)
        e.C=np.concatenate(e.C);e.lw=np.concatenate(e.lw);e.own=np.array(e.own)
        # chance of one third/sound following another, per frame
        A=np.ones((3*K,3*K))*1e-3
        for a in TR:
            t=e.thirds(a[2]);np.add.at(A,(t[:-1],t[1:]),1)
        e.A=np.log(A/A.sum(1,keepdims=True));return e
    @staticmethod
    def thirds(y):
        o=np.zeros(len(y),int);i=0
        while i<len(y):
            j=i
            while j<len(y) and y[j]==y[i]:j+=1
            o[i:j]=y[i]*3+np.minimum((np.arange(j-i)*3)//(j-i),2);i=j
        return o
    def ll(e,X,sc=.6):
        Z=X@e.W;d=-.5*((Z**2).sum(1)[:,None]-2*Z@e.C.T+(e.C**2).sum(1))+e.lw
        o=np.full((len(X),3*K),-1e3,np.float64)
        for c in np.unique(e.own):
            m=e.own==c;q=d[:,m];mx=q.max(1);o[:,c]=mx+np.log(np.exp(q-mx[:,None]).sum(1))
        return sc*o
    def hear(e,X,sc=.6,pen=0.):
        """forward-backward: weight of every sound at every frame, and best path"""
        A=e.A.copy();off=np.arange(3*K)//3;A=np.where(off[:,None]!=off[None],A+pen,A)
        p,g=fb(e.ll(X,sc),A);return p,g.reshape(len(X),K,3).sum(2)
@nb.njit(cache=True,fastmath=False)
def fb(o,A):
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
    E=np.exp(A);ET=E.T.copy();f=np.zeros((n,m));b=np.ones((n,m));O=np.zeros((n,m))
    for t in range(n):O[t]=np.exp(o[t]-o[t].max())
    f[0]=O[0]/O[0].sum()
    for t in range(1,n):
        f[t]=(ET@f[t-1])*O[t];f[t]/=f[t].sum()
    for t in range(n-2,-1,-1):
        b[t]=E@(O[t+1]*b[t+1]);b[t]/=b[t].sum()
    g=f*b
    for t in range(n):g[t]/=g[t].sum()
    return p,g
def segs(p):
    """runs of the path: (start, end, sound)"""
    o=[];i=0;n=len(p)
    while i<n:
        j=i+1
        while j<n and p[j]//3==p[i]//3 and p[j]%3>=p[j-1]%3:j+=1
        o.append((i,j,p[i]//3));i=j
    return o
def edit(a,b):
    d=np.arange(len(b)+1)
    for i,x in enumerate(a,1):
        pr=d.copy();d[0]=i
        for j,y in enumerate(b,1):d[j]=min(pr[j]+1,d[j-1]+1,pr[j-1]+(x!=y))
    return d[-1]
if __name__=='__main__':
    t=time.time();TR=feat(TRS);DV=feat(DEVS);print('feat',time.time()-t,flush=True)
    e=Ear().fit(TR,int(sys.argv[1]) if len(sys.argv)>1 else 48);print('fit',time.time()-t,flush=True)
    pickle.dump(e.__dict__,open('/tmp/ear.pkl','wb'))
    for sc,pen in((.3,0),(.3,-1),(.15,0),(.6,-2)):
        er=nn=ok=tot=0;w=0
        for k,X,y,T in DV[::12]:
            p,g=e.hear(X,sc,pen);h=[s for _,_,s in segs(p) if s!=K-1];r=[ix[q] for _,_,q in lab(T) if q!='sil'];er+=edit(r,h);nn+=len(r)
            m=y!=K-1;ok+=(p[m]//3==y[m]).sum();tot+=m.sum();w+=g[np.flatnonzero(m),y[m]].sum()
        print(sc,pen,f'sound error {er/nn:.3f} frames {ok/tot:.3f} weight {w/tot:.3f}',time.time()-t,flush=True)
```

## `ev.py`

```python
import random,collections
from load import load
U=load()
def items(level,us):
    out=[]
    for u in us:
        s=[];b=[]
        for w in u:
            units = list(w) if level=='syl' else list(''.join(w).replace('.',''))
            s+=units; b+=[0]*(len(units)-1)+[1]
        out.append((s,b[:-1]))
    return out
def score(its,preds):
    tp=pp=gg=btp=bp=bg=0; L=collections.Counter();G=set();
    for (s,b),p in zip(its,preds):
        def sp(b):
            r=[];a=0
            for i,x in enumerate(b):
                if x: r.append((a,i+1));a=i+1
            r.append((a,len(s)));return r
        A=sp(b);B=sp(p);SA=set(A)
        tp+=sum(x in SA for x in B);pp+=len(B);gg+=len(A)
        btp+=sum(x and y for x,y in zip(b,p));bp+=sum(p);bg+=sum(b)
        for i,j in A:G.add(tuple(s[i:j]))
        for i,j in B:L[tuple(s[i:j])]+=1
    f=lambda t,p,g:(100*t/max(p,1),100*t/max(g,1),200*t/max(p+g,1))
    lt=len(G&set(L))
    return dict(tok=f(tp,pp,gg),bnd=f(btp,bp,bg),lex=f(lt,len(L),len(G)))
def show(name,r): print(f"{name:34s} tokF {r['tok'][2]:5.1f} (P{r['tok'][0]:.0f} R{r['tok'][1]:.0f})  bndF {r['bnd'][2]:5.1f} (P{r['bnd'][0]:.0f} R{r['bnd'][1]:.0f})  lexF {r['lex'][2]:5.1f}",flush=True)
TR,DV=U[:20000],U[20000:24000]
```

## `h.py`

```python
# Linear Hebbian cues, constant rate, chunk-so-far cue, sequential decisions
from ev import *
import numpy as np, numba as nb, sys, itertools
from numba.typed import Dict
from numba import types
KT=nb.int64
@nb.njit(cache=True)
def run(S,off,W,cnt,lr,lrmin,g,th,wt,burn,learn,out,H,prior,usechunk):
    # S sounds 1..63; W dict key->w (value in [0,1], start prior)
    for u in range(len(off)-1):
        s=S[off[u]:off[u+1]];n=len(s);a=0
        ks=np.zeros(H,np.int64)
        for i in range(1,n+1):
            m=0
            key=np.int64(0)
            for k in range(1,4):
                if i-k>=0:
                    key=key*64+s[i-k]; ks[m]=(key*8+k)*2;m+=1
            if i<n:
                key=np.int64(0)
                for k in range(1,4):
                    if i+k<=n:
                        key=key*64+s[i+k-1]; ks[m]=(key*8+k)*2+1;m+=1
            if usechunk and i-a<=9:
                key=np.int64(0)
                for j in range(a,i): key=key*64+s[j]
                ks[m]=(key*8+7)*2 if (i-a)<=9 else 0;m+=1
            z=0.;
            for q in range(m):
                k=(ks[q]//2)%8
                z+=g[k]*(2*W.get(ks[q],prior)-1)*1.0
            br=1 if i==n else int(z>th and (not learn or u>burn))
            if i<n: out[off[u]+i]=br
            if learn:
                t=1. if i==n else br*wt
                for q in range(m):
                    c=cnt.get(ks[q],0)+1;cnt[ks[q]]=c
                    w=W.get(ks[q],prior); r=max(lrmin,lr/c) ;W[ks[q]]=w+min(r,1.)*(t-w)
            if br:a=i
        if learn:   # onsets after the pause
            key=np.int64(0)
            for k in range(1,4):
                if k<=n:
                    key=key*64+s[k-1];q=(key*8+k)*2+1
                    c=cnt.get(q,0)+1;cnt[q]=c;w=W.get(q,prior);r=max(lrmin,lr/c);W[q]=w+min(r,1.)*(1-w)
def pack(its,sy):
    S=np.array([sy.setdefault(x,len(sy)+1) for s,_ in its for x in s],dtype=np.int64)
    return S,np.cumsum([0]+[len(s) for s,_ in its])
def model(tr,dv,g,th,wt=1.,lr=1.,lrmin=.02,prior=.3,burn=500,chunk=True):
    sy={};A=pack(tr,sy);B=pack(dv,sy)
    W=Dict.empty(types.int64,types.float64);C=Dict.empty(types.int64,types.int64)
    g=np.array(g+[0]*(8-len(g)),float) if len(g)<8 else np.array(g,float)
    o=np.zeros(len(A[0])+1,np.int64);run(*A,W,C,lr,lrmin,g,th,wt,burn,True,o,8,prior,chunk)
    o=np.zeros(len(B[0])+1,np.int64);run(*B,W,C,lr,lrmin,g,th,wt,burn,False,o,8,prior,chunk)
    return [list(o[B[1][i]+1:B[1][i+1]]) for i in range(len(dv))],len(W)
if __name__=='__main__':
    tr=items('pho',TR);dv=items('pho',DV)
    R=[]
    for c,(g2,g3),lrmin,lr,prior,th in itertools.product((0,1.,2.),((1,1),(1,2),(2,3)),(.02,.1),(1.,0.),(.3,),(-1.5,-.5,0,.5,1.5)):
        p,n=model(tr,dv,[0,1,g2,g3,0,0,0,c],th,lr=lr,lrmin=lrmin,prior=prior,chunk=c>0)
        r=score(dv,p);R.append((r['tok'][2],c,g2,g3,lrmin,lr,prior,th,n,r))
    R.sort(key=lambda x:-x[0])
    for x in R[:14]+R[14::20]:show(str(x[1:9]),x[9])
```

## `lb.py`

```python
from ev import *
import numpy as np, numba as nb, sys, itertools
from numba.typed import Dict
from numba import types
from h import pack
@nb.njit(cache=True)
def run(S,off,W,cnt,lrmin,g,gc,th,wt,burn,learn,out,p0,pr,longest,backoff,bi,uni,wp,ref):
    G=np.log(p0/(1-p0));N=0.
    for x in uni:N+=uni[x]
    ks=np.zeros(8,np.int64);side=np.zeros(8,np.int64);ps=np.zeros(8);od=np.zeros(8,np.int64)
    for u in range(len(off)-1):
        s=S[off[u]:off[u+1]];n=len(s);a=0
        for i in range(0,n+1):
            m=0
            key=np.int64(0)
            for k in range(1,4):
                if i-k>=0:
                    key=key*256+s[i-k]; ks[m]=(key*8+k)*2;side[m]=0;od[m]=k;m+=1
            if i==n and n-a<=9 and gc>0 or (i>a and i-a<=9 and gc>0):
                key=np.int64(0)
                for j in range(a,i): key=key*256+s[j]
                ks[m]=(key*8+7)*2;side[m]=2;od[m]=0;m+=1
            key=np.int64(0)
            for k in range(1,4):
                if i+k<=n:
                    key=key*256+s[i+k-1]; ks[m]=(key*8+k)*2+1;side[m]=1;od[m]=k;m+=1
            z=0.;prev=-1;p=p0
            for q in range(m):
                if side[q]!=prev:p=p0
                if ref and side[q]!=2:
                    if ks[q] in cnt: p=W[ks[q]]/cnt[ks[q]]
                    elif learn: cnt[ks[q]]=pr;W[ks[q]]=pr*p
                    ps[q]=np.log(p/(1-p))-G;prev=side[q]
                    continue
                c=cnt.get(ks[q],0.)
                prior=p if backoff else p0
                p=(W.get(ks[q],0.)+pr*prior)/(c+pr)
                ps[q]=np.log(p/(1-p))-G
                prev=side[q]
            for q in range(m):
                if side[q]==2: z+=gc*ps[q]
                elif longest:
                    if q==m-1 or side[q+1]!=side[q]: z+=ps[q]
                else: z+=g[od[q]]*ps[q]
            if i>0 and i<n and wp>0:
                k=s[i-1]*256+s[i]
                z-=wp*np.log((bi.get(k,0.)+.1)*(N+1)/((uni.get(s[i-1],0.)+1)*(uni.get(s[i],0.)+1)))
            pause=(i==0 or i==n)
            br=1 if pause else int(z>th and (not learn or u>burn))
            if 0<i<n: out[off[u]+i]=br
            if learn:
                t=1. if pause else br*wt
                for q in range(m):
                    c=cnt.get(ks[q],0.);w=W.get(ks[q],0.)
                    if lrmin>0 and c>=1/lrmin: f=1-lrmin;c*=f;w*=f
                    cnt[ks[q]]=c+1;W[ks[q]]=w+t
                if i<n:
                    uni[s[i]]=uni.get(s[i],0.)+1;N+=1
                    if i>0:k=s[i-1]*256+s[i];bi[k]=bi.get(k,0.)+1
            if br:a=i
F=types.float64;I=types.int64
def model(tr,dv,g=(1,1,1),gc=0.,th=0.,wt=1.,lrmin=0.,p0=.3,pr=2.,burn=500,longest=True,backoff=True,wp=0.,ref=0):
    sy={};A=pack(tr,sy);B=pack(dv,sy);W,C,bi,uni=[Dict.empty(I,F) for _ in range(4)];g=np.array([0,*g],float)
    for X,L in((A,True),(B,False)):
        o=np.zeros(len(X[0])+1,np.int64);run(*X,W,C,lrmin,g,float(gc),float(th),float(wt),burn,L,o,p0,float(pr),longest,backoff,bi,uni,float(wp),ref)
    return [list(o[B[1][i]+1:B[1][i+1]]) for i in range(len(dv))],len(C)
def grid(tr,dv,base,**kw):
    R=[]
    for v in itertools.product(*kw.values()):
        k=dict(zip(kw,v));p,n=model(tr,dv,**{**base,**k});R.append((score(dv,p),k,n))
    R.sort(key=lambda x:-x[0]['tok'][2]);return R
if __name__=='__main__':
    tr=items('pho',TR);dv=items('pho',DV)
    for base,kw in [({},dict(gc=(0,.5,1),p0=(.15,.3),th=(-1,0,1),lrmin=(0,.01))),
      (dict(longest=False),dict(backoff=(False,),g=((.3,.5,.7),(0,.5,1),(.5,.5,.5)),gc=(0,.5,1),th=(-1,0,1),p0=(.15,.3))),
      (dict(backoff=False),dict(gc=(0,.5),th=(-1,0,1),p0=(.15,.3),pr=(.5,2))) ]:
        R=grid(tr,dv,base,**kw)
        for r,k,n in R[:6]+R[6::12]:show(str(list(k.values()))+str(n),r)
        print(list(kw))
```

## `load.py`

```python
import re,collections
P='/home/user/alecristia/cdswordseg/algoComp/algos/phillips-pearl2014/syllable-conversion/original/'
def load():
    d={}
    for l in open(P+'unicode-dict.txt',encoding='utf8'):
        l=l.rstrip('\n')
        if '\t' in l:
            a,b=l.split('\t'); d[b]=a
    U=[]
    for l in open(P+'brent9mos-unicode.txt',encoding='utf8'):
        ws=l.rstrip('\n').split(' ')
        U.append([[d.get(c,'?') for c in w] for w in ws if w])
    return U
if __name__=='__main__':
    U=load(); K=[l.split() for l in open(P+'brent9mos-klatt.txt')]
    print(len(U),len(K),U[:3],K[:3])
    bad=[(u,k) for u,k in zip(U,K) if [''.join(w).replace('.','') for w in u]!=[w.replace('/','').replace('.','') for w in k]]
    print(len(bad),bad[:8])
    ns=collections.Counter(len(w) for u in U for w in u); print(ns)
    print('empty',sum(not u for u in U), collections.Counter(c for u in U for w in u for s in w for c in s))
```

## `output.txt`

```text
auto 50 units name the right phone 32.0
  random                             bnd P24.1 R24.0 F24.1   tok F6.7
  units(1, -4, 'rate0.28')           bnd P26.6 R28.7 F27.6   tok F6.7
  units(0.5, -4, 'rate0.24')         bnd P26.9 R24.9 F25.9   tok F6.0
auto 100 units name the right phone 34.0
  random                             bnd P24.1 R24.0 F24.1   tok F6.7
  units(0.5, -4, 'rate0.30')         bnd P26.6 R31.2 F28.7   tok F6.6
  units(1, -3.5, 'rate0.21')         bnd P27.5 R21.8 F24.3   tok F5.5
goldseg 50 units name the right phone 32.0
  random                             bnd P26.9 R26.8 F26.8   tok F6.2
  units(0.5, -4.5, 'rate0.27')       bnd P39.2 R41.1 F40.1   tok F12.7
  units(1, -4.5, 'rate0.32')         bnd P36.3 R45.9 F40.6   tok F12.2
  phones, 0% misheard(1, -4, 'rate0.31') bnd P65.0 R78.6 F71.2   tok F43.0
  phones, 0% misheard(1, -3.5, 'rate0.21') bnd P77.6 R63.1 F69.6   tok F41.5
  phones, 10% misheard(0.5, -4, 'rate0.30') bnd P55.2 R66.3 F60.2   tok F30.3
  phones, 10% misheard(1, -4, 'rate0.35') bnd P51.7 R70.9 F59.8   tok F28.8
  phones, 20% misheard(0.5, -4, 'rate0.36') bnd P44.8 R64.5 F52.9   tok F22.0
  phones, 20% misheard(0.5, -3.5, 'rate0.16') bnd P61.4 R38.9 F47.6   tok F20.1
  phones, 30% misheard(0.5, -4, 'rate0.34') bnd P40.6 R55.0 F46.7   tok F16.5
  phones, 30% misheard(1, -3.5, 'rate0.16') bnd P50.3 R31.8 F39.0   tok F13.9
  phones, 50% misheard(1, -3.5, 'rate0.18') bnd P35.7 R25.0 F29.4   tok F8.4
  phones, 50% misheard(0.5, -3.5, 'rate0.14') bnd P37.1 R21.3 F27.0   tok F7.7
goldseg 100 units name the right phone 35.1
  random                             bnd P26.9 R26.8 F26.8   tok F6.2
  units(0.5, -4.5, 'rate0.36')       bnd P35.2 R50.2 F41.4   tok F12.2
  units(1, -4, 'rate0.23')           bnd P40.3 R36.8 F38.4   tok F11.9
  phones, 0% misheard(1, -4, 'rate0.31') bnd P65.0 R78.6 F71.2   tok F43.0
  phones, 0% misheard(1, -3.5, 'rate0.21') bnd P77.6 R63.1 F69.6   tok F41.5
  phones, 10% misheard(0.5, -4, 'rate0.30') bnd P55.2 R66.3 F60.2   tok F30.3
  phones, 10% misheard(1, -4, 'rate0.35') bnd P51.7 R70.9 F59.8   tok F28.8
  phones, 20% misheard(0.5, -4, 'rate0.36') bnd P44.8 R64.5 F52.9   tok F22.0
  phones, 20% misheard(0.5, -3.5, 'rate0.16') bnd P61.4 R38.9 F47.6   tok F20.1
  phones, 30% misheard(0.5, -4, 'rate0.34') bnd P40.6 R55.0 F46.7   tok F16.5
  phones, 30% misheard(1, -3.5, 'rate0.16') bnd P50.3 R31.8 F39.0   tok F13.9
  phones, 50% misheard(1, -3.5, 'rate0.18') bnd P35.7 R25.0 F29.4   tok F8.4
  phones, 50% misheard(0.5, -3.5, 'rate0.14') bnd P37.1 R21.3 F27.0   tok F7.7
```

## `soft.py`

```python
import numpy as np, numba as nb
from numba.typed import Dict
from numba import types
@nb.njit(cache=True)
def run(S,off,W,cnt,lrmin,th,burn,learn,out,pr,bi,uni,wp,smooth):
    # S: (positions, N hearings). evidence = mean over hearings
    N=S.shape[1];it=1.0/N;NT=0.
    for x in uni:NT+=uni[x]
    ks=np.zeros((N,6),np.int64);m=np.zeros(N,np.int64);par=np.zeros(6)
    for u in range(len(off)-1):
        s=S[off[u]:off[u+1]];n=len(s)
        for i in range(0,n+1):
            z=0.
            for h in range(N):
                q=0
                for side in range(2):
                    key=np.int64(0);last=-1;p=.5
                    for k in range(1,4):
                        j=i-k if side==0 else i+k-1
                        if j<0 or j>=n:break
                        key=key*256+s[j,h];kk=(key*8+k)*2+side
                        if kk in cnt:p=W[kk]/cnt[kk];
                        elif learn:cnt[kk]=pr*smooth;W[kk]=pr*smooth*p
                        else:break
                        ks[h,q]=kk;q+=1
                    z+=it*np.log(p/(1-p))
                m[h]=q
                if i>0 and i<n:
                    a=s[i-1,h];b=s[i,h]
                    z-=it*wp*np.log((bi.get(a*256+b,0.)+.1)*(NT+1)/((uni.get(a,0.)+1)*(uni.get(b,0.)+1)))
            pause=(i==0 or i==n)
            br=1 if pause else int(z>th and (not learn or u>burn))
            if not pause:out[off[u]+i]=br
            if learn:
                for h in range(N):
                    for q in range(m[h]):cnt[ks[h,q]]+=it;W[ks[h,q]]+=it*br
                    if i<n:
                        x=s[i,h];uni[x]=uni.get(x,0.)+it
                        if i>0:
                            k=s[i-1,h]*256+x;bi[k]=bi.get(k,0.)+it
                if i<n:NT+=1
F=types.float64;I=types.int64
def draw(P,N,seed=0,sys=True):
    """P list of (n,K) weights -> (n,N) samples, stratified"""
    r=np.random.default_rng(seed);out=[]
    for p in P:
        c=np.cumsum(p,1);c/=c[:,-1:]
        u=(np.arange(N)[None]+r.random((len(p),N)))/N
        x=(u[:,:,None]>c[:,None,:]).sum(2)
        out.append(r.permuted(x,axis=1))
    return out
def model(A,B,th,wp=1.,pr=2.,burn=500,smooth=1.):
    pk=lambda X:(np.concatenate(X).astype(np.int64),np.cumsum([0]+[len(x) for x in X]))
    W,C,bi,uni=[Dict.empty(I,F) for _ in range(4)];A,B=pk(A),pk(B)
    for X,L in((A,True),(B,False)):
        o=np.zeros(len(X[0])+1,np.int64);run(X[0],X[1],W,C,0.,float(th),burn,L,o,float(pr),bi,uni,float(wp),float(smooth))
    return [list(o[B[1][i]+1:B[1][i+1]]) for i in range(len(B[1])-1)]
```

## `u1.py`

```python
import ear,sys
from ear import *
import a6
def unsup(TR,U,rounds,np_,dim,seed=0):
    """an ear that was never told any sound: groups of alike moments become its sounds, then it retunes to them"""
    r=np.random.default_rng(seed);sil=[]
    X=np.concatenate([a[1] for a in TR]);E=np.concatenate([a[1][:,6*16] for a in TR])   # loudness of the moment itself
    quiet=E<np.quantile(E,.17)
    Z=X[:,4*16:9*16];i=r.choice(np.flatnonzero(~quiet),30000,False);C,_=km(Z[i],U,r,15)
    y=((C**2).sum(1)-2*Z@C.T).argmin(1);y[quiet]=U
    ends=np.cumsum([0]+[len(a[2]) for a in TR]);ear.K=U+1;e=None
    for q in range(rounds):
        L=[(a[0],a[1],y[s:t],a[3]) for a,s,t in zip(TR,ends,ends[1:])]
        e=Ear().fit(L,np_,dim,seed)
        if q<rounds-1:y=np.concatenate([e.hear(a[1],.3,-1.)[0]//3 for a in TR]);print('round',q,flush=True)
    return e
def job(a):
    tr,te,(U,rounds,np_,dim,sc,pen)=a;ear.K=ear.__dict__['K']
    F1,F2=feat(tr),feat(te);e=unsup(F1,U,rounds,np_,dim);a6.K=U+1
    import a6 as m;m.K=U+1
    return m.stretches(e,F2,sc,pen)
if __name__=='__main__':
    U=int(sys.argv[1]);cfg=(U,3,96,40,.3,-1.)
    # one ear for all, never told anything, so no folds are needed
    A,B=None,None
    F1,F2=feat(TRS),feat(DEVS);e=unsup(F1,*cfg[:4]);a6.K=U+1
    A=a6.stretches(e,F1,.3,-1.);B=a6.stretches(e,F2,.3,-1.);pickle.dump((A,B),open(f'/tmp/unsup{U}.pkl','wb'))
    from collections import Counter
    c=Counter()
    for k,X,y,T in F2[::6]:
        p,_=e.hear(X,.3,-1.);c.update(zip(p//3,y))
    top={};[top.setdefault(u,l) for (u,l),n in c.most_common()]
    print(U,'frames',sum(n for (u,l),n in c.items() if top[u]==l)/sum(c.values()),len(A),len(B),sum(len(b[3]) for b in B),sum(len(b[1])-1 for b in B))
```
