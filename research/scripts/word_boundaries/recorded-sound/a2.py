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
