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
