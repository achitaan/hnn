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
