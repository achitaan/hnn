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
