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
