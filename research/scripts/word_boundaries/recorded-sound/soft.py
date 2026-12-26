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
