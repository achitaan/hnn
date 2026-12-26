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
