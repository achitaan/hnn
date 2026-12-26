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
