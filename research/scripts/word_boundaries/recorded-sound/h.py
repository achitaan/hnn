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
