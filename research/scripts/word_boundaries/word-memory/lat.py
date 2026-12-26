from wd import *
from a2 import tshow
@nb.njit(cache=True,fastmath=True)
def lattice(O,ph,par,wend,lm,Aself,Anext,Askip,cost_w,filler_in,filler_step,silc,KK,M):
    # tree nodes (ph,par), 3 states each. O: frames x 3K. Word ends -> root. returns boundary frames + word ids
    T=len(O);N=len(ph);S=3*N;NI=-1e30
    v=np.full(S,NI);nv=np.full(S,NI);b=np.zeros(S,np.int32);nbk=np.zeros(S,np.int32)   # b: frame the current word was entered
    # filler: phone loop 3 states each; silence phone KK-1 lives in the filler too
    F=np.full(3*KK,NI);nF=np.full(3*KK,NI);fb_=np.zeros(3*KK,np.int32);nfb=np.zeros(3*KK,np.int32)
    root=np.full(T+1,NI);rb=np.zeros(T+1,np.int32);rw=np.zeros(T+1,np.int32);root[0]=0.
    aw=np.full((T+1,M),-9,np.int32);as_=np.zeros((T+1,M),np.int32);ac=np.full((T+1,M),NI);cw=np.full(N+KK,-9,np.int32);cs=np.zeros(N+KK,np.int32);cz=np.zeros(N+KK)
    for t in range(T):
        o=O[t]
        r=root[t]
        # tree, children after parents (nodes sorted by depth, parent index smaller): use old v
        best=NI;bw=0;bf=0;m=0
        for n in range(N):
            p=ph[n];s=3*n
            q=par[n]
            if q<0:e=r;eb=t
            else:
                e=v[3*q+2]+Anext[3*ph[q]+2];eb=b[3*q+2]
                e2=v[3*q+1]+Askip[3*ph[q]+1]
                if e2>e:e=e2;eb=b[3*q+1]
            x=v[s]+Aself[3*p];
            if x>=e:nv[s]=x+o[3*p];nbk[s]=b[s]
            else:nv[s]=e+o[3*p];nbk[s]=eb
            x=v[s+1]+Aself[3*p+1];y=v[s]+Anext[3*p]
            if x>=y:nv[s+1]=x+o[3*p+1];nbk[s+1]=b[s+1]
            else:nv[s+1]=y+o[3*p+1];nbk[s+1]=b[s]
            x=v[s+2]+Aself[3*p+2];y=v[s+1]+Anext[3*p+1]
            if x>=y:nv[s+2]=x+o[3*p+2];nbk[s+2]=b[s+2]
            else:nv[s+2]=y+o[3*p+2];nbk[s+2]=b[s+1]
            if wend[n]>=0:
                z=nv[s+2]+Anext[3*p+2]+lm[wend[n]]-cost_w
                if z>best:best=z;bw=wend[n];bf=nbk[s+2]
                if z>best-60:cw[m]=wend[n];cs[m]=nbk[s+2];cz[m]=z;m+=1
        fm=NI;fbk=0
        for p in range(KK-1):
            z=F[3*p+2]+Anext[3*p+2]
            if z>fm:fm=z;fbk=fb_[3*p+2]
        for p in range(KK):
            s=3*p;sil=p==KK-1
            e=(r-(silc if sil else filler_in));eb=t
            if not sil and fm-filler_step>e:e=fm-filler_step;eb=fbk
            x=F[s]+Aself[s]
            if x>=e:nF[s]=x+o[s];nfb[s]=fb_[s]
            else:nF[s]=e+o[s];nfb[s]=eb
            for h in(1,2):
                x=F[s+h]+Aself[s+h];y=F[s+h-1]+Anext[s+h-1]
                if x>=y:nF[s+h]=x+o[s+h];nfb[s+h]=fb_[s+h]
                else:nF[s+h]=y+o[s+h];nfb[s+h]=fb_[s+h-1]
            z=nF[s+2]+Anext[s+2]
            if z>best:best=z;bw=-2 if sil else -1;bf=nfb[s+2]
            if z>best-60:cw[m]=-2 if sil else -1;cs[m]=nfb[s+2];cz[m]=z;m+=1
        for h in range(min(M,m)):
            j=np.argmax(cz[:m]);
            if cz[j]<NI/2:break
            aw[t+1,h]=cw[j];as_[t+1,h]=cs[j];ac[t+1,h]=cz[j]-root[cs[j]];cz[j]=2*NI
        root[t+1]=best;rb[t+1]=bf;rw[t+1]=bw
        v,nv=nv,v;b,nbk=nbk,b;F,nF=nF,F;fb_,nfb=nfb,fb_
    return aw,as_,ac

@nb.njit(cache=True)
def rescore(aw,as_,ac,lmw_uni,key,val,W,lmw,buni,bow,wc,eos):
    # states: (time, arc) ; previous word = word of arc. W = vocabulary size; ids -1 filler -2 silence -> context W (start)
    T,M=aw.shape;T-=1;V=np.full((T+1,M),-1e30);P=np.full((T+1,M),-1,np.int32)
    for t in range(1,T+1):
        for h in range(M):
            w=aw[t,h]
            if w==-9:break
            s=as_[t,h];c=ac[t,h]
            if w>=0:c-=lmw_uni[w]
            if s==0:
                V[t,h]=c+(lk(key,val,W,w,buni,bow)*lmw-wc if w>=0 else 0.);P[t,h]=-1;continue
            b=-1e30;bi=-1
            for q in range(M):
                a=aw[s,q]
                if a==-9:break
                x=V[s,q]
                if w>=0:x+=lk(key,val,a if a>=0 else W,w,buni,bow)*lmw-wc
                elif w==-2 and a>=0:x+=eos[a]*lmw
                if x>b:b=x;bi=q
            V[t,h]=c+b;P[t,h]=bi
    out=[];t=T;h=int(np.argmax(V[T]))
    while t>0 and h>=0:
        s=as_[t,h];out.append((s,t,aw[t,h]));h=P[t,h];t=s
    return out[::-1]
@nb.njit(cache=True)
def lk(key,val,a,w,buni,bow):
    k=np.int64(a)*1000003+w;i=np.searchsorted(key,k)
    if i<len(key) and key[i]==k:return val[i]
    return bow[a]+buni[w]
def bigrams(ws,C,B,beta):
    id={w:i for i,w in enumerate(ws)};W=len(ws);N=sum(C[w] for w in ws);p1=np.array([C[w]/N for w in ws]);H=np.zeros(W+1);E=np.zeros(W+1);D={}
    for (a,b),c in B.items():
        i=W if a==('<') else id.get(a,-1)
        if i<0:continue
        H[i]+=c
        if b==('>'):E[i]+=c
        j=id.get(b,-1) if b!='>' else -1
        if j>=0:D[i*1000003+j]=c
    k=np.array(sorted(D),np.int64);i=k//1000003;j=k%1000003
    v=np.log((np.array([D[x] for x in k])+beta*p1[j])/(H[i]+beta));return k,v,W,np.log(p1),np.log(beta/(H+beta)),np.log((E+.1*beta)/(H+beta))
def oo(k,X,sc):
    e=G_['e'];
    if not G_.get('ada'):return e.ll(X,sc)
    from ada import llz
    A,b=G_['ada'][(k.split('-')[0],)+G_['akey']];return llz(e,(X@e.W)@A+b,sc)
def two(a):
    i,sc,(l1,w1,fi,fs,si),prs=a;ws,ph,par,we,lm=G_['t'];k,X,y,T=G_['D'][i];O=oo(k,X,sc)
    aw,as_,ac=lattice(O,ph,par,we,lm*l1,*G_['A'],w1,fi,fs,si,K,20);o=[]
    for lmw,wc,beta in prs:
        ke,v,W,bu,bo,eo=G_['b'][beta];o.append(rescore(aw,as_,ac,lm*l1-w1,ke,v,W,lmw,bu,bo,wc,eo))
    return i,o
if __name__=='__main__':
    e=Ear();e.__dict__=pickle.load(open('/tmp/ear900.pkl','rb'));D_=feat(DEVS)[int(sys.argv[5])::int(sys.argv[6])];G_['e']=e;G_['A']=aux(e);G_['D']=D_
    import os;NV=int(os.environ.get("NV",8000));C,B=pickle.load(open(f'/tmp/lex_{sys.argv[1]}.pkl','rb'));G_["t"]=tree(C,int(sys.argv[2]),NV);first=eval(sys.argv[3]);prs=eval(sys.argv[4]);G_['b']={b:bigrams(G_['t'][0],C,B,b) for b in {p[2] for p in prs}};t=time.time()
    if len(sys.argv)>7:G_['ada']=pickle.load(open('/tmp/ada.pkl','rb'));G_['akey']=eval(sys.argv[7])
    for sc,f in first:
        with mp.Pool(4) as p:R=list(p.imap(two,[(i,sc,f,prs) for i in range(len(D_))],chunksize=2))
        for j,pr in enumerate(prs):tshow(f'{sc} {f[:2]} {pr}',bscore(D_,[r[1][j] for r in R]))
        print([' '.join('?' if w==-1 else '_' if w==-2 else ''.join(G_['t'][0][w]) for _,_,w in R[3][1][1][:24])],round(time.time()-t),flush=True)
