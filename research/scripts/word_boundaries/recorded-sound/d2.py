from d1 import *
from neurogenesis.listening.speech import said_to_babies
KL=dict(zip("iIEe@acoUuRx^YWO","IY IH EH EY AE AA AO OW UH UW ER AH AH AY AW OY".split()))|dict(zip("ptkbdgCJsSzZfTvDhnmGlrwyj","P T K B D G CH JH S SH Z ZH F TH V DH HH N M NG L R W Y Y".split()))
def pre(N,n):
    o=[]
    for h in said_to_babies('sound')[:n]:
        a=np.array([ix[KL[x]] for x in h.sounds]);o.append(np.repeat(a[:,None],N,1))
    return o
def m2(N,th0,th,wp,npre,rep=1,burn=500):
    A,B=soft.draw(WL,N),soft.draw(WT,N);P=pre(N,npre) if npre else []
    pk=lambda X:(np.concatenate(X).astype(np.int64),np.cumsum([0]+[len(x) for x in X]))
    D,C,bi,uni=[Dict.empty(I,F) for _ in range(4)];LB,LF=np.ones((2,5)),np.ones((2,5));z=np.zeros(2)
    seq=([(P,th0,500,True)] if P else [])+[(A,th,-1 if P else 500,True)]*rep+[(B,th,0,False)]
    for X,h,bu,le in seq:
        X=pk(X);o=np.zeros(len(X[0])+1,np.int64);run(X[0],np.zeros(len(X[0]),np.int64),X[1],D,C,float(h),bu,le,o,2.,bi,uni,wp,z,LB,LF)
    return score(T,[list(o[X[1][i]+1:X[1][i+1]]) for i in range(len(X[1])-1)])
def go2(a):return a,m2(*a)
if __name__=='__main__':
    J=[(8,-2.1,th,wp,n,rep) for n,rep in((0,1),(0,2),(0,3),(20000,0),(20000,1),(20000,2)) for wp in(1.,2.) for th in(-4.5,-4.,-3.6,-3.2,-2.8,-2.4,-2.)];R={}
    with mp.Pool(4) as p:
        for a,r in p.imap_unordered(go2,J):R.setdefault(a[3:],[]).append((r['words'],r['breaks'],a[2],r['breaks_right'],r['breaks_found']))
    for k,v in sorted(R.items(),key=lambda x:-max(x[1])[0]):print(k,[round(x,1) for x in max(v)],'best breaks',round(max(x[1] for x in v),1))
