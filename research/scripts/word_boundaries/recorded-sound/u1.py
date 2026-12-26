import ear,sys
from ear import *
import a6
def unsup(TR,U,rounds,np_,dim,seed=0):
    """an ear that was never told any sound: groups of alike moments become its sounds, then it retunes to them"""
    r=np.random.default_rng(seed);sil=[]
    X=np.concatenate([a[1] for a in TR]);E=np.concatenate([a[1][:,6*16] for a in TR])   # loudness of the moment itself
    quiet=E<np.quantile(E,.17)
    Z=X[:,4*16:9*16];i=r.choice(np.flatnonzero(~quiet),30000,False);C,_=km(Z[i],U,r,15)
    y=((C**2).sum(1)-2*Z@C.T).argmin(1);y[quiet]=U
    ends=np.cumsum([0]+[len(a[2]) for a in TR]);ear.K=U+1;e=None
    for q in range(rounds):
        L=[(a[0],a[1],y[s:t],a[3]) for a,s,t in zip(TR,ends,ends[1:])]
        e=Ear().fit(L,np_,dim,seed)
        if q<rounds-1:y=np.concatenate([e.hear(a[1],.3,-1.)[0]//3 for a in TR]);print('round',q,flush=True)
    return e
def job(a):
    tr,te,(U,rounds,np_,dim,sc,pen)=a;ear.K=ear.__dict__['K']
    F1,F2=feat(tr),feat(te);e=unsup(F1,U,rounds,np_,dim);a6.K=U+1
    import a6 as m;m.K=U+1
    return m.stretches(e,F2,sc,pen)
if __name__=='__main__':
    U=int(sys.argv[1]);cfg=(U,3,96,40,.3,-1.)
    # one ear for all, never told anything, so no folds are needed
    A,B=None,None
    F1,F2=feat(TRS),feat(DEVS);e=unsup(F1,*cfg[:4]);a6.K=U+1
    A=a6.stretches(e,F1,.3,-1.);B=a6.stretches(e,F2,.3,-1.);pickle.dump((A,B),open(f'/tmp/unsup{U}.pkl','wb'))
    from collections import Counter
    c=Counter()
    for k,X,y,T in F2[::6]:
        p,_=e.hear(X,.3,-1.);c.update(zip(p//3,y))
    top={};[top.setdefault(u,l) for (u,l),n in c.most_common()]
    print(U,'frames',sum(n for (u,l),n in c.items() if top[u]==l)/sum(c.values()),len(A),len(B),sum(len(b[3]) for b in B),sum(len(b[1])-1 for b in B))
