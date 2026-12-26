from a6 import *
A,B=pickle.load(open(sys.argv[1] if len(sys.argv)>1 else '/tmp/heard.pkl','rb'));G=[b[3] for b in B];Ts=[b[2] for b in B]
f=lambda R,q:[(a[0]**q)/(a[0]**q).sum(1,keepdims=True) for a in R]
SA={};
def one(a):
    N,q,pr,wp,th=a
    if (N,q) not in SA:SA[N,q]=(soft.draw(f(A,q),N),soft.draw(f(B,q),N))
    p=soft.model(*SA[N,q],th,wp,pr);return a,tscore(G,[[x for x,y in zip(t[1:-1],z) if y] for t,z in zip(Ts,p)],.03)
if __name__=='__main__':
    J=eval(sys.argv[2])
    with mp.Pool(4) as pool:
        R={}
        for a,r in pool.imap_unordered(one,J,chunksize=3):R.setdefault(a[:4],[]).append((r,a))
    for k,v in sorted(R.items(),key=lambda x:-max(r[1][2] for r,_ in x[1])):
        r,a=max(v,key=lambda x:x[0][1][2]);r2,a2=max(v,key=lambda x:x[0][0][2]);tshow(str(a),r);print('      best breaks th',a2[-1],round(r2[0][2],1))
