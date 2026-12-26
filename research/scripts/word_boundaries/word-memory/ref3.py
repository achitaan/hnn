from ref import *
nc,ns,hs,tag=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),sys.argv[4];al,be=(eval(sys.argv[5]) if len(sys.argv)>5 else (3000,1000))
ST=pickle.load(open('/tmp/stories.pkl','rb'));Gs=ST[:ns];Gc=childes()[:nc];r=random.Random(0);bl=[Gc[i:i+200] for i in range(0,nc,200)]+[Gs[i:i+200] for i in range(0,ns,200)];r.shuffle(bl);G=[x for b in bl for x in b]
U=[[p for w in u for p in w] for u in G];t=time.time();f=WordFinder(1,hs);f.listen(U[:40000]);br=f.breaks(U)
val=[i for i in range(len(G)) if len(G[i])>0][:20000]
gold=[(U[i],[k==len(w)-1 for w in G[i] for k in range(len(w))][:-1]) for i in val];show(f'{tag} finder {time.time()-t:.0f}s',sc_(gold,[br[i] for i in val]));S=[seglist(u,e) for u,e in zip(U,br)]
for r,ch,S,C,B in resegment(U,S,1,al,be):
    show(f'{tag} round {r} {time.time()-t:.0f}s',sc_(gold,[[k==len(w)-1 for w in S[i] for k in range(len(w))][:-1] for i in val]))
C=+C;B=+B;pickle.dump((C,B),open(f'/tmp/lex_{tag}.pkl','wb'));print([(''.join(w),c) for w,c in C.most_common(60)])
