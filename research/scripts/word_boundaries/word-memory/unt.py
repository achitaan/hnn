from inc2 import *
import inc
from neurogenesis.listening.recordings_benchmark import *
from neurogenesis.listening.recordings_benchmark import score as sco,_as_heard
kind=sys.argv[1];L,T=pickle.load(open(f'/tmp/rb_{kind}.pkl','rb'))
while L and isinstance(L[0],list):L=[x for r in L for x in r]
while T and isinstance(T[0],list):T=[x for r in T for x in r]
print(kind,len(L),len(T));tt=time.time()
f=WordFinder(1,HEAD_START[kind]);f.trust_in_expectation=2;f.hearings=8
look=lambda s:s.stretch.sounds
for _ in range(2):f.listen([look(s) for s in L])
bL,bT=f.breaks([look(s) for s in L]),f.breaks([look(s) for s in T]);print('finder',sco(T,bT),round(time.time()-tt),flush=True)
UL,UT=[list(s.stretch.guess) for s in L],[list(s.stretch.guess) for s in T]
ph=Counter(p for u in UL for p in u);n=sum(ph.values());lp={p:math.log((ph[p]+1)/(n+60)) for p in {p for u in UL+UT for p in u}}
cut=lambda S:[[k==len(w)-1 for w in s for k in range(len(w))][:-1] for s in S]
for al,d,be,vow in eval(sys.argv[2]):
    S=[seglist(u,e) for u,e in zip(UL,bL)];C,B,H=counts(S);M=Sounds(lp);[M.add(w,1) for w in C];o=[]
    for r in range(3):
        S=compete2(UL,S,C,B,H,M,al,d,be,vow)
        if r in(0,2):R=[parse2(u,C,sum(C.values()),B,H,M,al+d*sum(c>0 for c in C.values()),be,vow=vow) for u in UT];o.append({k:round(v,1) for k,v in sco(T,cut(R)).items()})
    print((al,d,be,vow),o,round(time.time()-tt),flush=True)
