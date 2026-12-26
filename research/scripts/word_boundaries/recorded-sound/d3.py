import d2
from d2 import *
import cmudict,re,random
from neurogenesis.listening.benchmark import puddle
from neurogenesis.listening.recordings_benchmark import _as_heard
from neurogenesis.listening.speech import Heard
def chi():
    d=cmudict.dict();o=[]
    for l in open('/home/user/phueb/BabyBERTa/data/corpora/aochildes.txt'):
        ws=[w for w in l.lower().split() if any(c.isalpha() for c in w)]
        if ws and all(w in d for w in ws):
            o.append([[re.sub(r'\d','',p) for p in d[w][0]] for w in ws])
    r=random.Random(0);bl=[o[i:i+200] for i in range(0,len(o),200)];r.shuffle(bl);return [x for b in bl for x in b]
CH=chi() if __name__=='__main__' or True else 0
def pre(N,n): return [np.repeat(np.array([ix.setdefault(p,len(ix)) for w in u for p in w])[:,None],N,1) for u in CH[:n]]
d2.pre=pre
if __name__=='__main__':
    print(len(CH))
    J=[(4,t0,th,wp,n,2) for n in(30000,150000) for t0 in(-2.1,-2.6) for wp in(1.,2.) for th in(-3.,-2.5,-2.,-1.5,-1.,-.5)];R={}
    with mp.Pool(4) as p:
        for a,r in p.imap_unordered(go2,J):R.setdefault((a[1],)+a[3:],[]).append((r['words'],r['breaks'],a[2],r['breaks_right'],r['breaks_found']))
    for k,v in sorted(R.items(),key=lambda x:-max(x[1])[0]):print(k,[round(x,1) for x in max(v)],'best breaks',round(max(x[1] for x in v),1),flush=True)
    for n in(0,30000):
        h=[Heard(tuple(p for w in u for p in w),()) for u in CH[:n]];r=score(T,puddle(h+_as_heard(L),_as_heard(T),2));print('puddle',n,r)
