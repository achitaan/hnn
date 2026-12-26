import re,collections
P='/home/user/alecristia/cdswordseg/algoComp/algos/phillips-pearl2014/syllable-conversion/original/'
def load():
    d={}
    for l in open(P+'unicode-dict.txt',encoding='utf8'):
        l=l.rstrip('\n')
        if '\t' in l:
            a,b=l.split('\t'); d[b]=a
    U=[]
    for l in open(P+'brent9mos-unicode.txt',encoding='utf8'):
        ws=l.rstrip('\n').split(' ')
        U.append([[d.get(c,'?') for c in w] for w in ws if w])
    return U
if __name__=='__main__':
    U=load(); K=[l.split() for l in open(P+'brent9mos-klatt.txt')]
    print(len(U),len(K),U[:3],K[:3])
    bad=[(u,k) for u,k in zip(U,K) if [''.join(w).replace('.','') for w in u]!=[w.replace('/','').replace('.','') for w in k]]
    print(len(bad),bad[:8])
    ns=collections.Counter(len(w) for u in U for w in u); print(ns)
    print('empty',sum(not u for u in U), collections.Counter(c for u in U for w in u for s in w for c in s))
