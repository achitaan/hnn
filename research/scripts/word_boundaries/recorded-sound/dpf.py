# Goldwater's Bayesian segmenter (dpseg from bootphon/wordseg) on exactly what the fresh brains heard and were tested on
import sys,json
from multiprocessing import Pool
from dp import dpseg
from neurogenesis.listening.benchmark import speech_for,score
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS,FINAL_SEEDS
def f(j):
    s,ng,seed,final=j
    if s.startswith('sounds read'):raise SystemExit
    L,T,_=speech_for(s,seed,final);lv='syl' if s.startswith('syl') else 'pho'
    P=dpseg(lv,ng,100,[(h.sounds,0) for h in L],[(h.sounds,h.ends) for h in T],seed,f'_{seed}')
    return j,P if isinstance(P,str) else score(T,P)
if __name__=='__main__':
    final='--final' in sys.argv;S=FINAL_SEEDS if final else DEV_SEEDS;A,B='syllables to babies','sounds to babies'
    J=[(B,2,s,final) for s in S[:4]]+[(x,1,s,final) for x in(A,B) for s in S]+[(A,2,s,final) for s in S[:4]]
    R=[]
    with Pool(4) as p:
        for j,r in p.imap_unordered(f,J,chunksize=1):
            R.append([j,r]);print(j,r,flush=True);json.dump(R,open('dpseg_%s.json'%('final' if final else 'dev'),'w'))
