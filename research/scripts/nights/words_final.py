# New real words from a few pointed-at scenes, 3 a day; do nights help or protect them?
import copy, numpy as np
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from neurogenesis.conversation.benchmark import raised_brain
from neurogenesis.transformer.word_learning import build_word_lessons
from neurogenesis.transformer.episodes import build_reasoning_datasets, COMPARATIVE_CUES, tokenize_text
NEW=dict(chilly='cold',frosty='cold',toasty='hot',scorching='hot',squishy='soft',plush='soft',firm='hard',stiff='hard',silky='smooth',sleek='smooth',bumpy='rough',coarse='rough',pointy='sharp',thorny='sharp',soggy='wet',damp='wet',parched='dry',arid='dry',sugary='sweet',tart='sour',tangy='sour',briny='salty',booming='loud',blaring='loud',hushed='quiet',muted='quiet',crimson='red',scarlet='red',golden='yellow',emerald='green')
PER=8; LR=.1
def run(seed):
    base=raised_brain(seed,Path('/tmp/neurogenesis_brains')); rng=np.random.default_rng(seed)
    pool=[l for l in build_word_lessons(build_reasoning_datasets(seed=seed)['train'],6000,seed+31,('quality',))]
    by={}
    for l in pool:
        for w in tokenize_text(l.question):
            if w in COMPARATIVE_CUES: by.setdefault(COMPARATIVE_CUES[w][0],[]).append((l,w))
    order=[str(w) for w in rng.permutation(list(NEW))]; les={}
    for w in order:
        c=by.get(NEW[w],[])
        les[w]=[replace(c[i][0],question=c[i][0].question.replace(f'the {c[i][1]} one',f'the {w} one')) for i in rng.permutation(len(c))[:PER]]
    order=[w for w in order if len(les[w])==PER]
    olds=[w for w in COMPARATIVE_CUES if base.hear([w])]; was={w:base.hear([w]) for w in olds}
    out={'n':len(order)}
    for mode in ('none','extra at once','night today','night memory','night memory+downscaling'):
        m=copy.deepcopy(base); settled=frozenset(m.heard_words); mem=[]; same=[]
        nr=np.random.default_rng(seed+5)
        def lesson(l,lr): m.learn_words(l,lr,settled)
        for d in range(0,len(order),3):
            ws=order[d:d+3]; today=[l for w in ws for l in les[w]]; nr.shuffle(today)
            for l in today: lesson(l,LR)
            if mode=='extra at once':
                for l in today*2: lesson(l,LR)
            mem+=today
            if 'night' in mode:
                p=today if 'today' in mode else mem
                for i in nr.integers(len(p),size=2*len(today)): lesson(p[i],LR)
            if 'down' in mode:
                g=m.cortex.groups['HEARD_WORD->MEANING']; m.cortex.syn_weight[g.slice]*=.95
            same+=[m.hear([w])==[(w,NEW[w])] for w in ws]
        out[mode]=[np.mean(same),np.mean([m.hear([w])==[(w,NEW[w])] for w in order]),np.mean([m.hear([w])==was[w] for w in olds])]
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p: rs=list(p.map(run,range(1001,1009)))
    print([r['n'] for r in rs]); print('same evening | after all days | old words unchanged')
    for k in list(rs[0])[1:]: print(f'{k:28s}',np.round(100*np.mean([r[k] for r in rs],0),1), np.round(100*np.std([r[k][1] for r in rs]),1))
