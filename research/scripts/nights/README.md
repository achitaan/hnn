# Nights

These scripts are historical records. Some rely on old code, local files or untrusted input. For supported commands, see the [research index](../../README.md).

## `names_final.py`

```python
# Why did sleep on names hurt? One day of 6 new objects, then 8 nights of different kinds.
import copy, sys, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from neurogenesis.conversation.benchmark import raised_brain
from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.transformer.fair_benchmark import name_from_senses, CORE_CONCEPTS, NOVEL_CONCEPTS
NIGHTS=8
def imagine(b):
    out=[]
    for w in b.noun_word_to_slot:
        p=b.perceive(words=[w])
        e=dict(concept=w,image=p.imagined_image,touch=p.imagined_touch,taste=p.imagined_taste,sound=p.imagined_sound,words=(w,))
        if e['image'] is not None: out.append(e)
    return out*3
def run(seed):
    m=raised_brain(seed,Path('/tmp/neurogenesis_brains'))
    for w in NOVEL_CONCEPTS: m.teach_concept_online(w,n_exposures=6)
    base=m.sensory_brain; r={}
    def rec(k,b):
        o=name_from_senses(b,CORE_CONCEPTS,seed,2); n=name_from_senses(b,NOVEL_CONCEPTS,seed,4)
        r[k]=[o['all_senses'],o['vision_only'],o['touch_taste'],n['all_senses'],n['vision_only'],n['touch_taste']]
    rec('before',base)
    for k in ('real','imagined','downscaling only','real, no downscaling','imagined, no downscaling'):
        b=copy.deepcopy(base)
        for _ in range(NIGHTS):
            keep=b.episodic_buffer
            if 'imagined' in k: b.episodic_buffer=imagine(b)
            if 'only' in k: b.episodic_buffer=[]
            b.sleep_consolidate(1,downscale_factor=1.0 if 'no down' in k else .98,prune_threshold=0 if 'no down' in k else .03)
            b.episodic_buffer=keep
        rec(k,b)
    return r
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p: rs=list(p.map(run,list(range(1001,1009))))
    print('                          old: all sight touch | new: all sight touch')
    for k in rs[0]: print(f'{k:26s}',np.round(100*np.mean([r[k] for r in rs],0),1))
```

## `shared.py`

```python
import sys, json, time, neurogenesis
neurogenesis.__path__.append('/tmp/lt2/neurogenesis')
from pathlib import Path
from neurogenesis.language_test import run as R
from neurogenesis.language_test.models import Talker
from neurogenesis.language_test.scoring import evaluate
from neurogenesis.language_test.items import dev_items
from neurogenesis.conversation import nights_benchmark as N
from neurogenesis.conversation.conversation import *
def make(cond):
    def f(seed):
        m=N.raised_brain(seed,Path('/tmp/neurogenesis_brains')); revisit_relations(m,seed); L=Listener(m,seed)
        N.live(L,N.plan_days(seed,'topic'),cond,seed)
        for n,s in REPLIES.items(): m.learn_reply(s,PLAN[n])
        return Talker(Conversation(m,L))
    return f
if __name__=='__main__':
    if sys.argv[1]=='smoke':
        t=time.time(); x=make('sleep')(1); print('made',time.time()-t); t=time.time(); d=dev_items(); r=evaluate(x,d[::40]); print(len(d[::40]),time.time()-t,r['sections'])
    else:
        out={}
        for c in ('awake','sleep'):
            out[c]=R.take_test(make(c),R.FINAL_SEEDS,True,4,f'33 topic days of sentences, nights: {c}',f'topic_days_{c}')
            print(c,out[c]['overall'],out[c]['sections'],flush=True)
        json.dump(out,open('results/language_test_nights.json','w'),indent=2)
```

## `words_final.py`

```python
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
```
