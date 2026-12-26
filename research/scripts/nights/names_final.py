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
