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
