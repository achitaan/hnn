import time
from pathlib import Path
t=time.time()
from neurogenesis.mind.benchmark import get_mind,JOINED
m=get_mind(1,JOINED,Path('/tmp/neurogenesis_brains')); print('load',time.time()-t, type(m).__mro__[:3])
from neurogenesis.language_test.models import Joined
from neurogenesis.language_test.items import *
from neurogenesis.language_test.items import dev_items
M=Joined(m)
its=dev_items(); 
p=[i for i in its if isinstance(i,Pair)][:100]; t=time.time(); M.judge([i.good for i in p]+[i.bad for i in p]); print('100 pairs',time.time()-t)
c=[i for i in its if isinstance(i,Choice)][::40]; t=time.time(); print([M.choose(i)==i.answer for i in c]); print(len(c),'choice',time.time()-t)
c=[i for i in its if isinstance(i,Speak)][::20]; t=time.time(); print([(i.prompt,M.speak(i)) for i in c]); print(len(c),'speak',time.time()-t)
