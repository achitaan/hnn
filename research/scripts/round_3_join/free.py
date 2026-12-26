import json,sys; sys.path.insert(0,'/tmp')
from cmpr import *
A,B=[{r['seed']:r['scores'] for r in json.load(open(f'/tmp/g/{f}.json'))['per_seed']} for f in('free','freeoff')]
for k in A[1001]:
    for m in(('right','asks','wrong','in the end') if k[0]=='=' else('right',)): show(k+': '+m,[A[s][k][m] for s in A],[B[s][k][m] for s in A])
