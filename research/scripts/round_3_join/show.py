import json,sys,numpy as np
from collections import defaultdict
def load(n): return json.load(open(f'/tmp/w/{n}.json'))
def tab(n):
    D=defaultdict(lambda: defaultdict(list))
    for (seed,part,_),rows in load(n):
        for r in rows:
            k=part+' | '+r[0]; D[k][seed].append(r[1])
            if part.startswith('small'): D[part+' | ALL'][seed].append(r[1])
            if part.startswith('free'):
                D[part+' |= right'][seed].append(r[1]); D[part+' |= wrong'][seed].append(r[5]=='wrong'); D[part+' |= end'][seed].append(r[6])
                if 'real' in r[0] or 'instr' in r[0]: D[part+' |= real'][seed].append(r[1])
        if part.startswith('small'):
            c=defaultdict(list)
            for r in rows: c[r[5]].append(r[1])
            D[part+' | flawless'][seed]=[all(v) for v in c.values()]
    return {k:float(np.mean([np.mean(x) for x in v.values()])) for k,v in D.items()}
N=sys.argv[1:]; T=[tab(n) for n in N]
print(' '*52+''.join(f'{n[:9]:>10}' for n in N))
for k in dict.fromkeys(k for t in T for k in t):
    if 'free' in k and '=' not in k and 'v' not in N[0]: continue
    print(f'{k[:52]:52}'+''.join(f"{100*t[k]:10.1f}" if k in t else ' '*10 for t in T))
