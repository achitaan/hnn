import json,sys; sys.path.insert(0,'/tmp')
from cmpr import *
def cmp(a,b):
    B={r['seed']:r for r in json.load(open(b))['per_seed']}; A={r['seed']:r for r in json.load(open(a))['per_seed']}
    for s in B[1001]:
        if s!='seed':
            for k in B[1001][s]:
                if all(k in X[q][s] for X in(A,B) for q in B): show(s[10:]+': '+k,[A[q][s][k] for q in B],[B[q][s][k] for q in B])
if __name__=='__main__': cmp('/tmp/g/talk.json','/tmp/g/talkmain.json')
