import json,numpy as np
from collections import defaultdict
R=json.load(open('/tmp/w/cases.json'))
HARM={'add','same','take','nothing'}; TELLS={'describe','confirm','identify'}
def same(a,b): return a==b or a in HARM and b in HARM
def good(tr,w,kind):
    if tr=='same': return w in('same','describe','confirm')       # done in the way last asked
    return same(tr,w)
def pick(c,v,rule):
    """what it goes by, or 'ask'"""
    t,tl=c[0],c[1]
    l,ll,case,(ft,lt),plain,ins=(c[2],c[3],c[4],c[5],c[6],c[14]) if v==0 else (c[8],c[9],c[10],c[11],c[12],c[15])
    if same(t,l) or plain: return t
    return rule(t,tl,l,ll,ft,lt,case,c)
def base(A=.4,B=.7):
    def r(t,tl,l,ll,ft,lt,case,c):
        first=ft>=lt; w=t if first else l; sure=ft>=A if first else lt>=B
        if not sure and (w not in TELLS or 'wish' in(t,l)): return 'ask'
        return w
    return r
def table(rows):
    G=['how','make','why','small','free','free real','S7']
    print(' '*34+''.join(f'{g:>16}' for g in G))
    for name,v,rule in rows:
        D=defaultdict(lambda:defaultdict(list))
        for s,p,_,items in R:
            for part,kind,tr,text,c in items:
                if not c or len(c)<5: 
                    continue
                w=c[0] if v is None else pick(c,v,rule); k='ask' if w=='ask' else 'ok' if good(tr,w,kind) else 'bad'
                g=[ 'small' if part.startswith('small') else 'free' if part.startswith('free') else kind]
                if part.startswith('free') and('real' in kind or 'instr' in kind): g.append('free real')
                for x in g: D[x][(s,kind if x[:4]=='free' else 0)].append(k)
        out=''
        for g in G[:-1]:
            f=lambda k: 100*np.mean([np.mean([x==k for x in v]) for v in D[g].values()])
            out+=f"{f('ok'):8.1f}/{f('ask'):4.1f}   "
        print(f'{name:34}'+out)
if __name__=='__main__':
    table([('as taught',None,None),('now',0,base()),('as things are',1,base()),
      *[(f'as things are {a} {b}',1,base(a,b)) for a in(.3,.4) for b in(.5,.6,.8)]])
