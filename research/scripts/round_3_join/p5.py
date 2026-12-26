from p3 import *
tr=make('diff2')
def run5(name,rule):
    D=defaultdict(lambda:defaultdict(list)); ask=defaultdict(list)
    for s,p,_,items in R:
        for part,kind,truth,text,c in items:
            if not c or len(c)<5: continue
            v=v_of(c); t,tl=c[0],c[1]; l,ll,case,plain=(c[2],c[3],c[4],c[6]) if v==0 else (c[8],c[9],c[10],c[12])
            if same(t,l) or plain: w=t
            else: w=rule(t,tl,l,ll,*tr[s].of(feats(t,tl,l,ll,case,'diff2')))
            g=['small' if part.startswith('small') else 'free' if part.startswith('free') else kind]
            if part.startswith('free') and('real' in kind or 'instr' in kind): g.append('real')
            if kind in('new','thing arrives'): g.append('add')
            if kind[:4]=='wish': g.append('wish')
            for x in g: D[x][(s,kind if x in('free','real') else 0)].append(w!='ask' and good(truth,w,kind)); ask[x].append(w=='ask')
    print(f'{name:30}'+''.join(f"{k}:{100*np.mean([np.mean(x) for x in D[k].values()]):5.1f}/{100*np.mean(ask[k]):4.1f}  " for k in('how','make','why','small','free','real','add','wish')))
def rule(A=.3,B=.5,margin=0,Bw=None,fall=False,act=0):
    def r(t,tl,l,ll,ft,lt):
        b=Bw if Bw and l=='wish' and t=='add' else B
        first=ft>=lt-(margin if t in TALK else 0); w=t if first else l
        sure=ft>=A if first else lt>=b
        if not sure and (w not in TELLS or 'wish' in(t,l)): return 'ask' if not(fall and t in TALK) else t
        return w
    return r
run5('now',rule())
for m in(.1,.2,.3,.4,.5): run5(f'margin {m}',rule(margin=m))
for b in(.6,.7,.8): run5(f'wish over add {b}',rule(Bw=b))
for b in(.6,.7,.8): run5(f'wish over add {b}, else taught',(lambda b:lambda t,tl,l,ll,ft,lt: t if t=='add' and l=='wish' and lt<b else rule()(t,tl,l,ll,ft,lt))(b))
for b in(1,1.5,2,2.5): run5(f'add lead {b} ahead',(lambda b:lambda t,tl,l,ll,ft,lt: t if t=='add' and l=='wish' and tl-ll>=b else rule()(t,tl,l,ll,ft,lt))(b))
for b in(1,1.5,2,2.5): run5(f'any talk lead {b} ahead of wish',(lambda b:lambda t,tl,l,ll,ft,lt: t if t in TALK and l=='wish' and tl-ll>=b else rule()(t,tl,l,ll,ft,lt))(b))
