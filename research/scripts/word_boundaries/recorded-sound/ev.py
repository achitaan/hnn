import random,collections
from load import load
U=load()
def items(level,us):
    out=[]
    for u in us:
        s=[];b=[]
        for w in u:
            units = list(w) if level=='syl' else list(''.join(w).replace('.',''))
            s+=units; b+=[0]*(len(units)-1)+[1]
        out.append((s,b[:-1]))
    return out
def score(its,preds):
    tp=pp=gg=btp=bp=bg=0; L=collections.Counter();G=set();
    for (s,b),p in zip(its,preds):
        def sp(b):
            r=[];a=0
            for i,x in enumerate(b):
                if x: r.append((a,i+1));a=i+1
            r.append((a,len(s)));return r
        A=sp(b);B=sp(p);SA=set(A)
        tp+=sum(x in SA for x in B);pp+=len(B);gg+=len(A)
        btp+=sum(x and y for x,y in zip(b,p));bp+=sum(p);bg+=sum(b)
        for i,j in A:G.add(tuple(s[i:j]))
        for i,j in B:L[tuple(s[i:j])]+=1
    f=lambda t,p,g:(100*t/max(p,1),100*t/max(g,1),200*t/max(p+g,1))
    lt=len(G&set(L))
    return dict(tok=f(tp,pp,gg),bnd=f(btp,bp,bg),lex=f(lt,len(L),len(G)))
def show(name,r): print(f"{name:34s} tokF {r['tok'][2]:5.1f} (P{r['tok'][0]:.0f} R{r['tok'][1]:.0f})  bndF {r['bnd'][2]:5.1f} (P{r['bnd'][0]:.0f} R{r['bnd'][1]:.0f})  lexF {r['lex'][2]:5.1f}",flush=True)
TR,DV=U[:20000],U[20000:24000]
