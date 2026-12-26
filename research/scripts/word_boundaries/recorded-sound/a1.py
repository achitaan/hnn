from lb import *
import pickle
D=pickle.load(open('/tmp/audio.pkl','rb'))
sp=sorted({k.split('-')[0] for k,_,_ in D});random.Random(0).shuffle(sp)
FIN,DEVS,TRS=set(sp[:10]),set(sp[10:16]),set(sp[16:])
def utts(T,minp=.1):
    W,P=T; out=[];s=[];b=[]
    ends=sorted(round(y,3) for x,y,w in W if w!='<eps>');E=set(ends)
    for x,y,p in P:
        if p in('sil','sp',''):
            if y-x>=minp and s: out.append((s,b));s,b=[],[]
        else:
            s.append(re.sub(r'\d','',p));b.append(int(round(y,3) in E))
    if s:out.append((s,b))
    return [(s,b[:-1]) for s,b in out]
import re
tr=[u for k,_,T in D if k.split('-')[0] in TRS for u in utts(T)];dv=[u for k,_,T in D if k.split('-')[0] in DEVS for u in utts(T)]
if __name__=='__main__':
    print(len(tr),len(dv),sum(len(s) for s,_ in tr),dv[:2])
    from base import *
    g=[x for s,b in dv for x in b];rate=sum(g)/len(g);random.seed(0);print('len word',1/rate, 'utt', len(g)/len(dv))
    show('random',score(dv,[[int(random.random()<rate) for _ in b] for s,b in dv]))
    f,bk=tps(tr);show('ftp rel',score(dv,[rel(f,s) for s,b in dv]))
    P=Puddle();[P.seg(s,w=2) for s,_ in tr];show('puddle',score(dv,[P.seg(s,False,2) for s,_ in dv]))
    R=grid(tr,dv,dict(p0=.5,ref=1),wp=(0,.5,1),th=(-5,-4,-3,-2.5,-2,-1,0,1),pr=(2,),burn=(500,))
    for r,k,n in R[:8]:show(str(list(k.values())),r)
