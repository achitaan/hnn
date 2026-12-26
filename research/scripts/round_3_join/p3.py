import sys; sys.path.insert(0,'/tmp/w')
from paper import *
def v_of(c): return 0 if (c[7] is not None and c[7]>0 and c[2]=='make') else 1
DO={'heat','cool','soak','drop'}
T={}
class Tr:
    W=4.0
    def __init__(s): s.t={}
    def note(s,case,a,b):
        for n in range(len(case)+1):
            k=s.t.setdefault(tuple(case[:n]),[0,0,0]); k[0]+=a;k[1]+=b;k[2]+=1
    def of(s,case):
        a=b=.5
        for n in range(len(case)+1):
            x,y,z=s.t.get(tuple(case[:n]),(0,0,0)); a,b=(x+s.W*a)/(z+s.W),(y+s.W*b)/(z+s.W)
        return a,b
grp=lambda w:'do' if w in DO else w
TALK={'describe','confirm','identify','same','add','remove','tell','define'}
lev=lambda v,st:str(sum(v>=x for x in st))
def feats(t,tl,l,ll,case,mode):
    first=grp(t)
    rel=case[2]; fam=case[4]
    if mode=='old': return tuple(case)
    if mode=='kind': return (*case,)[:2]+(first,)+tuple(case[2:])
    if mode=='kind0': return (first,case[1],lev(tl,(.3,1,2,3)),case[0],rel,fam)
    if mode=='diff': return (first,case[1],lev(tl-ll,(-1,-.3,0,.3,1,2)),fam,rel)
    if mode=='diff1': return (lev(tl-ll,(-1,-.3,0,.3,1,2)),first,case[1],fam,rel)
    if mode=='diff2': return (lev(tl-ll,(-1,-.3,0,.3,1,2)),grp(l) if l not in TALK else 'talk','talk' if t in TALK else first,first,case[1],fam)
def make(mode,which='hw'):
    out={}
    for s in(1,2,3,4):
        tr=Tr()
        for wants,text,is_,old,res in json.load(open(f'/tmp/w/tried{s}.json')):
            t,tl,l,ll,case,plain,_=res[which] if which else old
            if not same(t,l) and not plain: tr.note(feats(t,tl,l,ll,case,mode),same(t,wants),same(l,wants))
        out[s]=tr
    return out
def run(name,mode,A,B,cap=99,which='hw',minf=0):
    tr=make(mode,which) if mode else None
    D=defaultdict(lambda:defaultdict(list)); ask=defaultdict(list)
    for s,p,_,items in R:
        for part,kind,truth,text,c in items:
            if not c or len(c)<5: continue
            v=v_of(c)
            t,tl=c[0],c[1]; l,ll,case,(ft,lt),plain=(c[2],c[3],c[4],c[5],c[6]) if v==0 else (c[8],c[9],c[10],c[11],c[12])
            if same(t,l) or plain or tl>=cap: w=t
            else:
                if tr: ft,lt=tr[s].of(feats(t,tl,l,ll,case,mode))
                w=base(A,B)(t,tl,l,ll,ft,lt,case,c)
            g=['small' if part.startswith('small') else 'free' if part.startswith('free') else kind]
            if part.startswith('free') and('real' in kind or 'instr' in kind): g.append('real')
            for x in g: D[x][(s,kind if x in('free','real') else 0)].append(w!='ask' and good(truth,w,kind)); ask[x].append(w=='ask')
    print(f'{name:40}'+''.join(f"{k}:{100*np.mean([np.mean(x) for x in D[k].values()]):5.1f}/{100*np.mean(ask[k]):4.1f}  " for k in('how','make','why','small','free','real')))
if __name__=='__main__':
    for cap in(99,3,2.5,2,1.5): run(f'saved trust cap {cap}',None,.3,.5,cap)
    for m in('old','kind','kind0','diff','diff1','diff2'):
        for w in('hw','none'):
            run(f'{m} {w}',m,.3,.5,99,w)
        run(f'{m} cap 2',m,.3,.5,2)
