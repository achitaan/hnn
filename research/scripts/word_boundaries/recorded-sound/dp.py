import subprocess,sys,time
from ev import *
def dpseg(lv,ngram,its,tr,dv,seed=1,tag=''):
    sy={};c=lambda x:chr(sy.setdefault(x,len(sy)+0x4e00) if lv=='syl' else ord(x))
    for n,X in(('t',tr),('d',dv)):
        open(f'/tmp/dp/{lv}{ngram}{tag}.{n}','w',encoding='utf8').write(''.join(' '.join([''.join(c(x) for x in s)])+'\n' for s,_ in X))
    f=f'/tmp/dp/{lv}{ngram}{tag}';a=['--b1','3000','--b2','100'] if ngram==2 else ['--b1','20']
    r=subprocess.run(['/tmp/dp/dpseg','--data-file',f+'.t','--eval-file',f+'.d','-o',f+'.o','--ngram',str(ngram),'--a1','0','--a2','0',*a,'--estimator','T','--mode','batch','--burnin-iterations',str(its),'--anneal-iterations',str(its),'--anneal-start-temperature','10','--anneal-a','10','--hypersamp-ratio','0','--init-pboundary','0.5','--eval-maximize','1','--randseed',str(seed),'-d','0'],capture_output=True,text=True)
    out=open(f+'.o',encoding='utf8').read().strip('\n').split('\n')
    P=[]
    if len(out)<len(dv): return r.stderr[-500:]+r.stdout[-500:]
    for l,(s,b) in zip(out[-len(dv):],dv):
        p=[]
        for w in l.split(): p+=[0]*(len(w)-1)+[1]
        P.append(p[:-1]); assert len(p)==len(s),(l,s)
    return P
if __name__=='__main__':
    lv,ng,its=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);t=time.time()
    P=dpseg(lv,ng,its,items(lv,TR),items(lv,DV))
    if isinstance(P,str):print(P)
    else:show(f'dpseg {lv} {ng}gram {its}it {time.time()-t:.0f}s',score(items(lv,DV),P))
