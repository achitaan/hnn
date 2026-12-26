from ear import *
C=pickle.load(open('/tmp/cells.pkl','rb'))
def al(rows):
    o=[]
    for k,X,y,T in rows:
        t,c,d=C[k];q=np.arange(len(y))*10+12.5;i=np.clip(np.searchsorted(t,q-5),0,len(t)-1);o.append((k,X,y,T,c[i],d[i]))
    return o
TR=al(feat(TRS));DV=al(feat(DEVS))
N=np.ones((2500,K))*.05
for k,X,y,T,c,d in TR:np.add.at(N,(c,y[:,None]),1)
N*=1;P=N/N.sum(1,keepdims=True);pr=N.sum(0)/N.sum();L=np.log(P/pr)
if __name__=='__main__':
    for s in(.1,.2,.4,1):
        a=np.concatenate([((s*L[c].sum(1)+np.log(pr)).argmax(1)==y)[y!=K-1] for k,X,y,T,c,d in DV]);print('cells by counting, scale',s,'frames',a.mean().round(3))
    g=lambda R:[(k,np.c_[X,L[c].mean(1)].astype(np.float32),y,T) for k,X,y,T,c,d in R]
    h=lambda R:[(k,np.c_[L[c].mean(1)[np.clip(np.arange(len(y))[:,None]+np.array([-8,-4,0,4,8]),0,len(y)-1)].reshape(len(y),-1)].astype(np.float32),y,T) for k,X,y,T,c,d in R]
    for name,m in(('cells',h),('both',g),('mine',lambda R:[r[:4] for r in R])):
        A,B=m(TR),m(DV);e=Ear().fit(A,384,70)
        er=nn=ok=tot=0
        for k,X,y,T in B[::12]:
            p,_=e.hear(X,.6,0.);q=[s for _,_,s in segs(p) if s!=K-1];r=[ix[z] for _,_,z in lab(T) if z!='sil'];er+=edit(r,q);nn+=len(r);w=y!=K-1;ok+=(p[w]//3==y[w]).sum();tot+=w.sum()
        print(name,f'sound error {er/nn:.3f} frames {ok/tot:.3f}',flush=True)
