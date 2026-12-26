import subprocess,re,pickle,os,cmudict,random
from collections import Counter
ids=[11,12,16,45,55,74,76,120,113,146,236,271,289,500,514,98,1400,1342,1260,1661,345,35,36,43,1874,778,1597,2591,158,161,730,766,2852,1155,244,164,103,768,174,60]
ps=[]
for i in ids:
    p=f'/tmp/gut/{i}.txt'
    if not os.path.exists(p) or os.path.getsize(p)<5000:ps.append(subprocess.Popen(['curl','-sS','-m','90','-o',p,f'https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt']))
    if len(ps)==5:[q.wait() for q in ps];ps=[]
[q.wait() for q in ps]
A=pickle.load(open('/tmp/audio.pkl','rb'));test=set();nt=0
from a1 import D
for k,X,T in D:
    w=[x[2].lower() for x in T[0] if x[2]!='<eps>'];test|={tuple(w[i:i+6]) for i in range(len(w)-5)}
print('test 6-grams',len(test));d=cmudict.dict();O=[]
for i in ids:
    s=open(f'/tmp/gut/{i}.txt',encoding='utf8',errors='ignore').read()
    m=re.search(r'\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF',s,re.S);s=(m.group(1) if m else s).replace('’',"'").replace('\r','')
    w=re.findall(r"[a-z']+",s.lower());hit=sum(tuple(w[j:j+6]) in test for j in range(len(w)-5))
    t=re.search(r'Title: (.*)',open(f'/tmp/gut/{i}.txt',errors='ignore').read());print(i,t and t.group(1),len(w),'overlap',hit)
    if hit>15:continue
    P=[]
    for x in re.split(r'[.,;:!?()"“”\[\]_—*]|--|\n\s*\n',s):
        z=[a.strip("'") for a in re.findall(r"[a-z']+",x.lower())];z=[a for a in z if a]
        if z and len(z)<=25 and all(a in d for a in z):P.append([[re.sub(r'\d','',p) for p in d[a][0]] for a in z])
    O+=[P[j:j+200] for j in range(0,len(P),200)]
random.Random(0).shuffle(O);O=[x for y in O for x in y];print(len(O),sum(map(len,O)));pickle.dump(O,open('/tmp/stories.pkl','wb'))
