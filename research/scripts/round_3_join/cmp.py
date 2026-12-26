import json,sys
A,B=[{(s,p):r for (s,p,_),r in json.load(open(f'/tmp/w/{n}.json'))} for n in sys.argv[1:3]]
for k in A:
    if k[1].startswith('free')!=('free' in sys.argv): continue
    for a,b in zip(A[k],B[k]):
        if a[1] and not b[1] and a[2]==b[2]:
            d=[x for x in b[4] if len(x)==6][:1]; c=[x[1] for x in b[4] if len(x)==2][:1]
            print(k[0],a[0][6:],'|',a[2],'|',a[3],'|',b[3],'|',*[f"{x[0]}@{x[1]} {x[2]}@{x[3]} {x[5]}" for x in d],c)
