import json,sys
want=sys.argv[2].split(','); parts=sys.argv[3].split(',')
for (s,p,_),rows in json.load(open(f'/tmp/w/{sys.argv[1]}.json')):
    if p in parts:
        for r in rows:
            if not r[1] and any(r[0].endswith(w) for w in want):
                d=[x for x in r[4] if len(x)==6][:1]; c=[x[1] for x in r[4] if len(x)==2][:1]
                print(s,r[0][6:],'|',r[2],'|',r[3],'|',*[f"{x[0]}@{x[1]} {x[2]}@{x[3]} {'/'.join(x[4])} {x[5]}" for x in d],c)
