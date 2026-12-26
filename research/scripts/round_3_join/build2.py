import json,os,sys; sys.path.insert(0,'/home/user/hnn')
from neurogenesis.shared.scoring import paired
L=lambda p:json.load(open(p)); S=list(range(1001,1009)); R={}; G='/tmp/g/'
def row(part,k,a,b=None,name='main'):
    r={'now':a}
    if b is not None: r[name]=b; r['difference']=paired(a,b)._asdict()
    R.setdefault(part,{})[k]=r
seed=lambda d:{r['seed']:r for r in d}
a,b=seed(L(G+'talk2.json')['per_seed']),seed(L(G+'talkmain2.json')['per_seed'])
for sec in b[1001]:
    if sec=='seed' or sec not in a[1001]: continue
    for k in b[1001][sec]:
        try: row('one talk, fresh sentences',f'{sec}: {k}',[a[s][sec][k] for s in S],[b[s][sec][k] for s in S])
        except (KeyError,TypeError): pass
a,b=L(G+'memory2.json')['per_seed'],L(G+'memorymain2.json')['per_seed']
for k in a['1001']['remembers']: row('memory, fresh sentences',k,[a[str(s)]['remembers'][k] for s in S],[b[str(s)]['remembers'][k] for s in S])
b=seed(L('/mnt/project-files/qwen-comparison/brain_language_final.json')['results'][0]['per_seed']); a=seed(L(G+'language.json')['results'][0]['per_seed'])
row('language test','overall',[a[s]['overall'] for s in S],[b[s]['overall'] for s in S])
for k in b[1001]['sections']: row('language test',k,[a[s]['sections'][k] for s in S],[b[s]['sections'][k] for s in S])
def rd(p): return {(r[0],r[1]):r[2] for r in map(json.loads,open(p))}
q,b=rd(G+'qwen.jsonl'),rd('/mnt/project-files/qwen-comparison/brain_final.jsonl'); m=lambda d:sum(sum(v)/len(v) for v in d.values())/len(d); T="Qwen's questions"
row(T,'which thing is meant',[m(q['which',s]) for s in S],[m(b['which',s]) for s in S])
for k in('every turn','flawless conversations'): row(T,'talk, '+k,[q['talk',s][k] for s in S],[b['talk',s][k] for s in S])
row(T,'never told, right',[q['untold',s]['correct_description'] for s in S],[b['untold',s]['correct_description'] for s in S])
if os.path.exists(G+'memory4.ok'):
    a,b=L(G+'memory4.json')['per_seed'],L('/tmp/f/memory2.json')['per_seed']
    for k in a['1001']['remembers']: row('memory, the sentences before',k,[a[str(s)]['remembers'][k] for s in S],[b[str(s)]['remembers'][k] for s in S],'before the mend')
if os.path.exists(G+'hearing.ok'):
    A,B=L(G+'hearing.json')['per_seed'],L('/tmp/f/hearing.json')['per_seed']
    for p in dict.fromkeys(r['part'] for r in A):
        a,b=({r['seed']:r['scores'] for r in X if r['part']==p} for X in(A,B))
        for w in a[1001]:
            v=a[1001][w]
            for k in (v if isinstance(v,dict) else ()):
                try: row('spoken to',f'{p}, {w}: {k}',[a[s][w][k] for s in S],[b[s][w][k] for s in S],'before the mend')
                except (KeyError,TypeError): pass
if os.path.exists(G+'old.ok'):
    a=seed(L(G+'old.json')); g={r['seed']:r['scores'] for r in L('/tmp/fin/results/gadgets_final_old_skills.json')['per_seed'] if r['life']=='resident'}
    for k in g[1001]:
        if not k.endswith(': n') and k in a[1001]['scores']: row('older skills after 20 days alone',k,[a[s]['scores'][k] for s in S],[g[s][k] for s in S])
out={'what':'the joined brain of round 3 (PRs 51 to 58) after its everyday listener was mended, against main at 339dc3f, 8 final brains. "Fresh" sentences were written before looking for the cause and used once; a few that the lessons had too were replaced unseen and everything fresh was scored again (these are the second scores).','seeds':S,'scores':R}
if os.path.exists(G+'stories.ok'): out['stories']=L(G+'stories.json').get('summary')
json.dump(out,open('results/round_3_mended_final.json','w'),indent=1)
c=lambda f,t:open('results/'+t,'w').write(open(G+f).read())
a,b=L(G+'free2.json'),L(G+'freeoff2.json'); json.dump({'with the everyday listener':a,'without it':b},open('results/round_3_mended_free_talk_final.json','w'),indent=1)
c('ledger.jsonl','language_test_final_uses.jsonl')
if os.path.exists(G+'photos.ok'): c('photos.json','round_3_mended_photos_final.json')
for p,x in R.items():
    print('==',p)
    for k,r in x.items():
        d=r.get('difference'); av=lambda v:100*sum(v)/len(v)
        if not d or k in('all','overall') or d['low']>0 or d['high']<0: print(f"{k:55s}{av(r['now']):6.1f}"+(f"  {100*d['mean']:+.1f} ({100*d['low']:+.1f} to {100*d['high']:+.1f})" if d else ''))
