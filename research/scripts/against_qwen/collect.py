"""Collect the marks of all runs into two files of the repository. Usage: collect.py REPO [brain_286_folder [qwen_286_folder]]"""
import json, sys, glob, os
from pathlib import Path
repo=Path(sys.argv[1]); G=Path('/mnt/project-files/qwen-gpu/results/results'); Q=Path('/mnt/project-files/qwen-comparison')
NAMES={'brain':'brain','qwen4-35b-a3b-bf16':'Qwen4-35B-A3B, full size, no thinking','qwen4-35b-a3b-bf16-thinks':'Qwen4-35B-A3B, full size, thinking',
 'Qwen4-35B-A3B-UD-IQ2_XXS':'Qwen4-35B-A3B at 2 bits, no thinking','qwen3.5-4b-q8_0':'Qwen3.5-4B at 8 bits, no thinking'}
OLD,NEW,LAST='df37be6','65f522e','286fc2a'
sources=[(G/'new_world',OLD,1,None),(Q/'new_world_round3',NEW,1,None),(G/'new_world_round3',NEW,1,None),(G/'new_world_second_time',OLD,2,{'talk'})]
if len(sys.argv)>2: sources+=[(Path(f),LAST,1,{'talk'}) for f in sys.argv[2:]]
marked={}
for m in glob.glob('/tmp/out/marks_*.json'): marked.update(json.load(open(m)))
runs={}
for folder,words,run,only in sources:
    for f in sorted(folder.glob('final/*/*.json')):
        part=f.parent.name; who,history,seed=f.stem.rsplit('-',2)
        if only and part not in only: continue
        d=json.load(open(f)); d['marks']=marked[str(f)] if part=='talk' else d['marks']
        r=runs.setdefault((part,words,who,history,run),{'part':part,'words_of':words,'run':run,'who':NAMES[who],'history':history,'marks':{},'bill':{}})
        r['marks'][seed]={k:''.join('1' if x else '0' for x in v) for k,v in d['marks'].items()}
        for k,v in d.get('bill',{}).items(): r['bill'][k]=r['bill'].get(k,0)+v
out=[]
for r in runs.values():
    if r['part']=='home' and len(r['marks'])<8: continue     # controls that still run
    r['bill']=r['bill'] or None
    m=lambda s: sum(map(int,s))/len(s)
    kinds={}
    for s in r['marks'].values():
        for k,v in s.items(): kinds.setdefault(k,[]).append(m(v))
    r['by_kind']={k:round(sum(v)/len(v),4) for k,v in kinds.items()}
    r['right']=round(sum(sum(v)/len(v) for v in kinds.values())/len(kinds),4)
    n=sum(len(v) for s in r['marks'].values() for v in s.values())
    r['asked']=n
    out.append({k:r[k] for k in ('part','words_of','run','who','history','right','asked','by_kind','bill','marks')})
look={}
for f in sorted(G.glob('look_up/final/look_up/*.json')):
    d=json.load(open(f)); kind,pages=f.stem.split('-')[-2:]
    v=[x for y in d['marks'].values() for x in y]; look[f'{kind}, '+('12 passages' if pages=='pages' and kind=='quiz' else 'pages' if pages=='pages' else 'from its head')]={'right':sum(v)/len(v),'asked':len(v),'bill':d['bill']}
about=("Marks (1 right, 0 wrong) of the test neurogenesis.against_llm, final seeds. talk: ten days of talk, then 121 questions; home: errands after 20 days in a "
 "strange home, 10 kinds. words_of: the commit whose FINAL wordings (mind/held_out_memory.py) were used, and for the brain also its code; it matters, since "
 "FINAL changed twice. right: the average over kinds. The home's tools and errands are the same in all.")
json.dump({'about':about,'runs':out,'look_up, Qwen4-35B-A3B full size, no thinking':look},open(repo/'results/against_qwen_new_world.json','w'),indent=None,separators=(',',':'))
for r in out: print(r['part'],r['words_of'],r['run'],r['who'],r['history'],r['right'],r['asked'],len(r['marks']))
print(look)
known={'about':'Brain of main at 339dc3f (8 brains) and Qwen3.5 without long thinking, final seeds and items: neurogenesis.against_llm.benchmark known. Errands (home) with an earlier text version of the living home.','qwen':[json.loads(l) for l in open(Q/'final.jsonl')],
 'brain':[dict(zip(('part','seed','result'),json.loads(l))) for l in open(Q/'brain_final.jsonl')],'brain_language':json.load(open(Q/'brain_language_final.json'))}
for b in known['brain']:
    if isinstance(b['result'],dict): b['result']={k:([sum(v),len(v)] if isinstance(v,list) and v and all(x in (0,1) for x in v) and len(v)>2 else v) for k,v in b['result'].items()}
json.dump(known,open(repo/'results/against_qwen_known_world.json','w'),separators=(',',':'))
