import json,sys
repo=sys.argv[1]; d=json.load(open(repo+'/results/against_qwen_new_world.json'))['runs']
cols=[c for c in ('286fc2a','65f522e','df37be6') if any(r['words_of']==c and r['who']=='brain' and r['part']=='talk' for r in d)]
F='Qwen4-35B-A3B, full size, '
def g(w,who,h): return next((r for r in d if r['part']=='talk' and r['words_of']==w and r['who']==who and r['history']==h and r['run']==1),None)
rows=[('Brain','brain','all'),('Qwen4-35B, thinking, whole history',F+'thinking','all'),('Qwen4-35B, no thinking, whole history',F+'no thinking','all'),
('Qwen4-35B squeezed to 2 bits, no thinking, whole history','Qwen4-35B-A3B at 2 bits, no thinking','all'),('Qwen3.5-4B, no thinking, whole history','Qwen3.5-4B at 8 bits, no thinking','all'),
('Qwen4-35B, thinking, last three days',F+'thinking','last'),('Qwen4-35B, no thinking, last three days',F+'no thinking','last'),('Qwen4-35B, thinking, no history',F+'thinking','none'),('Qwen4-35B, no thinking, no history',F+'no thinking','none')]
head={'286fc2a':'`286fc2a`, newest','65f522e':'`65f522e`','df37be6':'`df37be6`, the brain before PR 60'}
t='| | '+' | '.join(head[c] for c in cols)+' |\n|---'*1+'|---'*len(cols)+'|\n'
for n,w,h in rows:
    c=[]
    for k in cols:
        r=g(k,w,h); c.append('' if not r else (f"**{100*r['right']:.1f}**" if w=='brain' else f"{100*r['right']:.1f}")+(f" ({len(r['marks'])} li{'ves' if len(r['marks'])>1 else 'fe'})" if len(r['marks'])<8 else ''))
    t+='| '+n+' | '+' | '.join(c)+' |\n'
c=next(c for c in cols if g(c,F+'thinking','all'))
names={'kept':'A fact that stayed the same','changed':'A fact that changed: how it is now','was':'... and how it was before','denied':'Something said not to be so','done':'What became of a thing somebody did something to','when':'When it was said','about':'What was said about a thing','did':'"Did I ever tell you that ..."','whom':'To what somebody did it','who':'Who did it','day':'What was said on an earlier day','never':'Never told: does it say so?','free':'Open wordings','new thing':'A new thing','new word':'An invented word','new way to ask':'New ways to ask'}
t2=f'By kind of question (wordings of `{c}`):\n\n| | Brain | Qwen4-35B, thinking | no thinking |\n|---|---|---|---|\n'
b,q1,q2=[g(c,x,'all')['by_kind'] for x in ('brain',F+'thinking',F+'no thinking')]
for k in b: t2+=f'| {names[k]} | {100*b[k]:.0f} | {100*q1[k]:.0f} | {100*q2[k]:.0f} |\n'
s=open(sys.argv[2]).read().replace('@@TALK@@',t.strip()).replace('@@KINDS@@',t2.strip())
open(sys.argv[3],'w').write(s)
