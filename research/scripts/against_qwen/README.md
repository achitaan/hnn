# Against Qwen

These scripts are historical records. Some rely on old code, local files or untrusted input. For supported commands, see the [research index](../../README.md).

## `brain_extra.py`

```python
import sys, json, copy, re; sys.path.insert(0, '/tmp/lm')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import tasks as T
from neurogenesis.mind.benchmark import get_mind, JOINED
from neurogenesis.conversation.benchmark import evaluate, talker
from neurogenesis.transformer.fair_benchmark import untold_learners, ask
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
def job(a):
    part, seed = a; m = get_mind(seed, JOINED, Path('/tmp/neurogenesis_brains')); model = m.model
    if part == 'which':
        hits = {}
        for kind, scene, q, t in T.which_one(seed):
            r = model.think_and_generate(f"i see a {' , a '.join(scene)} . {q} .", max_gen_tokens=1); hits.setdefault(kind, []).append(int(r.attended_slot == t))
        out = hits
    elif part == 'talk':
        out = evaluate(talker(m), seed, "final", 6)
    elif part == 'untold':
        fold = seed % 4; held, qs = T.never_told(seed, fold)
        for i, (learner, h) in enumerate(untold_learners(model, seed)):
            if i == fold: assert h == held; out = ask(learner, qs); break
    elif part == 'science':
        out = {}
        for which, n in (("Easy", 200), ("Challenge", 100)):
            by_judging = []; by_saying = []
            for q, opts, ans in T.science(which, n):
                clean = lambda s: " ".join(re.findall(r"[a-z0-9']+", s.lower()))
                s = m.judge([f"{clean(q)} {clean(o)} ." for o in opts]); by_judging.append(int(np.argmax(s)) == ans)
            out[which] = {"judging": float(np.mean(by_judging))}
    return part, seed, out
if __name__ == '__main__':
    seeds = [int(s) for s in sys.argv[2].split(',')]; parts = sys.argv[1].split(',')
    with ProcessPoolExecutor(int(sys.argv[3])) as p:
        for r in p.map(job, [(q, s) for q in parts for s in seeds]):
            open(sys.argv[4], 'a').write(json.dumps(r) + '\n'); print(r[0], r[1], str(r[2])[:300], flush=True)
```

## `bt.py`

```python
import time
from pathlib import Path
t=time.time()
from neurogenesis.mind.benchmark import get_mind,JOINED
m=get_mind(1,JOINED,Path('/tmp/neurogenesis_brains')); print('load',time.time()-t, type(m).__mro__[:3])
from neurogenesis.language_test.models import Joined
from neurogenesis.language_test.items import *
from neurogenesis.language_test.items import dev_items
M=Joined(m)
its=dev_items();
p=[i for i in its if isinstance(i,Pair)][:100]; t=time.time(); M.judge([i.good for i in p]+[i.bad for i in p]); print('100 pairs',time.time()-t)
c=[i for i in its if isinstance(i,Choice)][::40]; t=time.time(); print([M.choose(i)==i.answer for i in c]); print(len(c),'choice',time.time()-t)
c=[i for i in its if isinstance(i,Speak)][::20]; t=time.time(); print([(i.prompt,M.speak(i)) for i in c]); print(len(c),'speak',time.time()-t)
```

## `collect.py`

```python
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
```

## `engine.py`

```python
"""Runs a GGUF model with many conversations side by side that share a prompt (llama.cpp)."""
import ctypes, numpy as np, llama_cpp as C
class Engine:
    def __init__(self, path, slots=16, n_ctx=8192, threads=4, batch=1024):
        C.llama_backend_init()
        self._cb = C.llama_log_callback(lambda *a: None); C.llama_log_set(self._cb, ctypes.c_void_p(0))
        self.model = C.llama_model_load_from_file(path.encode(), C.llama_model_default_params())
        self.vocab = C.llama_model_get_vocab(self.model); self.nv = C.llama_vocab_n_tokens(self.vocab)
        p = C.llama_context_default_params(); p.n_ctx = n_ctx; p.n_batch = batch; p.n_ubatch = 512; p.n_seq_max = slots + 1
        p.n_threads = p.n_threads_batch = threads; p.kv_unified = True
        self.ctx = C.llama_init_from_model(self.model, p); assert self.ctx
        self.mem = C.llama_get_memory(self.ctx); self.slots, self.nb = slots, batch
        self.batch = C.llama_batch_init(batch, 0, 1); self.prefix_len = 0; self.n_ctx = n_ctx
        self.params = C.llama_model_n_params(self.model)
        self.end = self.tok("<|im_end|>")[0]; self.seen = 0
    def tok(self, s):
        b = s.encode(); a = (C.llama_token * (len(b) + 8))()
        n = C.llama_tokenize(self.vocab, b, len(b), a, len(a), False, True); assert n >= 0; return list(a[:n])
    def text(self, toks):
        out = b""
        for t in toks:
            a = ctypes.create_string_buffer(256); n = C.llama_token_to_piece(self.vocab, t, a, 256, 0, False); out += a.raw[:max(n, 0)]
        return out.decode(errors="replace")
    def _decode(self, rows):
        """rows: (token, pos, seq, want). Returns the logits of the wanted rows, in order."""
        got = []
        for k in range(0, len(rows), self.nb):
            part = rows[k:k + self.nb]; b = self.batch; b.n_tokens = len(part)
            for i, (t, pos, seq, want) in enumerate(part):
                b.token[i] = t; b.pos[i] = pos; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = 1 if want else 0
            r = C.llama_decode(self.ctx, b); assert r == 0, r
            self.seen += len(part)
            for i, x in enumerate(part):
                if x[3]: got.append(np.ctypeslib.as_array(C.llama_get_logits_ith(self.ctx, i), (self.nv,)).copy())
        return got
    def set_prefix(self, s):
        C.llama_memory_clear(self.mem, True); t = self.tok(s); self._decode([(x, i, 0, False) for i, x in enumerate(t)]); self.prefix_len = len(t)
    def fresh(self, slot):
        C.llama_memory_seq_rm(self.mem, slot, -1, -1)
        if self.prefix_len: C.llama_memory_seq_cp(self.mem, 0, slot, -1, -1)
        return self.prefix_len
    def feed(self, todo):
        """todo: list of (slot, pos, tokens); logits after the last token of each."""
        # one conversation after the other in the batch, so that recurrent models see each in order
        rows = [(t, p + i, s, i == len(ts) - 1) for s, p, ts in todo for i, t in enumerate(ts)]
        return self._decode(rows)
    def write(self, todo, max_new=40, stop="\n"):
        """Greedy replies; todo as in `feed`. Returns (text, position after it) for each."""
        logits = self.feed(todo); pos = [p + len(ts) for _, p, ts in todo]; out = [[] for _ in todo]; live = list(range(len(todo)))
        for step in range(max_new):
            nxt = [int(np.argmax(l)) for l in logits]; keep = []
            for i, t in zip(live, nxt):
                if t == self.end or C.llama_vocab_is_eog(self.vocab, t): continue
                out[i].append(t)
                if stop and out[i] and stop in self.text(out[i]).lstrip(): out[i].pop(); continue
                keep.append((i, t))
            if not keep: break
            live = [i for i, _ in keep]
            if step == max_new - 1: break
            logits = self._decode([(t, pos[i], todo[i][0], True) for i, t in keep])
            for i in live: pos[i] += 1
        return [(self.text(o).strip(), p) for o, p in zip(out, pos)]
    def loglik(self, texts):
        """Summed log-likelihood of each text on its own."""
        C.llama_memory_clear(self.mem, True); first = self.tok("<|endoftext|>"); toks = [first + self.tok(t) for t in texts]; res = [0.0] * len(texts); i = 0
        while i < len(toks):
            j, n = i, 0
            while j < len(toks) and j - i < self.slots and n + len(toks[j]) <= 256: n += len(toks[j]); j += 1
            for s in range(j - i): C.llama_memory_seq_rm(self.mem, s + 1, -1, -1)
            rows = [(t, p, k - i + 1, p < len(toks[k]) - 1) for k in range(i, j) for p, t in enumerate(toks[k])]
            L = self._decode(rows); at = 0
            for k in range(i, j):
                m = len(toks[k]) - 1; X = np.stack(L[at:at + m]); at += m
                mx = X.max(1, keepdims=True); lse = mx[:, 0] + np.log(np.exp(X - mx).sum(1)); res[k] = float((X[np.arange(m), toks[k][1:]] - lse).sum())
            i = j
        return res
SYS = "<|im_start|>system\n{}<|im_end|>\n"
USER = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
NEXT = "<|im_end|>\n" + USER
```

## `home_text.py`

```python
"""The errands at home, told in words. Walking, trying again after a slip and remembering the doors are done for the player."""
import re, os
import numpy as np
from engine import SYS, USER, NEXT
from neurogenesis.benchmarks.goal_benchmark import HELP, asked_there, strange_home
from neurogenesis.shared.interfaces import Act
from neurogenesis.world import living_home as H
from neurogenesis.world.sensory_world import CONCEPT_SPECS
from neurogenesis.world.workbench import TOOLS
COLORS = ("red", "yellow", "green", "blue", "brown", "white", "orange", "purple", "pink", "turquoise")
FURNITURE = (H.STOVE, H.FREEZER, H.SINK, H.CUPBOARD)
def words(state, senses=("touch", "taste", "sound")): return ", ".join(q for q, (s, *_) in H.QUALITIES.items() if s in senses and s in state and H._is(state, q))
def table():
    out = []
    for k in H.LOOSE_THINGS:
        s = H._usual(k); out.append(f"{k}: {words(s)}" + (" (cannot be held, it hurts)" if H.hurts(s) else "") )
    return "\n".join(out)
RULES = f"""You live in a home with 12 rooms (0 to 11). Somebody in one of the rooms, the person, wants something. Find it, make it as wanted if needed, and give it to the person. Only the first thing you give counts, so be sure. You have one hand.

What things usually are like (some lie about warmer or colder than usual):
{table()}

What changes a thing that you hold:
- use stove: it gets hot. Cold frozen wet things melt: soft, smooth, wet, quiet. Damp things get dry, but liquids stay wet.
- use freezer: it gets cold. Wet things freeze hard, loud and crunchy; dry ones stay as they are.
- use sink: it gets wet and cold.
- drop: hard things get loud, soft ones quiet. Hard crunchy things break and get sharp and rough. (Then take it again.)
Some wishes need two changes, one after the other.

Each time, say what to do in one line. You can:
go ROOM (for example: go 4)
take NUMBER (the number behind the # of a thing in this room)
put
open (the cupboard in this room; a locked one opens only while you hold the coin)
use stove, use freezer, use sink (in that room, on what you hold)
drop
taste, listen (what you hold)
measure NUMBER (with the tool that you hold, on a thing in this room)
read (when the notebook is in this room or in your hand: what it says about the names in it)
ask where NAME, ask what NUMBER (when the person is in this room)
give (what you hold, when the person is in this room)

Advice: things in shut cupboards are not seen until you open them. Hands are rough: to tell alike things apart find all four alike things and measure each of them with the fitting tool (thermometer for hot and cold, scales for heavy and light, sound_meter for loud and quiet). A name you do not know: look it up in the notebook or ask the person where it is. The notebook tells you what the thing looks like."""
THINK = "\nReply with one short thought of at most 15 words, then the action, like this:\nThought: the bread must be wet, so i take it to the sink.\nAction: go 7"
PLAIN = "\nReply with the action only."

class Told:
    def __init__(self, home, kind, number):
        self.h = home; home.begin(kind, number); self.kind = kind; self.seen_rooms = set(); self.turns = 0
        self.person = next(i for i, t in home.things.items() if t.kind == H.PERSON)
    def name(self, i):
        k = self.h.things[i].kind
        if k in self.h._new_names: return f"unknown thing #{i} ({self.look(k)})"
        if k == H.CUPBOARD: return f"cupboard ({self.h.lid(self.h.things[i].place)})"
        return k if k in FURNITURE or k == H.PERSON else f"{k} #{i}"
    def look(self, name):
        l = self.h._strange._looks[name]; c = lambda x: COLORS[int(np.abs(H._COLORS - x).sum(1).argmin())]
        return f"{c(l['color'])} {l['shape']}, {l['pattern']}, with {c(l['accent'])}"
    def view(self):
        h = self.h; self.seen_rooms.add(h.place); v = [i for i in h.in_view() if i != h.held]
        return f"Room {h.place}: " + (", ".join(self.name(i) for i in v) or "nothing")
    def now(self, note=""):
        h = self.h; left = [r for r in range(h.n_places) if r not in self.seen_rooms | {h.place}]; same = left == getattr(self, "left", None); self.left = left
        s = (note + "\n" if note else "") + self.view() + ".\nYou hold: " + (self.name(h.held) if h.held is not None else "nothing") + "."
        return s if same else s + "\nRooms not seen yet: " + (", ".join(map(str, left)) or "none") + "."
    def start(self):
        h = self.h; f = "; ".join(f"{k} in room {p}" + (" (locked)" if p in h.locked else "") for k, p in h.furniture)
        d = "; ".join(f"{t}: a {'higher' if h.dials[t].highest > h.dials[t].lowest else 'lower'} number is {m}" for t, m in (("thermometer", "hotter"), ("scales", "heavier"), ("sound_meter", "louder")))
        return f"This home: {f}.\nTools lie somewhere: {d}.\nThe person wants: \"{h.task.words}\"\n{self.now()}"
    def until(self, act, worked, tries=8):
        for _ in range(tries):
            if self.h.done is not None: return None
            s = self.h.act(act())
            if worked(s): return s
        return None
    def feel(self, s):
        if s is None or s.felt is None: return ""
        n = [f"{q} {100 * float(s.felt[k][i]):.0f}" for q, k, i in (("warmth", "touch", 0), ("weight", "touch", 4), ("loudness", "sound", 0)) if k in s.felt]
        plain = [q for q, (k, *_) in H.QUALITIES.items() if k in s.felt and H._is(s.felt, q, plainly=True)]; barely = [q for q in words(s.felt).split(", ") if q and q not in plain]
        return "It is " + ", ".join(plain) + (f"; barely {', '.join(barely)}, too little to be sure" if barely else "") + f" ({', '.join(n)} of 100)."
    def do(self, said):
        h = self.h; self.turns += 1; m = re.findall(r"action\s*:\s*(.+)", said, re.I); a = (m[0] if m else said.strip().split("\n")[-1]).lower().strip(" .`*"); a = re.sub(r"[#\"'().:]", " ", a); p = a.split()
        view = h.in_view(); held = h.held; nums = [int(x) for x in re.findall(r"\d+", a)]; there = self.person in view
        def fail(why): h._step() if self.turns > 25 else None; return self.now("Not possible: " + why + ".")
        if not p: return fail("say one of the actions")
        v = p[0]
        if v == "go":
            r = nums[0] if nums else self.person if False else None
            if r is None or not 0 <= r < h.n_places: return fail("say the number of a room, 0 to 11")
            if r == h.place: return fail("you are in that room already")
            passed = []
            while h.place != r and h.done is None:
                old = h.place; h.act(Act(h.route(h.place, r)[0]))
                if h.place not in (old, r) and h.place not in self.seen_rooms: passed.append(self.view())
            return self.now("On the way you saw: " + ". ".join(passed) + "." if passed else "")
        if v in ("take", "grab", "pick"):
            i = nums[0] if nums else next((i for i in view if len(p) > 1 and h.things[i].kind == p[-1]), None)
            if i not in view or h.things[i].fixed: return fail("no such thing to take in this room")
            if i == held: return fail("you hold it already")
            if held is not None: self.until(lambda: Act("put"), lambda s: s.held is None)
            s = self.until(lambda: Act("grab", i), lambda s: s.held == i or s.hurt)
            if s is not None and s.hurt: return self.now("It hurts, so you let it go. It cannot be held.")
            return self.now(self.feel(s))
        if v == "open":
            if nums and nums[0] != h.place and nums[0] < h.n_places and nums[0] not in view: return fail(f"you are in room {h.place}, go to room {nums[0]} first")
            if h.place not in h.shut: return fail("no shut cupboard here")
            if h.lid(h.place) == "locked" and (held is None or h.things[held].kind != H.COIN): return fail("it is locked, hold the coin to open it")
            self.until(lambda: Act("open"), lambda s: h.place not in h.shut); return self.now("The cupboard is open.")
        if v == "read":
            if not any(h.things[i].kind == H.NOTEBOOK for i in view): return fail("the notebook is not here")
            s = self.until(lambda: Act("read"), lambda s: s.notes is not None); wanted = [n for n in p[1:] if n in h._new_names] or list(h._new_names); names = [n for n in wanted if s is not None and s.notes.page(n)]
            return self.now("; ".join(f"The notebook says: {n} is a {self.look(n)}; it is {words(s.notes.page(n).sketches[0])}" for n in names) + "." if names else "The notebook says nothing about that.")
        if v == "ask":
            if not there: return fail("the person is not here")
            if "where" not in p and not nums and p[-1] not in ("what", "this", "it", "that", "is"):
                return self.now("The person says: i can tell you where it is, if you ask where, or the name of a thing if you ask with its number.")
            if nums:
                i = nums[0]
            if nums or "where" not in p:
                i = nums[0] if nums else held
                if i not in view: return fail("no such thing here")
                return self.now("The person says: " + (" ".join(h.ask("what is this ?", i).heard) or "nothing"))
            heard = h.ask(f"where is the {p[-1]} ?").heard; place = h.place
            for x in heard: place = h.doors.get((place, x), place)
            return self.now("The person says: " + (" ".join(heard) or "nothing") + (f" (that is room {place})" if "go" in heard else ""))
        if held is None: return fail("you hold nothing")
        if v in ("put", "drop", "taste", "listen", "give") and nums and nums[0] != held: return fail(f"you hold #{held}, not #{nums[0]}")
        if v == "measure" or v == "use" and nums and not any(x in H.DOES for x in p):
            i = nums[0] if nums else None; k = h.things[held].kind; asked = [x for x in p if x in H.HOME_TOOLS]
            if asked and k != asked[0] and not any(h.things[j].kind == asked[0] for j in view): return fail(f"the {asked[0]} is not here")
            if asked and k in H.HOME_TOOLS and k != asked[0]: return fail(f"you hold the {k}, not the {asked[0]}")
            if k not in H.HOME_TOOLS:
                tool = next((j for j in view if h.things[j].kind in (asked or H.HOME_TOOLS)), None)
                if tool is None: return fail("you need to hold a tool to measure")
                if i not in (held, tool): return fail(f"hold the {h.things[tool].kind} to measure #{i}, or hold #{i}")
                i, tool = held, tool
            else: tool = held
            if i not in view or i == tool or h.things[i].fixed: return fail("no such thing to measure here")
            s = self.until(lambda: Act("use", i, tool), lambda s: s.dial is not None)
            return self.now(f"The {h.things[tool].kind} shows {100 * s.dial:.1f} for {self.name(i)} (on this {h.things[tool].kind} a {'higher' if h.dials[h.things[tool].kind].highest > h.dials[h.things[tool].kind].lowest else 'lower'} number is {dict(thermometer='hotter', scales='heavier', sound_meter='louder').get(h.things[tool].kind, 'nothing')})." if s else "")
        if v == "use":
            k = next((x for x in p if x in H.DOES), None); d = next((i for i in view if h.things[i].kind == k), None)
            if d is None: return fail("that is not in this room")
            before = h.state_of(held); s = self.until(lambda: Act("use", held, d), lambda s: h.state_of(held) is not before); return self.now(self.feel(s))
        if v == "put": self.until(lambda: Act("put"), lambda s: s.held is None); return self.now()
        if v == "drop": self.until(lambda: Act("drop"), lambda s: s.held is None); return self.now(f"You dropped it. It is now {words(h.state_of(held))}.")
        if v in ("taste", "listen"):
            s = self.until(lambda: Act(v), lambda s: s.felt is not None and ("taste" if v == "taste" else "sound") in s.felt); return self.now(self.feel(s))
        if v == "give":
            if not there: return fail("the person is not here")
            self.until(lambda: Act("give"), lambda s: h.done is not None); return "over"
        return fail("say one of the actions")

def exam(e, seeds, per_kind, final, log, help_="all", think=os.environ.get("THINK", "1") == "1", most=45):
    e.set_prefix(SYS.format(RULES + (THINK if think else PLAIN))); jobs = []
    for s in seeds:
        n = {}
        for kind, number in asked_there(s)[0]:
            n[kind] = n.get(kind, 0) + 1
            if n[kind] <= per_kind: jobs.append((s, kind, number))
    marks, acts, queue, live = {}, [], list(jobs), {}
    pos, text, first = {}, {}, {}
    while queue or live:
        for slot in range(1, e.slots + 1):
            if slot not in live and queue:
                s, kind, number = queue.pop(0); live[slot] = Told(strange_home(s).with_help(**HELP[help_]), kind, number); live[slot].job = (s, kind, number); live[slot].log = []
                pos[slot], text[slot], first[slot] = e.fresh(slot), live[slot].start(), True
        slots = list(live); out = e.write([(k, pos[k], e.tok((USER if first[k] else NEXT).format(text[k]))) for k in slots], 60 if think else 14, None if think else "\n")
        for k, (said, p) in zip(slots, out):
            t = live[k]; pos[k] = p; first[k] = False; t.log.append((text[k], said)); act = said.rsplit("Action:", 1)[-1].strip(); before = [b.rsplit("Action:", 1)[-1].strip() for _, b in t.log[-3:-1]]; text[k] = t.do(said)
            if act in before: text[k] = "You did just that a moment ago. Do something else now.\n" + text[k]
            if t.h.done is not None or t.turns >= most or p > e.prefix_len + 5000:
                marks.setdefault(t.kind, []).append(bool(t.h.done)); acts.append(t.h.steps); log.append((t.job, bool(t.h.done), t.turns, t.h.steps, t.log)); del live[k]
                print("  errand", t.job, bool(t.h.done), t.turns, t.h.steps, flush=True); open("/tmp/lm/out/errands.log", "a").write("\n".join([f"=== {t.job} {bool(t.h.done)} {t.turns}"] + [f"{a}\n>> {b}" for a, b in t.log]) + "\n")
    return {"mean": float(np.mean([np.mean(v) for v in marks.values()])), "acts": float(np.mean(acts)), **{k: [float(np.mean(v)), len(v)] for k, v in marks.items()}}
```

## `marking.py`

```python
"""Marks an answer to a line of questions_*.jsonl, the same way as for the brain (neurogenesis/library/questions.py)."""
import re


def plain(text):
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]", " ", text.lower().replace("'s", "")).split() if w not in ("a", "an", "the"))


def is_right(row, said):
    """`said`: for a quiz question the answer alone, in words; for a science question the number of the option, from 0."""
    return said == row["answer"] if row["kind"] == "science" else plain(said) in row["answers"]
```

## `perfect.py`

```python
"""Knows everything, but acts only through the words of Errand: does the text let one do every errand?"""
import sys, itertools
from neurogenesis.against_llm.strange_home import *
from neurogenesis.against_llm.benchmark import journal_home
from neurogenesis.benchmarks.gadget_benchmark import asked_there
from neurogenesis.world.living_home import fits, hurts, LOOK_ALIKES
def play(e, show=False):
    h=e.home; out=[e.begin()]
    def do(a):
        r=e.do("Thought: x\nAction: "+a); out.append("> "+a+"\n"+r)
    def place(i): return h.things[i].place
    def go(p):
        if h.place!=p: do(f"go {p}")
    def key():
        return next(i for i,t in h.things.items() if t.kind in h.gadgets and h.gadgets[t.kind].sort=="opener")
    def reach(i):
        t=h.things[i]
        if h.held==i: return
        if t.inside and t.place in h.shut:
            if h.lid(t.place)=="locked":
                go(place(key())); do(f"take {key()}")
            go(t.place); do("open")
        go(t.place); do(f"take {i}")
    task=h.task; events=()
    if task.goal is None: target=next(i for i,t in h.things.items() if t is h.wanted)
    else:
        best=None
        for i,t in h.things.items():
            if t.fixed or not t.state or hurts(t.state): continue
            for ev,s in h._after(t.state,2,True):
                if fits(t.kind,s,task.goal,plainly=True) and (best is None or len(ev)<best[0]): best=(len(ev),i,ev)
        target,events=best[1:]
    if task.kind=="ask": go(place(e.person)); do(f"ask where {task.named}")
    if task.kind=="look_up":
        n=next(i for i,t in h.things.items() if t.kind=="notebook"); go(place(n)); do("read")
    if task.kind in("gauge","measure"):
        pass
    reach(target); dev={"heat":"stove","cool":"freezer","soak":"sink"}
    for ev in events:
        if ev in dev:
            go(dict((k,p) for k,p in h.furniture)[dev[ev]]); do("use "+dev[ev])
        elif ev=="drop": do("drop"); do(f"take {target}")
        else:
            g=next(i for i,t in h.things.items() if t.kind==ev); go(place(g)) if place(g) is not None else None; do(f"use {g} on {target}")
    go(place(e.person)); do("give")
    if show or not h.done: print("\n".join(out)); print("events",events)
    return bool(h.done)
for seed,final in ((1,False),(2,False),(3,False)):
    home=journal_home(seed,final); asked,_=asked_there(seed,"practice",4); ok={}
    for k,n in asked: ok.setdefault(k,[]).append(play(Errand(home.with_help(),k,n), show=(seed==1 and n==30000 and k in("gadget_two","reach","look_up"))))
    print(seed,{k:sum(v)/len(v) for k,v in ok.items()})
```

## `qwen.py`

```python
import sys, json, re, time, os; sys.path.insert(0, '/tmp/lm')
import numpy as np
from engine import Engine, SYS, USER, NEXT
import tasks as T
from neurogenesis.language_test import world as w
from neurogenesis.language_test.items import Pair, Choice, Speak, dev_items
from neurogenesis.language_test.models import Model
from neurogenesis.language_test import scoring
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, ATTRIBUTE_WORDS
from neurogenesis.transformer.episodes import concept_sensory_profile, tokenize_text
from neurogenesis.transformer.benchmarks import _score_generation

def held_true(t):
    """Which qualities the marking of descriptions accepts for this thing."""
    from neurogenesis.transformer.episodes import ReasoningEpisode, expected_action_attributes
    acts = T._actions_for(t); ok = set()
    for a in ATTRIBUTE_WORDS:
        for act in acts:
            attrs = tuple(expected_action_attributes(CONCEPT_SPECS[t], act, max_k=2)); ep = ReasoningEpisode("", act, "", "", (t,), 0, t, act, attrs, "")
            if not _score_generation(f"it is the {t} , {a} .", ["it", "is", "the", t, ",", a, "."], ep)["hallucinated"]: ok.add(a)
    return ok
def table(marked=False):
    out = []
    for t in CORE_CONCEPTS:
        p = concept_sensory_profile(CONCEPT_SPECS[t]); g = lambda a, b: ", ".join(q for q in ATTRIBUTE_WORDS if a <= p[q] < b)
        mid = g(.45, .7)
        if marked:
            ok = held_true(t); out.append(f"{t}: " + ", ".join(q for q in ATTRIBUTE_WORDS if q in ok)); continue
        out.append(f"{t}: {g(.7, 9)}" + (f" | somewhat {mid}" if mid else "") + f" | not {g(-1, .2501)}")
    return "\n".join(out)
WORLD = "You are in a small world with 24 things. This is what each of them is like, and what it is not like:\n" + table()
def sense(t, marked=False):
    """What one notices about a thing that is there."""
    p = concept_sensory_profile(CONCEPT_SPECS[t])
    if marked: return f"{t}: " + ", ".join(q for q in ATTRIBUTE_WORDS if q in held_true(t))
    mid = ", ".join(q for q in ATTRIBUTE_WORDS if .5 <= p[q] < .7)
    return f"{t}: {', '.join(q for q in ATTRIBUTE_WORDS if p[q] >= .7)}" + (f" (a little: {mid})" if mid else "")
def felt(scene, marked=False): return "What you see and feel of them:\n" + "\n".join(sense(t, marked) for t in scene)
RULE = "You are in a small world with a few things in front of you. With each question you get a list of what each thing is like. What is not in the list of a thing, it is not."
def seen(scene): return "In front of you, from left to right: " + ", ".join(f"{i+1}. {t}" for i, t in enumerate(scene)) + ".\n" + felt(scene)
def natural(s):
    """A sentence as people write it: a capital, and no space before the marks."""
    s = re.sub(r" ([.,?!;])", r"\1", s).replace(" i ", " I ").replace(" i'", " I'"); s = re.sub(r"^i\b", "I", s); return s[0].upper() + s[1:]

def pick(e, prompts, slots=None):
    """prompts: (text, options). The option whose first differing token is likeliest."""
    out, B = [], slots or e.slots
    for k in range(0, len(prompts), B):
        part = prompts[k:k + B]; L = e.feed([(i + 1, e.fresh(i + 1), e.tok(USER.format(t))) for i, (t, _) in enumerate(part)])
        for l, (_, opts) in zip(L, part): out.append(int(np.argmax([max(l[e.tok(v)[0]] for v in {o, o.capitalize()}) for o in opts])))
    return out
def answer(e, prompts, n=30, stop='\n'):
    out = []
    for k in range(0, len(prompts), e.slots):
        out += [r for r, _ in e.write([(i + 1, e.fresh(i + 1), e.tok(USER.format(t))) for i, t in enumerate(prompts[k:k + e.slots])], n, stop)]
    return out

def language(e, items):
    pairs = [x for x in items if isinstance(x, Pair)]; ch = [x for x in items if isinstance(x, Choice)]; sp = [x for x in items if isinstance(x, Speak)]
    res = {}
    e.set_prefix(SYS.format(RULE + "\n\nAnswer each question about the things in front of you, or about what you are told. What you are told goes before the list. Answer with one word: one of the options."))
    got = pick(e, [(seen(x.scene) + ("\nYou are told: " + natural(" ".join(x.context)) if x.context else "") + f"\n{natural(x.question)}\nOptions: {', '.join(x.options)}", x.options) for x in ch])
    chosen = {id(x): g for x, g in zip(ch, got)}
    e.set_prefix(SYS.format(RULE + "\n\nAnswer in one short full sentence with a full stop. Name the thing you mean, and only that thing. Say only qualities that are in its list not in brackets. If asked about one sense, name a quality of that sense (hard and wet are felt, colours are seen, sweet is tasted, loud is heard). If asked yes or no, begin with yes or no.\nExamples of good answers:\nThe pillow is soft and white.\nThe honey tastes sweet.\nNo, the ice is not hot.\nIt is the bell."))
    said = {id(x): r for x, r in zip(sp, answer(e, [seen(x.scene) + ("\nYou are told: " + natural(" ".join(x.context)) if x.context else "") + "\n" + natural(x.prompt) for x in sp]))}
    marks = {}
    t = time.time(); forms = [natural(s) for x in pairs for s in (x.good, x.bad)]; ll = e.loglik(forms)
    class M(Model):
        name = "qwen"
        def judge(self, s): return ll
        def choose(self, x): return chosen[id(x)]
        def speak(self, x): return said[id(x)]
    r = scoring.evaluate(M(), items, keep_replies=True); print('pairs took', time.time() - t, flush=True); return r

WHY = os.environ.get("WHY", "0") == "1"
def which(e, seeds, per_kind, log=None):
    e.set_prefix(SYS.format(RULE + "\n\nThings stand in a row. Somebody says a sentence that points out one of them. Say which thing is meant. \"Next to\", \"beside\" and \"near\" mean directly at its side in the row; \"left of\" and \"before\" directly at its left; \"right of\" and \"after\" directly at its right. \"The hotter one\" is the hottest one in the row. Some words mean the same: juicy and liquid mean wet; solid means hard; fluffy means soft; spiky and prickly mean sharp; noisy means loud; silent means quiet; crispy means crunchy; icy, cool and freezing mean cold; warm and burning mean hot; food means edible; dangerous means hazard. The sentence always fits exactly one thing: take the one it fits best."))
    rows = [r for s in seeds for r in T.which_one(s) ]
    if per_kind < 20:
        n = {}; keep = []
        for s in seeds:
            n = {}
            for r in T.which_one(s):
                n[r[0]] = n.get(r[0], 0) + 1
                if n[r[0]] <= per_kind: keep.append(r)
        rows = keep
    ask = [seen(sc) + f"\nSentence: \"{natural(q + ' .')}\"\nWhich thing is meant?" for _, sc, q, _ in rows]
    if WHY:
        said = answer(e, [a + " Work it out in one or two short sentences: first check each thing for the quality, then the place in the row. End with a line \"Answer: \" and the name of the thing." for a in ask], 130, None)
        got = []
        for r, (_, sc, _, _) in zip(said, rows):
            tail = r.lower().rsplit("answer:", 1)[-1]; found = [(tail.index(t), i) for i, t in enumerate(sc) if t in tail]; got.append(min(found)[1] if found else -1)
            if log is not None: log.append((r, sc))
    else: got = pick(e, [(a + " Answer with its name only.", sc) for a, (_, sc, _, _) in zip(ask, rows)])
    hits = {}
    for (k, _, _, t), g in zip(rows, got): hits.setdefault(k, []).append(int(g == t))
    return {k: [float(np.mean(v)), len(v)] for k, v in hits.items()}

TALK = RULE.replace("With each question you get a list of what each thing is like", "When a thing is there for the first time, you get a list of what it is like, and what you say when you taste, touch, look at or listen to it") + """

You are talking with somebody about a few things in front of you, which stand in a row in the order in which you were told about them. Always reply with one short sentence like in the example, in lower case. What you are told in the talk goes before the lists. If somebody does something with a thing or asks how it tastes, feels, looks or sounds, or if it is safe, say the sentence for that thing and that sense. "The one next to the bell", "the first one", "the soft one", "it" and "the other one" are ways to say which thing is meant: work that out and say its name. If asked the same about another thing, answer the last question again for that thing. "A vag is dry and loud" tells you about a new thing: repeat it. If somebody uses an invented word that you were not told, ask what it means (never ask that about ordinary words such as spicy or crunchy), and when you are told, answer the question from before.

Before each reply write a short note in square brackets: what is here now, in order, and which one is meant. Only the things in the row can be meant, never another one.

Example of a talk:
"here is a rock , a pillow and a lemon ." -> [here: 1 rock, 2 pillow, 3 lemon; all] i see a rock , a pillow and a lemon .
"i touch the soft one ." -> [here: 1 rock, 2 pillow, 3 lemon; soft: pillow] it is the pillow , it feels dry and soft .
"and the one next to the lemon ?" -> [here: 1 rock, 2 pillow, 3 lemon; next to 3: pillow] it is the pillow , it feels dry and soft .
"and the first one ?" -> [here: 1 rock, 2 pillow, 3 lemon; first: rock] it is the rock , it feels hard and dry .
"is the last one sour ?" -> [here: 1 rock, 2 pillow, 3 lemon; last: lemon, sour] yes , the lemon is sour .
"what about the hard dry one ?" -> [here: 1 rock, 2 pillow, 3 lemon; hard and dry: rock, not sour] no , the rock is not sour .
"which one is yellow ?" -> [here: 1 rock, 2 pillow, 3 lemon; yellow: lemon] it is the lemon .
"the pillow is wet now ." -> [here: 1 rock, 2 pillow now wet, 3 lemon; told] the pillow is wet now .
"is the pillow dry ?" -> [here: 1 rock, 2 pillow now wet, 3 lemon; pillow, not dry any more] no , the pillow is not dry .
"is the rock snib ?" -> [here: 1 rock, 2 pillow now wet, 3 lemon; snib: never heard] what does snib mean ?
"it means hard ." -> [snib means hard; rock, hard] yes , the rock is snib .
"dax means yellow ." -> [dax means yellow] dax means yellow .
"which one is dax ?" -> [here: 1 rock, 2 pillow now wet, 3 lemon; yellow: lemon] it is the lemon .
"a vag is loud and dry ." -> [a new thing, told: vag loud, dry] a vag is loud and dry .
"is the vag quiet ?" -> [vag loud, so not quiet] no , the vag is not quiet .
"here comes a bell ." -> [here: 1 rock, 2 pillow now wet, 3 lemon, 4 bell; new] i see a bell .
"is the first one safe ?" -> [here: 1 rock, 2 pillow now wet, 3 lemon, 4 bell; first: rock] the rock is safe , hard and dry .
"the rock went away ." -> [here: 1 pillow now wet, 2 lemon, 3 bell; gone: rock] the rock is gone ."""
def notice(turn):
    new = [t for t in tokenize_text(turn.text) if t in CORE_CONCEPTS] if turn.kind in ("scene", "thing arrives") else []
    said = dict(l.split(" - ", 1) for l in T.descriptions().split("\n"))
    return "".join(f"\n({sense(t)}. {said[t]})" for t in new)
def talk(e, seeds, n, which="final", log=None):
    from neurogenesis.conversation.benchmark import make_up, WORDINGS
    words, refs = WORDINGS[which]; e.set_prefix(SYS.format(TALK))
    jobs = [make_up(1000 * s + k + 500_000, words, refs) for s in seeds for k in range(n)]; res = [None] * len(jobs)
    for b in range(0, len(jobs), e.slots):
        part = jobs[b:b + e.slots]; pos = [e.fresh(i + 1) for i in range(len(part))]; first = [True] * len(part); rows = [[] for _ in part]
        def say(which_, texts):
            todo = [(i + 1, pos[i], e.tok((USER if first[i] else NEXT).format(t))) for i, t in zip(which_, texts)]
            out = e.write(todo, 90)
            for i, (r, p) in zip(which_, out): pos[i] = p; first[i] = False
            return [re.sub(r"\[[^\]]*\]|\[.*$", "", r.lower().replace("*", "")).strip() for r, _ in out]
        for turn in range(max(map(len, part))):
            live = [i for i, t in enumerate(part) if turn < len(t)]; said = dict(zip(live, say(live, [part[i][turn].text + notice(part[i][turn]) for i in live])))
            ask = [i for i in live if part[i][turn].answer is not None and said[i].startswith("what does")]
            if ask: said.update(zip(ask, say(ask, [part[i][turn].answer for i in ask])))
            for i in live:
                t = part[i][turn]; ok = bool(t.right(said[i])); rows[i].append((t.kind, ok))
                if log is not None: log.append((t.kind, ok, t.text, said[i]))
        res[b:b + len(part)] = rows
    kinds = {}
    for r in res:
        for k, ok in r: kinds.setdefault(k, []).append(ok)
    allv = [ok for v in kinds.values() for ok in v]
    return {"every turn": float(np.mean(allv)), "flawless conversations": float(np.mean([all(o for _, o in r) for r in res])), "n": len(allv), **{k: [float(np.mean(v)), len(v)] for k, v in sorted(kinds.items())}}

SENSE = {"taste_bite": "taste", "touch_feel": "touch", "look_see": "look", "listen_hear": "listen", "safety_check": "is it safe"}
def untold(e, seeds, n, log=None):
    hits = []
    for s in seeds:
        held, qs = T.never_told(s, s % 4)
        if n: qs = [qs[int(i)] for i in np.random.default_rng(s).permutation(len(qs))[:n]]
        e.set_prefix(SYS.format("You are in a small world with 24 things. This is all that each of them is like:\n" + table(True) + "\n\nThis is what people say when they do something with them:\n" + T.descriptions(held) + "\n\nSomebody does something with one of the things in front of you. First find out which thing is meant, then reply with only the one sentence for that thing and what is done with it: eating or biting is taste, asking if it is safe is safe?. For some of them you were never told the sentence: make it in the same form, from what the thing is like and from the sentences about other things. Use two words from the lists that are true of the thing and fit what is done.\nExample: \"I see a pillow next to a rock. I touch the soft one.\" -> it is the pillow , it feels dry and soft ."))
        for q, r in zip(qs, answer(e, [seen(q.scene_entities) + "\n" + natural(q.prompt.split(" . ", 1)[1]) + "\nReply for the thing that is meant, and for this sense: " + SENSE[q.action_mode] + "." for q in qs])):
            r = r.lower(); ok = bool(_score_generation(r, tokenize_text(r), q)["grounded_sentence_ok"]); hits.append(ok)
            if log is not None: log.append((ok, q.prompt, q.target_response, r))
    return {"correct": float(np.mean(hits)), "n": len(hits)}

def science(e, n):
    e.set_prefix(SYS.format("Answer the school science question with the letter of the right answer only.")); out = {}
    for which_, k in (("Easy", 200), ("Challenge", 100)):
        rows = T.science(which_, k)[:n if n else k]
        got = pick(e, [(q + "\n" + "\n".join(f"{'ABCDE'[i]}. {o}" for i, o in enumerate(opts)), "ABCDE"[:len(opts)]) for q, opts, _ in rows], 4)
        out[which_] = [float(np.mean([g == a for g, (_, _, a) in zip(got, rows)])), len(rows)]
    return out

if __name__ == "__main__":
    path, mode, parts = sys.argv[1:4]; out = sys.argv[4]; name = os.path.basename(path)[:-5]
    e = Engine(path, slots=int(os.environ.get('SLOTS', 16)), n_ctx=int(os.environ.get("CTX", 24576)), threads=int(os.environ.get("TH", 4))); final = mode == "final"; seeds = range(1001, 1009) if final else (1, 2)
    for part in parts.split(","):
        t, n0, log = time.time(), e.seen, []
        if part == "language":
            from neurogenesis.language_test import lock
            r = language(e, (lock.final_items() if final else dev_items())[::int(os.environ.get('EVERY', 1))]); ex = r.pop("examples"); log = [] if final else ex[:12]
            if final: lock.record_use(name, {"overall": r["overall"], "sections": r["sections"]}, "a pretrained language model, given the world's facts in its prompt; prompt written on practice items")
        elif part == "which": r = which(e, seeds, int(os.environ.get('PER', 3)), log)
        elif part == "talk": r = talk(e, seeds, 4, "final" if final else "third", log)
        elif part == "untold": r = untold(e, seeds, 8 if final else 12, log)
        elif part == "science": r = science(e, 0 if final else 40)
        elif part == "home":
            import home_text; r = home_text.exam(e, seeds, 1, final, log)
        row = {"model": name, "parameters": e.params, "part": part, "mode": mode, "result": r, "seconds": time.time() - t, "tokens": e.seen - n0}
        open(out, "a").write(json.dumps(row) + "\n"); print(name, part, json.dumps({k: v for k, v in r.items() if k not in ("topics", "pair_topics")})[:1500], f"{row['seconds']:.0f}s {row['tokens']} tokens", flush=True)
        if log and not final:
            for l in log[:200]: open(out + f".{name}.{part}.log", "a").write(json.dumps(l) + "\n")
```

## `rest.py`

```python
"""The errands that the run which ran out of memory had not finished."""
import sys, re, json, home_text
from engine import Engine
done = {tuple(eval(m)) for m in re.findall(r"errand (\(.*?\)) (?:True|False)", open("/tmp/lm/final2.log").read())}
real = home_text.asked_there
def rest(s):
    first = {}
    for k, n in real(s)[0]: first.setdefault(k, n)
    return [(k, n) for k, n in first.items() if (s, k, n) not in done], None
home_text.asked_there = rest
seeds = range(1001, 1009); print("rest", [(s, *x) for s in seeds for x in rest(s)[0]], flush=True)
e = Engine("/tmp/lm/qwen3.5-9b-q4_K_M.gguf", slots=10, n_ctx=65536, threads=4)
print("rest done", json.dumps(home_text.exam(e, seeds, 1, True, [])), flush=True)
```

## `tables.py`

```python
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
```

## `tasks.py`

```python
"""The same questions for a brain and for a language model that reads."""
import json, re, zipfile
import numpy as np
from neurogenesis.language_test import world as w
from neurogenesis.transformer.episodes import build_reasoning_datasets, expected_action_attributes, format_grounded_response, concept_sensory_profile
from neurogenesis.transformer.word_learning import ALL_KINDS, build_word_lessons, related_slots
from neurogenesis.transformer.fair_benchmark import _actions_for, build_fair_questions
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, ATTRIBUTE_WORDS
ACT = {"taste_bite": "biting or tasting", "touch_feel": "touching", "look_see": "looking at", "listen_hear": "listening to", "safety_check": "whether it is safe:"}

def facts():
    """What the brain knows about its 24 things, as a list: everything the tests take to be true."""
    out = []
    for t in CORE_CONCEPTS:
        p = concept_sensory_profile(CONCEPT_SPECS[t])
        yes = [q for q in ATTRIBUTE_WORDS if p[q] >= 0.7]; no = [q for q in ATTRIBUTE_WORDS if p[q] <= 0.25]
        out.append(f"{t}: is {', '.join(yes)}; is not {', '.join(no)}")
    return "\n".join(out)

SHORT = {"taste_bite": "taste", "touch_feel": "touch", "look_see": "look", "listen_hear": "listen", "safety_check": "safe?"}
def descriptions(without=()):
    out = []
    for t in CORE_CONCEPTS:
        said = [f"{SHORT[a]}: \"{format_grounded_response(t, a, expected_action_attributes(CONCEPT_SPECS[t], a, max_k=2))}\"" for a in _actions_for(t) if (t, a) not in without]
        out.append(f"{t} - " + " ".join(said))
    return "\n".join(out)

def combined_questions(seed, n):        # as in PR 34's operations_benchmark
    train = build_reasoning_datasets(seed=seed)["train"]; rng = np.random.default_rng(seed + 71_000)
    said = {"rel_adjacent": ("next to", "beside", "near", "adjacent to"), "rel_left": ("left of", "before"), "rel_right": ("right of", "after")}
    out = {}
    def add(kind, lesson, phrase, target):
        start = re.search(r"the (one that is|\w+ not \w+ one|not \w+ one|\w+ one)", lesson.question).start()
        q = f"{lesson.question[:start]}the one {phrase} {lesson.question[start:]}"
        if len(out.setdefault(kind, [])) < n: out[kind].append((lesson.scene, q, target))
    for base in ("not", "quality_not"):
        for q in build_word_lessons(train, 6 * n, seed, (base,), held_out=True):
            size = len(q.scene)
            for relation in ("rel_adjacent", str(rng.choice(["rel_left", "rel_right"]))):
                found = related_slots(relation, q.target_slot, size)
                if size > 2 and len(found) == 1:
                    add(f"{'next_to' if relation == 'rel_adjacent' else 'left_or_right_of'}_{base}", q, str(rng.choice(said[relation])), found[0])
    for q in build_word_lessons(train, 6 * n, seed, ("quality",), held_out=True):
        for relation, step in (("rel_left", -2), ("rel_right", 2)):
            if 0 <= q.target_slot + step < len(q.scene):
                first, second = rng.choice(said[relation], 2)
                add("left_of_left_of", q, f"{first} the one {second}", q.target_slot + step)
    return out

def which_one(seed, per_kind=20):
    """(kind, scene, sentence, place of the thing meant)"""
    train = build_reasoning_datasets(seed=seed)["train"]
    kinds = ("quality", "position", "two_qualities", "not", "quality_not", "relation")
    rows = [(q.kind, q.scene, q.question, q.target_slot) for q in build_word_lessons(train, per_kind * len(kinds), seed, kinds, held_out=True)]
    return rows + [(k, *r) for k, v in combined_questions(seed, per_kind).items() for r in v]

def withheld(seed, fold, folds=4):      # as in fair_benchmark.untold_learners
    combos = [(c, a) for c in CORE_CONCEPTS for a in _actions_for(c)]
    order = np.random.default_rng(seed + 80_000).permutation(len(combos))
    return {combos[int(i)] for i in order[fold::folds]}

def never_told(seed, fold):
    held = withheld(seed, fold)
    return held, [q for q in build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS) if (q.target_noun, q.action_mode) in held]

def science(which, n, seed=0):
    z = zipfile.ZipFile("/tmp/data/ARC-V1-Feb2018.zip")
    rows = [json.loads(l) for l in z.read(f"ARC-V1-Feb2018-2/ARC-{which}/ARC-{which}-Test.jsonl").splitlines()]
    pick = np.random.default_rng(seed).permutation(len(rows))[:n]
    out = []
    for i in pick:
        q = rows[int(i)]["question"]; labels = [c["label"] for c in q["choices"]]
        out.append((q["stem"], [c["text"] for c in q["choices"]], labels.index(rows[int(i)]["answerKey"])))
    return out
```
