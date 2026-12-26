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
