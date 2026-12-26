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
