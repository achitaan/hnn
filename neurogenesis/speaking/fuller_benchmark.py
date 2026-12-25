"""
Does it say more in one sentence, correctly, truly, and not always the same way?

  told      it is handed accounts of one to six parts (`fuller_items`). Is the sentence well formed, and does it say just
            what was meant (`account_judge`)? The brain that takes this part had a fifth of all ways to go from one part
            to the next kept out of its lessons.
  speaker   the one- and two-part messages of `speaking.benchmark`, said by `Teller` and by `Speaker`, both marked by the older `judge`.
  scenes    a whole brain (`mind.Mind` inside `family.Talk`) comes upon things or hears that they are there; things are
            done to them, and it is told things, some of which its senses contradict. Then it is asked for everything. Each
            sentence is read back, and each claim checked against the world and against what was really done and said.
            `covers`: how much of what was there, done and told it mentions. Beside it: how the same brain answered before
            (`before`), and what `Narrator` says of the same things.
  asked     are requests for everything recognised in wordings that no lesson uses, and is nothing else taken for one?
  talk      ten-turn conversations (`conversation.benchmark`) with the brain as it was, and with this around it: nothing should change.

If `link-parser` is installed (Debian package link-grammar), this parser of English gives a second opinion.

    python3 -m neurogenesis.speaking.fuller_benchmark --dir /tmp/brains
    python3 -m neurogenesis.speaking.fuller_benchmark --dir /tmp/brains --final --out results/fuller_final.json

--dir holds the brains that `mind.benchmark` raised.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation import held_out_wordings as talk_wordings
from neurogenesis.conversation.benchmark import evaluate, talker
from neurogenesis.family.english import past
from neurogenesis.family.talk import Talk
from neurogenesis.mind import held_out_wordings as mind_wordings
from neurogenesis.mind.benchmark import get_mind
from neurogenesis.mind.one_brain_benchmark import get_speaker
from neurogenesis.speaking import judge as old_judge
from neurogenesis.speaking.account import DEEDS, ME, PEOPLE, YOU, Account, build_accounts, from_message
from neurogenesis.speaking.account_judge import Claim, judge, read
from neurogenesis.speaking.benchmark import shape_of
from neurogenesis.speaking.fuller_items import ALL_VERBS, ASKING_DEV, ASKING_FINAL, NOUNS, items
from neurogenesis.speaking.lessons import MASS, SENSES, make_up_message, withheld
from neurogenesis.speaking.meaning import ADVICE, BE, DO, GIVEN, GONE, HERE, MORE
from neurogenesis.speaking.narrator import Narrator, learn_to_speak
from neurogenesis.speaking.recount import ELSE, Telling, _evokes, opposite
from neurogenesis.speaking.teller import Teller
from neurogenesis.transformer.episodes import concept_sensory_profile, tokenize_text
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS, sense_object
from neurogenesis.transformer.reasoning_benchmark import QUALITIES, real_state
from neurogenesis.world.events import happen
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, EmbodiedWorld

TOLD_DEEDS = ("kick", "hit", "push", "find", "hug", "drop", "wash", "hold", "touch", "carry")
Marks = Dict[str, float]


def link_parser(sentences: Sequence[str]) -> Optional[List[bool]]:
    """Whether link-grammar finds a complete parse. Unlike the older one, this copes with long sentences, which it reads several times over."""
    if shutil.which("link-parser") is None or not sentences:
        return None
    lines = [re.sub(r"\bi\b", "I", s).replace(" ,", ",").replace(" .", ".") or "." for s in sentences]
    run = subprocess.run(["link-parser", "en"], input="\n".join(["!graphics=0", "!null=0", "!limit=100", "!echo=1", *lines]) + "\n", capture_output=True, text=True, timeout=600)
    out: List[bool] = []
    left = iter(lines)
    due = next(left)
    for line in run.stdout.splitlines():
        if due is not None and line == due:
            out.append(False)
            due = next(left, None)
        elif out and line.startswith("Found"):
            out[-1] = True
    return out if len(out) == len(lines) else None


# -- Handed what to say ---------------------------------------------------------------------------
def told(teller: Teller, seed: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for kind, accounts in items(seed).items():
        said = teller.say_all(accounts)
        marks = np.array([judge(s, a, NOUNS, ALL_VERBS) for s, a in zip(said, accounts)])
        out[kind] = {"well formed": float(marks[:, 0].mean()), "says what was meant": float(marks[:, 1].mean()), "words": float(np.mean([len(s.split()) - 1 for s in said]))}
        second = link_parser(said)
        if second is not None:
            out[kind]["link-grammar"] = float(np.mean(second))
        out[kind]["_wrong"] = [s for s, ok in zip(said, marks[:, 1]) if not ok][:10]
    return out


def against_speaker(teller: Teller, speaker: Any, seed: int, n: int = 250) -> Dict[str, Any]:
    """Messages of the older benchmark, of kinds neither of the two had kept out of its lessons."""
    rng = np.random.default_rng(seed + 95_000)
    messages = [m for m in (make_up_message(rng) for _ in range(2 * n)) if not withheld(m, seed)][:n]
    nouns = set(CORE_CONCEPTS)
    out = {}
    for name, said in (("teller", teller.say_all([from_message(m) for m in messages])), ("speaker", speaker.say_all(messages))):
        marks = np.array([old_judge.judge(s, m, nouns) for s, m in zip(said, messages)])
        out[name] = {"well formed": float(marks[:, 0].mean()), "says what was meant": float(marks[:, 1].mean()), "_wrong": [s for s, ok in zip(said, marks[:, 1]) if not ok][:10]}
    return out


# -- Living through something ------------------------------------------------------------------------
class Scene:
    """What is really there, was really done and was really said. The brain sees none of this but by its senses and by listening."""

    def __init__(self, brain: Telling, plain: Talk, seed: int, i: int):
        self.brain, self.plain = brain, plain
        rng = self.rng = np.random.default_rng((seed, 296_000, i))
        world = EmbodiedWorld(seed=seed + 297_000 + i)
        self.things = [str(c) for c in rng.choice(CORE_CONCEPTS, int(rng.integers(2, 5)), replace=False)]
        self.states = {t: real_state(t) for t in self.things}
        self.touched: Set[str] = set()
        self.deeds: Set[Tuple[str, str, str]] = set()                      # who, what, to what
        self.told: Set[Tuple[str, str, bool]] = set()                      # what is said to be how, or not so
        self.once: Set[Tuple[str, str, bool]] = set()                      # the same, also if things changed since
        self.events: Set[Tuple[str, str, str]] = set()
        self.gone: Set[str] = set()
        self.met = i % 4 != 3                        # else it only hears that they are there
        if self.met:
            seen = [_seen(world, t, rng) for t in self.things]
            for b in (brain, plain.conversation):
                b.meet(seen)
        else:
            for b in (brain, plain):
                b.start_over()
            self.say(" ".join(f"there is {_a(t)} ." for t in self.things))
        for step in rng.choice(["do", "make", "is", "is not", "event", "event", "goes"], int(rng.integers(1, 5)), p=[0.25, 0.15, 0.2, 0.1, 0.12, 0.12, 0.06]):
            getattr(self, "_" + str(step).replace(" ", "_"))()

    def pick(self, options: Sequence[Any]) -> Any:
        return options[int(self.rng.integers(len(options)))]

    def say(self, text: str) -> str:
        self.plain.say(text)
        return self.brain.say(text).text

    def _there(self) -> str:
        return self.pick([t for t in self.things if t not in self.gone])

    def _do(self) -> None:
        t, e = self._there(), self.pick(DEEDS)
        self.say(f"i {e} the {t} .")
        self.states[t] = happen(self.states[t], e)
        self.deeds.add((YOU, e, t))
        self._now_so(t)

    def _make(self) -> None:
        t, q = self._there(), self.pick(("wet", "hot", "cold"))
        for e in re.findall(r"\bi (\w+) it\b", self.say(f"make the {t} {q} .")):
            self.states[t] = happen(self.states[t], e)
            self.deeds.add((ME, e, t))
        self._now_so(t)

    def _now_so(self, t: str) -> None:
        self.touched.add(t)
        self.told = {x for x in self.told if x[0] != t}          # what was said of it before is over, so it need not be told

    def _quality(self, t: str) -> str:
        spoken = {q for x, q, _ in self.told if x == t}
        return self.pick([q for q in (*SENSES["feel"], *SENSES["sound"], "red", "green") if not {q, opposite(q)} & spoken])

    def _said(self, t: str, q: str, no: bool) -> None:
        self.told.add((t, q, no))
        self.once.add((t, q, no))

    def _is(self) -> None:
        t = self._there()
        q = self._quality(t)
        self.say(f"the {t} is {q} .")
        self._said(t, q, False)

    def _is_not(self) -> None:
        t = self._there()
        q = self._quality(t)
        self.say(f"the {t} is not {q} .")
        self._said(t, q, True)
        if opposite(q):
            self._said(t, str(opposite(q)), False)           # as good as said

    def _event(self) -> None:
        verb, who = self.pick(TOLD_DEEDS), self.pick([*PEOPLE, "dog"])
        what = self.pick(("ball", "book", "cup"))
        if self.rng.random() < 0.4 and len(self.things) - len(self.gone) > 1:
            who, what = (str(x) for x in self.rng.choice([t for t in self.things if t not in self.gone], 2, replace=False))
        self.say(f"the {who} {past(verb)} the {what} .")
        self.events.add((who, verb, what))

    def _goes(self) -> None:
        if len(self.things) - len(self.gone) > 1:
            t = self._there()
            self.say(f"the {t} is gone .")
            self.gone.add(t)
            self.told = {x for x in self.told if x[0] != t}
            self.deeds = {x for x in self.deeds if x[2] != t}

    # -- Is it so? --
    def level(self, t: str, q: str) -> float:
        if q == "hazard" and t in self.touched:
            return float(max(self.states[t]["touch"][0] >= 0.9, self.states[t]["touch"][5] >= 0.7, concept_sensory_profile(CONCEPT_SPECS[t])[q]))
        if t in self.touched and q in QUALITIES:
            return float(QUALITIES[q](self.states[t]))
        return float(concept_sensory_profile(CONCEPT_SPECS[t])[q])

    def holds(self, claim: Claim) -> bool:
        kind = claim[0]
        if kind == "count":
            return claim[1] in self.things and claim[2] == 1
        if kind == ADVICE:
            t = claim[2][0]
            return t in self.things and claim[3] == any(self.level(t, q) >= 0.75 for q in ("hot", "sharp", "hazard"))
        who, many = claim[1]
        if kind == DO:
            _, _, verb, (what, several), no, before, by_word = claim
            return not no and before and not several and not many and (who, verb, what) in (self.events if by_word else self.deeds)
        if kind == GONE:
            return who in self.gone
        if many or who not in self.things or who in self.gone:
            return False
        if kind == HERE:
            return not claim[2]
        if kind == BE:
            _, _, q, _, no, before, by_word = claim
            return not before and ((who, q, no) in self.once if by_word else (self.level(who, q) >= 0.5) != no)
        if kind == MORE:
            _, _, q, (other, _), no, before, by_word = claim
            return not by_word and not before and other in self.things and (self.level(who, q) > self.level(other, q)) != no
        return False

    def facts(self) -> List[Tuple[Any, ...]]:
        """What a full story has in it."""
        return [*((HERE, t) for t in self.things if t not in self.gone), *((GONE, t) for t in self.gone), *((DO, *d, False) for d in self.deeds), *((DO, *e, True) for e in self.events),
                *(("said", t, q, no) for t, q, no in self.told if not (not no and (t, opposite(q), True) in self.told))]

    @staticmethod
    def mentioned(claims: Set[Claim]) -> Set[Tuple[Any, ...]]:
        out: Set[Tuple[Any, ...]] = set()
        for c in claims:
            if c[0] in (HERE, GONE):
                out.add((c[0], c[1][0]))
            elif c[0] == DO:
                out.add((DO, c[1][0], c[2], c[3][0], c[6]))
            elif c[0] == BE and c[6]:
                out.add(("said", c[1][0], c[2], c[4]))
                if opposite(c[2]) is not None:
                    out.add(("said", c[1][0], opposite(c[2]), not c[4]))
        return out


def _a(word: str) -> str:
    return f"some {word}" if word in MASS else f"an {word}" if word[0] in "aeiou" else f"a {word}"


def _seen(world: EmbodiedWorld, thing: str, rng: np.random.Generator) -> Dict[str, Any]:
    return {**sense_object(world, thing, CONDITIONS["clear"], rng), "again": sense_object(world, thing, CONDITIONS["clear"], rng)}


def _form(said: Sequence[str]) -> Marks:
    """How long and how varied sentences are, whatever they say."""
    shapes = [shape_of(re.sub(r"\bthe (?:girl|boy|woman|man|dog|ball|book|cup)\b", "the N", s)) for s in said]
    pieces = [shapes[i:i + 60] for i in range(0, len(shapes) - 59, 60)] or [shapes]
    return {"words": float(np.mean([len([w for w in s.split() if w not in ",."]) for s in said])), "different shapes in 60": float(np.mean([len(set(p)) for p in pieces])) if len(shapes) >= 60 else float("nan")}


def scenes(brain: Telling, narrator: Narrator, seed: int, final: bool, n: int = 40) -> Dict[str, Any]:
    nouns, verbs = frozenset({*NOUNS, "dog", "ball", "book", "cup"}), tuple(sorted({*ALL_VERBS, *TOLD_DEEDS}))
    asking = (ASKING_FINAL if final else ASKING_DEV)["all"]
    asking = [a for a in asking if "{n}" not in a]
    said: List[Tuple[str, bool, bool, bool, int]] = []
    before: List[str] = []
    covered: List[bool] = []
    before_covered: List[bool] = []
    again: List[bool] = []
    set_: List[str] = []
    missed: List[str] = []
    for i in range(n):
        s = Scene(brain, _apart(brain), seed, i)
        everything: Set[Claim] = set()
        accounts = brain.accounts()
        given = _given(accounts)
        sentences = [brain.recounter.teller.say(a) for a in accounts]
        for x, a, g in zip(sentences, accounts, given):
            readings = read(x, nouns, verbs, g)
            true = [r for r in readings if all(s.holds(c) for p in r[1] for c in p.claims)]
            if true:
                everything |= {c for p in true[0][1] for c in p.claims}
            said.append((x, bool(readings), bool(true), judge(x, a, nouns, verbs)[1], len(a.clauses)))
        facts = s.facts()
        mentioned = s.mentioned(everything)
        covered += [f in mentioned for f in facts]
        missed += [f"{f}" for f in facts if f not in mentioned]
        again += [y not in sentences for y in (brain.recounter.teller.say(a) for a in brain.accounts())]
        # The brain without this, asked the same
        reply = s.plain.say(s.pick(asking)).text
        old = [f"{x.strip()} ." for x in reply.split(" .") if x.strip()]
        before += old
        claims: Set[Claim] = set()
        for x in old:
            for r in read(x, nouns, verbs)[:1]:
                claims |= {c for p in r[1] for c in p.claims if s.holds(c)}
        before_covered += [f in s.mentioned(claims) for f in facts]
        if s.met:
            narrator.look_around([{k: v for k, v in x.items() if k != "again"} for x in brain.conversation.sensed.values()] or [_seen(EmbodiedWorld(seed=1), s.things[0], s.rng)])
            set_ += narrator.tell()
    out: Dict[str, Any] = {
        "now": {
            "well formed": float(np.mean([x[1] for x in said])), "true": float(np.mean([x[2] for x in said])), "true if well formed": float(np.mean([x[2] for x in said if x[1]])),
            "says what was meant": float(np.mean([x[3] for x in said])), "parts": float(np.mean([x[4] for x in said])), "covers": float(np.mean(covered)),
            "said otherwise when asked again": float(np.mean(again)), "sentences in a story": len(said) / n, **_form([x[0] for x in said]),
            "_malformed": [x[0] for x in said if not x[1]][:14], "_untrue": [x[0] for x in said if x[1] and not x[2]][:14], "_said": [x[0] for x in said[:20]], "_missed": missed[:20],
        },
        "before": {"covers": float(np.mean(before_covered)), "sentences in a story": len(before) / n, **_form(before), "_said": before[:10]},
        "narrator": {**_form(set_), "_said": set_[:10]},
    }
    for name, xs in (("now", [x[0] for x in said]), ("before", before), ("narrator", set_)):
        second = link_parser(xs)
        if second is not None:
            out[name]["link-grammar"] = float(np.mean(second))
    return out


def _apart(brain: Telling) -> Talk:
    """The same brain, which goes its own way from here and has nothing around it that tells."""
    return copy.deepcopy(brain.brain)


def _given(accounts: Sequence[Account]) -> List[List[Tuple[str, bool]]]:
    return [[(t.word, t.count > 1) for t in a.things if t.how == GIVEN] for a in accounts]


# -- Being asked -----------------------------------------------------------------------------------------
def asked(brain: Telling, seed: int, final: bool) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 298_000)
    things = brain.conversation._nouns
    wordings = ASKING_FINAL if final else ASKING_DEV
    out: Dict[str, Any] = {}
    wrong = []
    for kind, texts in wordings.items():
        heard = []
        for x in texts:
            for _ in range(3):
                x2 = x.replace("{n}", f"the {rng.choice(CORE_CONCEPTS)}")
                heard.append(brain.request.hears(tokenize_text(x2), things))
                if heard[-1] != kind:
                    wrong.append((x2, heard[-1]))
        out[f"{kind} heard"] = float(np.mean([h == kind for h in heard]))
    # What else people say, in the wordings of the tests for talk and for all other skills
    others = [talk_wordings.FINAL, talk_wordings.FINAL_2, mind_wordings.FINAL] if final else [talk_wordings.SECOND, talk_wordings.THIRD, talk_wordings.TALK, talk_wordings.EVERYDAY, mind_wordings.THIRD]
    taken = []
    for group in others:
        for texts in group.values():
            for x in texts:
                x2 = re.sub(r"\{(\w+)\}", lambda m: {"q": "hot", "o": "cold", "e": "heat", "c": "hotter", "v": "touch"}.get(m[1], f"{rng.choice(CORE_CONCEPTS)}" if m[1] == "n" else f"the {rng.choice(CORE_CONCEPTS)}"), str(x))
                heard_as = brain.request.hears(tokenize_text(x2), things)
                taken.append(heard_as != ELSE)
                if taken[-1]:
                    wrong.append((x2, heard_as))
    return {**out, "something else taken for it": float(np.mean(taken)), "_wrong": wrong[:20]}


# -- All of it ----------------------------------------------------------------------------------------------
def get_brain(seed: int, folder: Path) -> Telling:
    path = folder / "telling" / str(seed)
    talk = Talk(get_mind(seed, "all", folder), get_speaker(seed, folder))
    fresh = not all(p.exists() for p in Telling._paths(path))
    brain = Telling.around(talk, path, seed=seed)
    if fresh:
        path.parent.mkdir(parents=True, exist_ok=True)
        brain.save_telling(path)
    return brain


def run_job(job: Tuple[int, bool, str, Tuple[str, ...]]) -> Dict[str, Any]:
    seed, final, where, parts = job
    folder = Path(where)
    out: Dict[str, Any] = {"seed": seed}
    brain = get_brain(seed, folder)
    model = brain.conversation.model
    checked = [brain.recounter.teller.next.net, brain.recounter.teller.form.net, brain.request.sorter.net]
    if "told" in parts:
        teller = Teller(_evokes(model), None, seed, model.backend == "cpp")
        teller.learn(build_accounts(8000, seed, keep_out=True), set(CORE_CONCEPTS) | set(PEOPLE))
        out["told"] = told(teller, seed)
        checked.append(teller.next.net)
    if {"speaker", "scenes"} & {*parts}:
        speaker = learn_to_speak(model, seed)
        if "speaker" in parts:
            out["speaker"] = against_speaker(brain.recounter.teller, speaker, seed)
        if "scenes" in parts:
            out["scenes"] = scenes(brain, Narrator(model, speaker), seed, final)
    if "asked" in parts:
        out["asked"] = asked(brain, seed, final)
    if "talk" in parts:
        brain.start_over()
        for name, talk in (("before", brain.brain), ("now", brain)):
            marks = evaluate(talker(talk), seed, "final_2" if final else "third", 40)
            out.setdefault("talk", {})[name] = {k: marks[k] for k in ("every turn", "flawless conversations")}
    if not all(net.verify_dales_law() for net in checked):
        raise AssertionError("Dale's law is broken")
    return out


def _flat(d: Dict[str, Any], path: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{path}{k} | "))
        elif not k.startswith("_") and k != "seed":
            out[path + k] = v
    return out


COUNTS = ("words", "parts", "sentences in a story", "different shapes in 60")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--dir", default="/tmp/brains", help="where raised brains are kept")
    ap.add_argument("--parts", nargs="+", default=["told", "speaker", "scenes", "asked", "talk"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_job, [(s, args.final, args.dir, tuple(args.parts)) for s in seeds]))
    flat = [_flat(r) for r in rows]
    summary = {k: [round(float(f([r[k] for r in flat])), 4) for f in (np.mean, np.std)] for k in flat[0]}
    for k, (mean, std) in summary.items():
        print(f"{k:52s}" + (f"{mean:7.1f}" if k.endswith(COUNTS) else f"{100 * mean:7.1f} ±{100 * std:5.1f}") + "   " + " ".join(f"{r[k]:.3f}" for r in flat))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
