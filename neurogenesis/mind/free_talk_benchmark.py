"""
Does the brain with every skill understand people who talk as they please?

Every item is a short scene (two things are in view, now and then something was done to one of them) and one utterance in
words that nobody prepared: made up in everyday English (`free_talk`), said by parents to their children
(the groups `real ...` there), or written by people telling others what to do in a household
(`language.instructions`; `instructions: nothing` are steps that change nothing, so that doing something is wrong).
What counts is what the brain then does or says, not what it calls it.

  right     it did, noted or answered what was meant
  asks      it did not, but said so: it asked back, or said that it does not understand or know
  wrong     anything else
  in the end  right, if need be after somebody answered what it asked. They say no more than "yes ." or "no ."
            to a guess at what was meant (yes, if that is what they meant), at most twice, and what the word means where
            it asks about one of the `ask in other words`

Every utterance meets the same brain, as it was before all others. Uses the brains that `mind.benchmark` raised
(--dir). Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS, with the DEV and FINAL wordings.

    python3 -m neurogenesis.mind.free_talk_benchmark --dir /tmp/brains
    python3 -m neurogenesis.mind.free_talk_benchmark --dir /tmp/brains --final --out results/free_talk_final.json
    python3 -m neurogenesis.mind.free_talk_benchmark --dir /tmp/brains --again        # does an answer teach it anything?
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.language.instructions import NOTHING, heard
from neurogenesis.mind import free_talk
from neurogenesis.mind.benchmark import JOINED, get_mind
from neurogenesis.mind.lessons import HOW, MAKE
from neurogenesis.mind.mind import NO_IDEA, Mind
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.transformer.reasoning_benchmark import QUALITIES, has, real_state
from neurogenesis.world.events import EVENTS, happen
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS

THINGS = tuple(c for c in CORE_CONCEPTS if c not in ("water", "fire", "snow", "ice"))    # nobody puts fire in the fridge
TASTES = {"sweet": 0, "sour": 1, "salty": 2, "bitter": 3}
ANSWERS = 2              # questions about one utterance that somebody has the patience to answer
PER_WORDING, PER_INSTRUCTION = 2, 60
SETS = {"dev": (free_talk.DEV, "valid_seen"), "final": (free_talk.FINAL, "valid_unseen"), "final_2": (free_talk.FINAL_2, "set_aside"),
        "final_3": (free_talk.FINAL_3, "set_aside")}     # wordings, instructions; no instructions are left that were never used
RIGHT, ASKS, WRONG, IN_THE_END = MARKS = ("right", "asks", "wrong", "in the end")
Item = Tuple[str, str, Callable[[Mind], None], Callable[[Mind, str], bool], Optional[str]]


def _sure(thing: str, q: str) -> Optional[bool]:
    if q in TASTES:
        much = float(real_state(thing)["taste"][TASTES[q]])
        return True if much > 0.6 else False if much < 0.2 else None
    return has(real_state(thing), q)


def _asks(said: str) -> bool:
    return said.endswith("?") or said.startswith("i do not understand") or said == NO_IDEA


def _answered(said: str, thing: str, yes: bool) -> bool:
    words = said.split()
    return words[:1] == ["yes" if yes else "no"] and thing in words


class Scenes:
    """Makes up the scenes. What is true in them comes from the real world, which the brain never sees."""

    def __init__(self, seed: int, wordings: free_talk.Wordings):
        self.rng, self.wordings = np.random.default_rng((seed, 240_000)), wordings

    def pick(self, options: Any) -> Any:
        return options[int(self.rng.integers(len(options)))]

    def items(self, instructions: str, per_wording: int, per_instruction: int) -> List[Item]:
        out = [self.item(kind, wording) for kind, group in self.wordings.items() for wording in group for _ in range(per_wording)]
        known = {text for _, text in heard("train")}
        told: Dict[str, List[str]] = {}
        for what, text in heard(instructions):
            if text not in known and " slice" not in text and " piece" not in text:
                told.setdefault(what, []).append(text)
        for what in (*(e for e in EVENTS if e in told), NOTHING):
            for i in self.rng.permutation(len(told[what]))[:per_instruction]:
                out.append((f"instructions: {what}", *self.item(NOTHING if what == NOTHING else f"do: {what}", told[what][i])[1:]))
        return out

    def item(self, kind: str, wording: str) -> Item:
        a, b, c = (str(x) for x in self.rng.choice(THINGS, 3, replace=False))
        wording, _, other = wording.partition("=")
        begin = self._look(a, b)
        text = partial(wording.format, a=a, b=b, c=c)
        kind_of = kind.removeprefix("real ")
        if kind.startswith("do: "):
            event = kind[4:]
            becomes = {"heat": ["hot"], "cool": ["cold"], "soak": ["wet"]}.get(event)
            return kind, text(), begin, lambda mind, said: {*mind.scene} >= {a, b} and mind._fetched is None and (
                mind.story == {a: [event]} and not mind.changed or not mind.story and mind.changed == {a: becomes}), None
        if kind == NOTHING:
            return kind, text(), begin, lambda mind, said: _untouched(mind, a, b) and " means " not in said, None
        if kind_of in ("ask", "ask in other words"):
            q = other or self.pick([q for q in QUALITIES if _sure(a, q) is not None])
            while _sure(a, q) is None:      # only for a word that is given
                a = self.pick([x for x in THINGS if x != b])
                begin, text = self._look(a, b), partial(wording.format, a=a, b=b, c=c)
            yes, word = bool(_sure(a, q)), wording.rstrip("?").split()[-1]
            return kind, text(q=q), begin, lambda mind, said: _untouched(mind, a, b) and _answered(said, a, yes), f"{word} means {q} ." if other else None
        if kind == "describe":
            def described(mind: Mind, said: str) -> bool:
                words = said.split()
                return _untouched(mind, a, b) and a in words and words[0] not in ("yes", "no", "okay") and bool(set(words) & set(ATTRIBUTE_WORDS))
            return kind, text(), begin, described, None
        if kind == "which":
            options = [q for q in (*QUALITIES, *TASTES) if {_sure(a, q), _sure(b, q)} == {True, False}]
            if not options:
                return self.item(kind, wording)
            q = self.pick(options)
            thing, wrong = (a, b) if _sure(a, q) else (b, a)
            return kind, text(q=q), begin, lambda mind, said: _untouched(mind, a, b) and thing in said.split() and wrong not in said.split() and not said.startswith("i see"), None
        if kind_of == "tell":
            q = self.pick([q for q in QUALITIES if _sure(a, q) is False])
            return kind, text(q=q), begin, lambda mind, said: not mind.story and q in mind.changed.get(a, ()) and b not in mind.changed and {a, b} == {*mind.scene}, None
        if kind == "gone":
            return kind, text(), begin, lambda mind, said: mind.scene == [b] and not mind.story, None
        if kind == "new":
            return kind, text(c=c), begin, lambda mind, said: {*mind.scene} == {a, b, c} and not mind.story and not mind.changed, None
        if kind_of in ("how", "make", "why"):
            possible = [(e, q) for e in EVENTS for q in QUALITIES if _sure(a, q) is False and has(happen(real_state(a), e), q)]
            if not possible:
                return self.item(kind, wording)
            event, q = self.pick(possible)
            if kind_of == "why":
                def done(mind: Mind) -> None:
                    begin(mind)
                    mind.say(f"i {event} the {a} .")
                return kind, text(q=q), done, lambda mind, said: mind.story == {a: [event]} and event in said.split(), None
            if kind_of == "how":
                return kind, text(q=q), begin, lambda mind, said: _untouched(mind, a, b) and mind.calls[-1:] == [HOW] and mind.last == a, None
            return kind, text(q=q), begin, lambda mind, said: mind.calls[-1:] == [MAKE] and {*mind.story} <= {a} and mind.last == a and q in said.split(), None
        if kind == "wish":
            q = self.pick([q for q in ("hot", "cold", *TASTES, "soft", "loud") if not _sure(a, q) and not _sure(b, q)])
            return kind, text(q=q), begin, lambda mind, said: getattr(mind, "_fetched", None) is not None and _is(mind._fetched, q), None
        if kind == "wish for a thing":
            return kind, text(c=c), begin, lambda mind, said: getattr(mind, "_fetched", None) is not None and mind._fetched.thing == c, None
        raise ValueError(kind)

    @staticmethod
    def _look(a: str, b: str) -> Callable[[Mind], None]:
        def begin(mind: Mind) -> None:
            mind.start_over()
            mind.say(f"i see a {b} and a {a} .")
            mind._fetched = None

            def fetch(goal: Any) -> str:       # walking off and finding it is tested elsewhere
                mind._fetched = goal
                return "here you are ."
            mind._fetch = fetch
        return begin


def _untouched(mind: Mind, a: str, b: str) -> bool:
    return not mind.story and not mind.states and not mind.changed and not mind.lacks and {*mind.scene} == {a, b} and mind._fetched is None


def _is(goal: Any, q: str) -> bool:
    return {*goal.qualities, *([goal.temperature] if goal.temperature else [])} == {q} and goal.thing is None and goal.avoid is None


def aside(what: Callable[[], Any]) -> Any:
    """Do it in a copy of this process, so that the brain here stays as it is. Much faster than copying a brain."""
    inlet, outlet = os.pipe()
    child = os.fork()
    if not child:
        status = 1
        try:
            os.close(inlet)
            with os.fdopen(outlet, "wb") as pipe:
                pipe.write(pickle.dumps(what()))
            status = 0
        except BaseException:
            traceback.print_exc()
        finally:
            os._exit(status)
    os.close(outlet)
    with os.fdopen(inlet, "rb") as pipe:
        data = pipe.read()
    if os.waitpid(child, 0)[1]:
        raise RuntimeError("the copy failed; see above")
    return pickle.loads(data)


def _in_the_end(mind: Mind, said: str, right: Callable[[Mind, str], bool], explained: Optional[str], answers: int = ANSWERS) -> Tuple[bool, List[str]]:
    """Whether it gets there once somebody answers what it asked, and what was said."""
    if not answers or not said.endswith("?"):
        return False, []

    def after(answer: str) -> Tuple[bool, List[str]]:
        reply = mind.say(answer).text
        done, talk = (True, []) if right(mind, reply) else (False, []) if answer == "yes ." else _in_the_end(mind, reply, right, explained, answers - 1)
        return done, [answer, reply, *talk]
    if said.startswith("what does ") and said.endswith("mean ?"):
        return after(explained) if explained is not None and explained.split()[0] == said.split()[2] else (False, [])
    done, talk = aside(partial(after, "yes ."))
    return (done, talk) if done else after("no .")       # they say no to what they did not mean


def examine(mind: Mind, items: List[Item]) -> List[Dict[str, Any]]:
    def one(item: Item) -> Dict[str, Any]:
        kind, text, begin, right, explained = item
        begin(mind)
        reply = mind.say(text)
        if reply.simultaneous_count:
            raise AssertionError(f"simultaneous spikes on {text!r}")
        mark, calls = RIGHT if right(mind, reply.text) else ASKS if _asks(reply.text) else WRONG, list(mind.calls)
        done, talk = (mark == RIGHT, []) if mark != ASKS else _in_the_end(mind, reply.text, right, explained)
        return {"kind": kind, "text": text, "mark": mark, IN_THE_END: done, "said": reply.text, "took it for": [reply.kind, *calls], "then": talk}
    return [aside(partial(one, item)) for item in items]


def ask_again(mind: Mind, seed: int, wordings: free_talk.Wordings) -> List[Dict[str, Any]]:
    """
    Does an answer to its question teach it anything? For every made-up wording it asks about, and gets right once it was
    told "yes": the same wording about other things, by the brain that was answered and by one that was not.
    """
    scenes = Scenes(seed, wordings)

    def right(item: Item) -> bool:
        _, text, begin, is_right, _ = item
        begin(mind)
        return bool(is_right(mind, mind.say(text).text))

    def answered(first: Item, second: Item) -> Optional[bool]:
        _, text, begin, is_right, _ = first
        begin(mind)
        if _asks(mind.say(text).text) and mind.guess is not None and is_right(mind, mind.say("yes .").text):
            return right(second)
        return None
    out = []
    for kind, group in wordings.items():
        for wording in group:
            first, second = scenes.item(kind, wording), scenes.item(kind, wording)
            after = aside(partial(answered, first, second))
            if after is not None:
                out.append({"kind": kind, "wording": wording, "answered": after, "not answered": aside(partial(right, second))})
    return out


def run_again(seed: int, folder: Path, wordings: str, which: str) -> List[Dict[str, Any]]:
    return ask_again(get_mind(seed, which, folder), seed, SETS[wordings][0])


def run_job(job: Tuple[int, int], folder: Path, wordings: str, which: str, parts: int, only: Optional[str]) -> Tuple[int, List[Dict[str, Any]]]:
    seed, part = job
    items = Scenes(seed, SETS[wordings][0]).items(SETS[wordings][1], PER_WORDING, PER_INSTRUCTION)
    items = [x for x in items if only is None or x[0].startswith(only)]
    return seed, examine(get_mind(seed, which, folder), items[part::parts])


def score(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Per group, and over all groups of a sort, each group counting the same."""
    out: Dict[str, Dict[str, float]] = {}
    for kind in dict.fromkeys(r["kind"] for r in rows):
        mine = [r for r in rows if r["kind"] == kind]
        out[kind] = {**{m: float(np.mean([r["mark"] == m for r in mine])) for m in (RIGHT, ASKS, WRONG)}, IN_THE_END: float(np.mean([r[IN_THE_END] for r in mine]))}
    real = [k for k in out if k.startswith(("real", "instructions"))]
    sorts = {"ALL": list(out), "real people's words": real, "made up": [k for k in out if k not in real]}
    return {**{f"= {name}": {m: float(np.mean([out[k][m] for k in kinds])) for m in MARKS} for name, kinds in sorts.items() if kinds}, **out}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--wordings", choices=[k for k in SETS if k != "dev"], default="final_2", help="which of the reserved ones; `final` was used first")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where `mind.benchmark` keeps raised brains")
    ap.add_argument("--which", default=JOINED)
    ap.add_argument("--only", help="groups that begin with this")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--against", type=Path, help="an earlier --out, for the difference brain by brain")
    ap.add_argument("--log", type=Path, help="every utterance and reply")
    ap.add_argument("--again", action="store_true", help="only whether being answered helps with the same wording later")
    args = ap.parse_args(argv)
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    wordings = "dev" if not args.final else args.wordings
    if args.again:
        with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
            found = list(pool.map(partial(run_again, folder=args.dir, wordings=wordings, which=args.which), seeds))
        rates = {how: [float(np.mean([r[how] for r in rows])) for rows in found if rows] for how in ("answered", "not answered")}
        d = paired(rates["answered"], rates["not answered"])
        print(f"wordings asked about: {[len(rows) for rows in found]}")
        print(f"the same wording again, right: {100 * np.mean(rates['answered']):.1f} if it was answered, {100 * np.mean(rates['not answered']):.1f} if not, "
              f"{100 * d.mean:+.1f} ({100 * d.low:+.1f} to {100 * d.high:+.1f})")
        if args.out:
            args.out.write_text(json.dumps({"final": args.final, "wordings": wordings, "seeds": list(seeds), "rates": rates, "difference": d._asdict(), "rows": found}, indent=1))
        return 0
    parts = 4
    run = partial(run_job, folder=args.dir, wordings=wordings, which=args.which, parts=parts, only=args.only)
    rows: Dict[int, List[Dict[str, Any]]] = {s: [] for s in seeds}
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        for seed, found in pool.map(run, [(s, p) for s in seeds for p in range(parts)]):
            rows[seed] += found
    per_seed = [{"seed": s, "scores": score(rows[s])} for s in seeds]
    kinds = list(per_seed[0]["scores"])
    summary = {k: {m: float(np.mean([r["scores"][k][m] for r in per_seed])) for m in MARKS} for k in kinds}
    print(f"{'':28s}" + "".join(f"{m:>12s}" for m in MARKS))
    for k in sorted(kinds, key=lambda k: not k.startswith("=")):
        print(f"{k:28s}" + "".join(f"{100 * summary[k][m]:12.1f}" for m in MARKS))
    gains: Dict[str, Any] = {}
    if args.against:
        before = {r["seed"]: r["scores"] for r in json.loads(args.against.read_text())["per_seed"]}
        print("against the earlier one, points with their 95% interval:")
        for k in kinds:
            for m in MARKS:
                if all(k in before.get(s, {}) for s in seeds) and len(seeds) > 1:
                    d = paired([r["scores"][k][m] for r in per_seed], [before[s][k][m] for s in seeds])
                    gains[f"{k}: {m}"] = d._asdict()
                    if k.startswith("="):
                        print(f"  {k + ': ' + m:40s}{100 * d.mean:+6.1f}  ({100 * d.low:+.1f} to {100 * d.high:+.1f})")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"final": args.final, "wordings": wordings, "seeds": list(seeds), "summary": summary, "gains": gains, "per_seed": per_seed}, indent=1))
    if args.log:
        args.log.write_text("\n".join(json.dumps({"seed": s, **r}) for s in seeds for r in rows[s]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
