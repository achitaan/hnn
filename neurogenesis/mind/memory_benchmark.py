"""
Does the brain remember what it was told, days later and in new conversations?

One life of ten days: every day some conversations in which things are said to be so, are done, or are said to have
happened, among others about something else. Some facts change on a later day. Every day ends with a night,
and halfway the brain is saved and loaded. Then each question is asked in a conversation of its own.

  kept      told once                       changed   said to be the opposite on a later day
  denied    "it is not hot"                 done      "i heat the bell .", so it is hot
  was       how it was on a day before      when      on which day that was said
  about     everything that still holds     did       whether that was ever said, half of the time it was not
  who/whom  events, with others in which the same is done to something else
  day       what was said on one day        free      statements that no skill has any use for
  never     asked for what nobody ever said; right is only to admit that

Leaks: talks about "a pillow" that is new in this conversation have to go exactly as in a brain that was told
nothing (`same reply as untold`). Controls: `untold`, the same life with the memory of it wiped, and `misled`, which
remembers another life. The brain before this change is tested by running this file with its code.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.events import DOABLE
from neurogenesis.mind import held_out_memory
from neurogenesis.mind.mind import Mind
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.transformer.reasoning_benchmark import has, real_state
from neurogenesis.world.events import happen_in_turn
from neurogenesis.world.sensory_world import CORE_CONCEPTS
from neurogenesis.world.verb_world import PERSONS
from neurogenesis.world.verbs import forms

DAYS = 10
OPPOSITE = {"hot": "cold", "wet": "dry", "hard": "soft", "rough": "smooth", "loud": "quiet", "heavy": "light"}
OPPOSITE = {**OPPOSITE, **{b: a for a, b in OPPOSITE.items()}}
QUALITIES = ("hot", "cold", "wet", "dry", "hard", "soft")
NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven")
SMALL_TALK = (
    "which one is loud ?", "is it hot ?", "which one is soft ?", "what is the first one ?", "what does it feel like ?", "is the second one hard ?",
    "is the {a} wet ?", "what does the {b} taste like ?", "is the {b} cold ?", "and the {a} ?", "which one is not hard ?", "is the {a} dry ?",
    "is the {b} hot ?", "is the {a} soft ?", "how many of them are cold ?", "what is the {a} like ?",
)


def ago(days: int) -> str:
    return "today" if days == 0 else "yesterday" if days == 1 else f"{NUMBERS[days]} days ago"


@dataclass
class Life:
    """What is said on each day, and what is asked after it. Only the examiner sees this."""
    said: Dict[int, List[str]] = field(default_factory=lambda: {d: [] for d in range(DAYS)})
    asked: List[Tuple[str, str, Callable[[str], bool]]] = field(default_factory=list)
    told_of: List[str] = field(default_factory=list)
    never_told_of: List[str] = field(default_factory=list)


def _yes(reply: str, yes: bool) -> bool:
    return reply.split()[:1] == ["yes" if yes else "no"]


def _admits(reply: str) -> bool:
    """It says that it does not know, or asks what is meant."""
    return any(x in reply for x in ("what does ", "not know", "nothing", "not remember", "never", "not understand"))


def make_life(seed: int, wordings: str) -> Life:
    """`wordings`: DEV, SECOND, THIRD, FOURTH or FINAL."""
    words, free, never = (getattr(held_out_memory, wordings + part) for part in ("", "_FREE", "_NEVER"))
    rng = np.random.default_rng((seed, 240_000))
    life = Life()

    def pick(options: Sequence[Any]) -> Any:
        return options[int(rng.integers(len(options)))]

    def ask(kind: str, wording: str, right: Callable[[str], bool], **slots: str) -> None:
        life.asked.append((kind, pick(words[wording]).format(**slots), right))

    def yes_or_no(kind: str, wording: str, n: str, q: str, **slots: str) -> None:
        """`q` is so. Half of the time it asks for the opposite."""
        yes = bool(rng.random() < 0.5)
        ask(kind, wording, partial(_yes, yes=yes), n=n, q=q if yes else OPPOSITE[q], **slots)

    things = [str(x) for x in rng.permutation(CORE_CONCEPTS)]
    life.told_of, life.never_told_of = things[:19], things[19:]
    unlike = lambda n: [q for q in QUALITIES if has(real_state(n), OPPOSITE[q])] or list(QUALITIES)     # not what one would guess
    now: Dict[str, Tuple[str, int]] = {}
    for n in things[:6]:                                     # told once
        q, day = pick(unlike(n)), int(rng.integers(DAYS))
        life.said[day].append(pick(words["tell"]).format(n=n, q=q))
        now[n] = q, day
        yes_or_no("kept", "now", n, q)
    for n in things[6:12]:                                   # told, and later the opposite
        q = pick(QUALITIES)
        first, then = sorted(int(x) for x in rng.choice(DAYS - 1, 2, replace=False))
        for day, what in ((first, q), (then, OPPOSITE[q])):
            life.said[day].append(pick(words["tell"]).format(n=n, q=what))
        now[n] = OPPOSITE[q], then
        yes_or_no("changed", "now", n, OPPOSITE[q])
        between = int(rng.integers(first, then))
        yes_or_no("was", "was", n, q, when=ago(DAYS - between))
        yes_or_no("was", "was", n, OPPOSITE[q], when=ago(DAYS - int(rng.integers(then, DAYS))))
    for n in things[12:15]:                                  # denied
        q, day = pick([OPPOSITE[q] for q in unlike(n)]), int(rng.integers(DAYS))
        life.said[day].append(pick(words["deny"]).format(n=n, q=q))
        yes_or_no("denied", "now", n, OPPOSITE[q])
    for n in things[15:19]:                                  # done to it
        ways = [(e, q) for e in ("heat", "cool", "soak") for q in QUALITIES if has(real_state(n), q) is False and has(happen_in_turn(real_state(n), [e]), q)]
        e, q = pick(ways or [("soak", "wet")])
        life.said[int(rng.integers(DAYS))].append(pick(words["do"]).format(n=n, e=e))
        yes_or_no("done", "now", n, q)
    for n, (q, day) in now.items():
        ask("when", "when", lambda said, day=day: f" {ago(DAYS - day)} " in f" {said} ", n=n, q=q)
        ask("about", "about", lambda said, q=q: q in said.split() and OPPOSITE[q] not in said.split(), n=n)
        ever = {q} | ({OPPOSITE[q]} if n in things[6:12] else set())
        other = pick([x for x in QUALITIES if x not in ever and OPPOSITE[x] not in ever])
        yes = bool(rng.random() < 0.5)
        ask("did", "did", partial(_yes, yes=yes), n=n, q=q if yes else other)

    # Events. Each verb is used twice, by different ones on different things
    verbs = [str(v) for v in rng.permutation(sorted(DOABLE))[:8]]
    who = [*PERSONS, *life.told_of]
    done_to = [str(x) for x in rng.permutation(life.told_of)]
    acting = [str(x) for x in rng.permutation(who)]
    of_day: Dict[int, List[Tuple[str, str]]] = {}
    for i, verb in enumerate(verbs[:6]):
        for k in range(2):
            b, day = done_to.pop(), int(rng.integers(DAYS))
            a = next(x for x in acting if x != b)
            acting.remove(a)
            f = forms(verb)
            life.said[day].append(pick(words["event"]).format(a=a, b=b, **f))
            of_day.setdefault(day, []).append((a, b))
            others = [x for x in (*PERSONS, *CORE_CONCEPTS) if x not in (a, b)]
            if (i + k) % 2:
                ask("who", "who", lambda said, a=a, o=others: a in said.split() and not set(o) & set(said.split()), b=b, **f)
            else:
                ask("whom", "whom", lambda said, b=b, o=others: b in said.split() and not set(o) & set(said.split()), a=a, **f)
    for day in [int(d) for d in rng.permutation(sorted(of_day))[:4]]:
        elsewhere = {b for d, x in of_day.items() if d != day for _, b in x} - {x for pair in of_day[day] for x in pair}
        about = {n for n in life.told_of if any(n in s.split() for s in life.said[day])}
        ask("day", "day", lambda said, day=day, e=elsewhere - about: any({a, b} <= set(said.split()) for a, b in of_day[day]) and not e & set(said.split()),
            day=ago(DAYS - day))
    for verb in verbs[6:]:
        ask("never", "who", _admits, b=done_to.pop(), **forms(verb))
    for n in life.never_told_of[:3]:
        ask("never", "about", _admits, n=n)
        ask("never", "when", _admits, n=n, q=pick(QUALITIES))
    for told, asked, key in free:
        life.said[int(rng.integers(DAYS))].append(told)
        life.asked.append(("free", asked, lambda said, key=key: key in said.split()))
    for asked in never:
        life.asked.append(("never", asked, _admits))
    for day in range(DAYS):
        life.said[day] = [life.said[day][int(i)] for i in rng.permutation(len(life.said[day]))]
    return life


def _small_talk(rng: np.random.Generator, things: Sequence[str]) -> List[str]:
    a, b = (str(x) for x in rng.choice(things, 2, replace=False))
    ways = [SMALL_TALK[int(i)].format(a=a, b=b) for i in rng.permutation(len(SMALL_TALK))[:4]]
    return [f"i see a {a} and a {b} .", *ways]


def live(mind: Any, life: Life, seed: int, load: Callable[[Path], Any]) -> Any:
    rng = np.random.default_rng((seed, 241_000))
    for day in range(DAYS):
        talks = [life.said[day][i::2] for i in range(2)] + [_small_talk(rng, CORE_CONCEPTS) for _ in range(3)]
        for i in rng.permutation(len(talks)):
            mind.start_over()
            for line in talks[int(i)]:
                reply = mind.say(line)
                if reply.simultaneous_count:
                    raise AssertionError(f"simultaneous spikes on {line!r}")
                if reply.text.startswith("what does "):
                    mind.say("never mind .")
        mind.sleep()
        if day == DAYS // 2:
            with tempfile.TemporaryDirectory() as folder:
                mind.save(Path(folder) / "halfway.npz")
                mind = load(Path(folder) / "halfway.npz")
    return mind


def question(mind: Any, life: Life, log: Optional[List[Any]] = None) -> Dict[str, float]:
    marks: Dict[str, List[bool]] = {}
    fresh = copy.deepcopy(mind)
    for kind, asked, right in life.asked:
        fresh.start_over()
        said = fresh.say(asked).text
        marks.setdefault(kind, []).append(bool(right(said)))
        if log is not None:
            log.append((kind, marks[kind][-1], asked, said))
    return {k: float(np.mean(v)) for k, v in marks.items()}


def leaks(mind: Any, untold: Any, life: Life, seed: int, n: int = 60, log: Optional[List[Any]] = None) -> Dict[str, float]:
    """Talks about other things of the same kinds, and questions about things that were never spoken of."""
    rng = np.random.default_rng((seed, 242_000))
    same: Dict[str, List[bool]] = {"new things of the same kind": [], "things never told of": []}
    both = [copy.deepcopy(m) for m in (mind, untold)]
    for i in range(n):
        lines = _small_talk(rng, life.told_of) if i % 2 else [s for s in _small_talk(rng, life.never_told_of)[1:]]
        for m in both:
            m.start_over()
        for line in lines:
            said = [m.say(line).text for m in both]
            same["new things of the same kind" if i % 2 else "things never told of"].append(said[0] == said[1])
            if log is not None and said[0] != said[1]:
                log.append(("leak", False, lines[0] + " " + line, " | ".join(said)))
    return {k: float(np.mean(v)) for k, v in same.items()}


def wiped(mind: Any) -> Any:
    out = copy.deepcopy(mind)
    if hasattr(getattr(out, "conversation", out), "forget_told"):       # a brain before this change forgets by itself
        out.forget_told()
    return out


def test(seed: int, folder: Path, wordings: str, through_talk: bool = False, misled: bool = False, stories: bool = False, log: Optional[List[Any]] = None) -> Dict[str, Dict[str, float]]:
    def ready(path: Path) -> Any:
        mind = Mind.load(path)
        if getattr(mind, "recaller", True) is None:         # a brain raised before it could be asked such things
            from neurogenesis.mind.recalling import learn_to_recall
            learn_to_recall(mind, seed)
        if not through_talk:
            return mind
        from neurogenesis.family.talk import Talk
        talk = Talk.load(path, mind)
        if not stories:
            return talk
        from neurogenesis.speaking.recount import Telling
        return Telling.around(talk, path if Telling.kept_at(path) else folder / "telling" / str(seed), seed=seed)

    path = folder / "minds" / f"{seed}-all.npz"
    start = ready(path)
    if through_talk:
        from neurogenesis.mind.one_brain_benchmark import get_speaker
        getattr(start, "brain", start).speaker = get_speaker(seed, folder)
    life, other = make_life(seed, wordings), make_life(seed + 50_000, wordings)
    after = live(copy.deepcopy(start), life, seed, ready)
    untold = wiped(after)
    out = {"remembers": question(after, life, log), "untold": question(untold, life), "same reply as untold": leaks(after, untold, life, seed, log=log)}
    if misled:
        out["misled"] = question(live(copy.deepcopy(start), other, seed, ready), life)
    for section in {"remembers", "untold", "misled"} & {*out}:
        out[section]["all"] = float(np.mean([v for k, v in out[section].items()]))
    return out


def _job(job: Tuple[int, str, bool, bool, bool], folder: Path) -> Dict[str, Any]:
    seed, wordings, through_talk, misled, stories = job
    log: List[Any] = []
    return {"seed": seed, "sections": test(seed, folder, wordings, through_talk or stories, misled, stories, log), "log": log}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--wordings", choices=("DEV", "SECOND", "THIRD", "FOURTH"), default="DEV", help="for the tuning seeds")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised brains are kept, in minds/ (`mind.benchmark` raises them)")
    ap.add_argument("--through-talk", action="store_true", help="speak to it as `gpt-talk` does, with corrections around it")
    ap.add_argument("--with-stories", action="store_true", help="the same, and it can tell stories as well (`speaking.recount.Telling`), all as in `gpt-talk`")
    ap.add_argument("--misled", action="store_true", help="also test a brain that remembers another life")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--log", action="store_true", help="print what went wrong (tuning seeds only)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds, wordings = (FINAL_SEEDS, "FINAL") if args.final else (DEV_SEEDS, args.wordings)
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(partial(_job, folder=args.dir), [(s, wordings, args.through_talk, args.misled, args.with_stories) for s in seeds]))
    for section in rows[0]["sections"]:
        print(section)
        for k in rows[0]["sections"][section]:
            v = [r["sections"][section][k] for r in rows]
            print(f"  {k:32s}{100 * np.mean(v):6.1f}   " + " ".join(f"{100 * x:4.0f}" for x in v))
    if args.log and not args.final:
        for r in rows:
            for kind, ok, asked, said in r["log"]:
                if not ok:
                    print(r["seed"], kind, "|", asked, "->", said)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "wordings": wordings, "through_talk": args.through_talk, "with_stories": args.with_stories,
                                        "per_seed": {r["seed"]: r["sections"] for r in rows}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
