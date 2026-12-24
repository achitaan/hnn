"""
Is a word that was heard in one skill understood in another?

Invented words are taught in one way and tested in another. The lessons use half of the everyday
things, the tests the other half.

  ways to learn one   compared   "this one is more plomy ." about one of two things on the workbench
                      pointed    "this is plomy ." about one thing
                      changed    "now it is more plomy ." about a thing before and after something was done to it
                      told       "plomy means hot ."
                      done       "i zorf it ." while a thing is heated (a word for an event)
  ways to use one     talk       "is it plomy ?"
                      compare    "which one is more plomy ?"
                      plan       "how do i make it plomy ?"
                      wish       "i want something plomy .", and it has to be fetched
                      happen     "i zorf it . is it hot ?"

For each pair of them: never taught, an equally long lesson about other words, taught this way, taught
wrongly (every word with the lessons of another one), taught this way and then wiped from the shared
store, and taught directly. "unnamed" are words for how heavy things are, for which the brain has
no word of its own, so that no other word can stand in.

Told is wiring: the links of one word are copied to another. In all other ways the links are learned
from what was sensed.

    python3 -m neurogenesis.benchmarks.word_meanings_benchmark --dir /tmp/brains          # minds as saved by `mind.benchmark`
    python3 -m neurogenesis.benchmarks.word_meanings_benchmark --dir /tmp/brains --final --out results/word_meanings_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.mind.mind import Mind
from neurogenesis.shared.experience import Moment, join
from neurogenesis.shared.scoring import carried_over
from neurogenesis.training.tool_practice import CLEAR, bench_with, two_takes, two_that_differ
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.transformer.reasoning_benchmark import has, real_state
from neurogenesis.transformer.tool_talk_benchmark import a_scene
from neurogenesis.world.events import EVENTS, happen, happen_in_turn
from neurogenesis.world.home_world import COLD, HOT, Goal, HomeWorld, has_qualities
from neurogenesis.world.sensory_world import CORE_CONCEPTS, EmbodiedWorld
from neurogenesis.world.workbench import TOOLS, Workbench

HEARD = 25      # times each word is heard in a lesson
QUALITIES: Dict[str, Tuple[str, int, int]] = {
    "hot": ("touch", 0, 1), "cold": ("touch", 0, -1), "hard": ("touch", 1, 1), "soft": ("touch", 1, -1),
    "wet": ("touch", 3, 1), "dry": ("touch", 3, -1), "loud": ("sound", 0, 1), "quiet": ("sound", 0, -1),
}
UNNAMED: Dict[str, Tuple[str, int, int]] = {"heavy": ("touch", 4, 1), "light": ("touch", 4, -1)}
CHANGED = ("hot", "cold", "wet", "loud", "quiet")      # what events bring about without always bringing something else too
ALL = {**QUALITIES, **UNNAMED}
CONDITIONS = ("never", "other", "elsewhere", "wrongly", "wiped", "directly")

# (learned, used, words)
DIRECTIONS: Dict[str, Tuple[str, str, Tuple[str, ...]]] = {
    "compared -> talk": ("compared", "talk", tuple(QUALITIES)),
    "compared -> talk, unnamed": ("compared", "talk", tuple(UNNAMED)),
    "compared -> plan": ("compared", "plan", ("hot", "cold", "hard", "wet")),
    "compared -> wish": ("compared", "wish", ("hot", "cold", "hard", "soft", "wet", "loud", "quiet")),
    "pointed -> compare": ("pointed", "compare", tuple(QUALITIES)),
    "pointed -> compare, unnamed": ("pointed", "compare", tuple(UNNAMED)),
    "pointed -> talk": ("pointed", "talk", tuple(QUALITIES)),
    "changed -> talk": ("changed", "talk", CHANGED),
    "changed -> compare": ("changed", "compare", CHANGED),
    "told -> compare": ("told", "compare", tuple(QUALITIES)),
    "done -> happen": ("done", "happen", EVENTS),
}
DIRECT = {"talk": "told", "plan": "told", "wish": "told", "compare": "compared", "happen": "known"}

# FIRST and SECOND while tuning. SECOND was the final set of the first report (`results/word_meanings_final_first.json`).
FIRST: Dict[str, Tuple[str, ...]] = {
    "talk": ("is it {w} ?",), "compare": ("which one is more {w} ?",), "plan": ("how do i make it {w} ?",),
    "wish": ("i want something {w} .",), "happen": ("i {w} it .",),
}
SECOND: Dict[str, Tuple[str, ...]] = {
    "talk": ("is the {n} {w} ?", "tell me , is the {n} {w} ?", "so , is it {w} now ?"),
    "compare": ("and which of them is more {w} ?", "say , which one is more {w} ?", "which of these two is more {w} ?"),
    "plan": ("how can i get it {w} ?", "do you know how i make the {n} {w} ?", "how would i make it {w} ?"),
    "wish": ("i want to have something {w} .", "get me something {w} .", "please find something {w} ."),
    "happen": ("now we {w} the {n} .", "look , i {w} it .", "and then i {w} the {n} ."),
}
FINAL: Dict[str, Tuple[str, ...]] = {
    "talk": ("do you think the {n} is {w} ?", "would you say it is {w} ?", "well , is the {n} {w} ?"),
    "compare": ("i would like to know which one is more {w} .", "out of the two , which is more {w} ?", "which thing here is more {w} ?"),
    "plan": ("what could i do to make it {w} ?", "how do you get the {n} {w} ?", "please say how i can make it {w} ."),
    "wish": ("could you get me something {w} ?", "i am looking for something {w} .", "go and find something {w} ."),
    "happen": ("today i {w} the {n} .", "see , we {w} it .", "for fun i {w} the {n} ."),
}

WORDINGS = {"first": FIRST, "second": SECOND, "final": FINAL}


def invented(n: int, rng: np.random.Generator) -> List[str]:
    """Words that end in a letter no other word here ends in."""
    out: List[str] = []
    while len(out) < n:
        word = "".join(str(rng.choice(list("kmprtvz"))) + str(rng.choice(list("aeiou"))) for _ in range(2)) + "x"
        if word not in out:
            out.append(word)
    return out


def _really(state: Dict[str, np.ndarray], quality: str) -> Optional[bool]:
    if quality in UNNAMED:
        sense, i, direction = UNNAMED[quality]
        value = float(state[sense][i])
        return None if 0.38 < value < 0.62 else (value > 0.5) == (direction > 0)
    return has(state, quality)


class Pupil:
    def __init__(self, mind: Mind, seed: int, wordings: Dict[str, Tuple[str, ...]]):
        self.start, self.seed, self.wordings = mind, seed, wordings
        self.bench, self.world = Workbench(seed), EmbodiedWorld(seed=seed)
        rng, things = np.random.default_rng(seed + 220_000), []
        while not all(any(_really(real_state(c), q) is yes for c in half) for half in (things[:12], things[12:]) for q in ALL for yes in (True, False)):
            things = [CORE_CONCEPTS[int(i)] for i in rng.permutation(len(CORE_CONCEPTS))]
        self.lesson_things, self.test_things = things[:12], things[12:]

    # -- Teaching --------------------------------------------------------------------
    def teach(self, mind: Mind, way: str, names: Dict[str, str], rng: np.random.Generator) -> None:
        """`names`: the word that is said for each quality, or event."""
        if way == "told":
            for quality, word in names.items():
                mind.say(f"{word} means {quality} .")
            mind.start_over()
            return
        hands = mind.tools.tools
        for _ in range(HEARD):
            for quality in rng.permutation(list(names)):
                word = names[str(quality)]
                if way == "compared":
                    this, other = two_that_differ(self.bench, rng, *ALL[quality], self.lesson_things)
                    hands.hear(f"this one is more {word} .", *(two_takes(self.bench, t, rng, CLEAR) for t in (this, other)))
                elif way == "pointed":
                    states = [s for c in self.lesson_things if _really(s := real_state(c), quality)]
                    mind.meanings.hear(("this", "is", word), self._feel(states[rng.integers(len(states))], rng))
                else:
                    before, after = self._something_done(str(quality), way, rng)
                    said = ("i", word, "it") if way == "done" else ("now", "it", "is", "more", word)
                    mind.meanings.hear(said, self._feel(before, rng), self._feel(after, rng), doing=way == "done")

    def _something_done(self, quality: str, way: str, rng: np.random.Generator) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        while True:
            state = real_state(self.lesson_things[rng.integers(len(self.lesson_things))])
            if way == "done":
                return state, happen(state, quality)
            after = happen(state, EVENTS[rng.integers(len(EVENTS))])
            sense, i, direction = ALL[quality]
            if direction * (after[sense][i] - state[sense][i]) >= 0.2:
                return state, after

    @staticmethod
    def _feel(state: Dict[str, np.ndarray], rng: np.random.Generator) -> Moment:
        return Moment(np.clip(join(state) + rng.normal(0, CLEAR, 24), 0, 1).astype(np.float32))

    # -- Testing ---------------------------------------------------------------------
    def _say(self, use: str, rng: np.random.Generator, word: str, thing: str = "") -> str:
        options = self.wordings[use]
        return options[rng.integers(len(options))].format(w=word, n=thing)

    def test(self, mind: Mind, use: str, names: Dict[str, str]) -> float:
        """How often it is right, every word counting the same."""
        rng = np.random.default_rng((self.seed, 221_000))
        return float(np.mean([getattr(self, f"_test_{use}")(mind, quality, word, rng) for quality, word in names.items()]))

    def _test_talk(self, mind: Mind, quality: str, word: str, rng: np.random.Generator) -> float:
        marks: Dict[bool, List[bool]] = {True: [], False: []}
        for thing in self.test_things:
            true = _really(real_state(thing), quality)
            if true is not None:
                mind.start_over()
                mind.say(f"i see a {thing} .")
                reply = mind.say(self._say("talk", rng, word, thing)).text
                marks[true].append(reply.split()[:1] == ["yes" if true else "no"])
        return float(np.mean([np.mean(m) for m in marks.values() if m]))      # yes and no count the same

    def _test_compare(self, mind: Mind, quality: str, word: str, rng: np.random.Generator) -> float:
        marks: List[bool] = []
        sense, i, direction = ALL[quality]
        while len(marks) < 12:
            there, sensed = a_scene(self.world, rng, "clear", [None, None], self.test_things)
            apart = there[1].really(sense, i) - there[0].really(sense, i)
            if abs(apart) >= 0.1:
                mind.meet([sensed[0], sensed[1]], bench_with(self.bench, TOOLS, there, rng))
                reply = mind.say(self._say("compare", rng, word)).text
                marks.append(f"the {('first', 'second')[int(direction * apart > 0)]} one" in reply)
        return float(np.mean(marks))

    def _test_plan(self, mind: Mind, quality: str, word: str, rng: np.random.Generator) -> float:
        marks = []
        for thing in self.test_things:
            state = real_state(thing)
            if has(state, quality) is False and any(has(happen(state, e), quality) for e in EVENTS):
                mind.start_over()
                mind.say(f"i see a {thing} .")
                steps = [w for w in mind.say(self._say("plan", rng, word, thing)).text.split() if w in EVENTS]
                marks.append(0 < len(steps) <= 2 and has(happen_in_turn(state, steps), quality) is True)
        return float(np.mean(marks))

    def _test_wish(self, mind: Mind, quality: str, word: str, rng: np.random.Generator) -> float:
        marks = []
        warmth = quality in ("hot", "cold")
        goal = Goal("listen" if quality in ("loud", "quiet") else "touch", () if warmth else (quality,), quality if warmth else None)
        for k in range(4):
            home = HomeWorld.large(self.seed).copy(self.seed * 1000 + 900 + k)
            home.new_day(goal)
            mind.start_over()
            mind.actor.move_to(home)
            reply = mind.say(self._say("wish", rng, word)).text
            held = home.held
            marks.append(reply.startswith("here is") and held is not None and has_qualities(home.things[held], goal) and not (
                quality == "hot" and home.temperature[held] < HOT or quality == "cold" and home.temperature[held] > COLD))
        return float(np.mean(marks))

    def _test_happen(self, mind: Mind, event: str, word: str, rng: np.random.Generator) -> float:
        marks = []
        for thing in self.test_things:
            state = real_state(thing)
            after = happen(state, event)
            for quality in QUALITIES:
                now = has(after, quality)
                if now is None or has(state, quality) is None or has(state, quality) == now:
                    continue
                mind.start_over()
                mind.say(f"i see a {thing} .")
                mind.say(self._say("happen", rng, word, thing))
                marks.append(mind.say(f"is it {quality} ?").text.split()[:1] == ["yes" if now else "no"])
        return float(np.mean(marks)) if marks else 1.0

    # -- One direction under all conditions --------------------------------------------
    def score(self, direction: str) -> Dict[str, float]:
        way, use, qualities = DIRECTIONS[direction]
        words = invented(2 * len(qualities), np.random.default_rng((self.seed, 222_000)))
        names, others = dict(zip(qualities, words)), dict(zip(qualities, words[len(qualities):]))
        rng = lambda: np.random.default_rng((self.seed, 223_000))      # noqa: E731
        # Every word gets the lessons of one that is about something else
        moved = dict(zip(qualities, [words[(i + 2) % len(qualities)] for i in range(len(qualities))]))
        if len(qualities) == 2:
            moved = dict(zip(("hot", "wet"), words))
        out: Dict[str, float] = {}
        for condition in CONDITIONS:
            mind, asked = copy.deepcopy(self.start), names
            before = copy.deepcopy(mind.meanings)
            if condition == "other":
                self.teach(mind, way, others, rng())
            elif condition in ("elsewhere", "wiped"):
                self.teach(mind, way, names, rng())
            elif condition == "wrongly":
                self.teach(mind, way, moved, rng())
            elif condition == "directly":
                if DIRECT[use] == "known" or DIRECT[use] == "told" and qualities[0] in UNNAMED:
                    # a word it has always known, or the nearest there is to telling: hearing it of single things
                    if use == "happen":
                        asked = {q: q for q in qualities}
                    else:
                        self.teach(mind, "pointed", names, rng())
                else:
                    self.teach(mind, DIRECT[use], names, rng())
            if condition == "wiped":
                mind.meanings = before
            out[condition] = self.test(mind, use, asked)
        return out


def run_job(job: Tuple[int, str], folder: Path, wordings: str) -> Tuple[int, str, Dict[str, float]]:
    seed, direction = job
    mind = Mind.load(folder / "minds" / f"{seed}-all.npz", home=HomeWorld.large(seed).copy(seed + 7))
    return seed, direction, Pupil(mind, seed, WORDINGS[wordings]).score(direction)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"))
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--directions", nargs="+", default=list(DIRECTIONS), choices=list(DIRECTIONS))
    ap.add_argument("--wordings", choices=("first", "second"), default="second")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds: Sequence[int] = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(partial(run_job, folder=args.dir, wordings="final" if args.final else args.wordings), [(s, d) for d in args.directions for s in seeds]))
    result: Dict[str, Any] = {}
    print(f"{'':30s}" + "".join(f"{c:>11s}" for c in CONDITIONS))
    for d in args.directions:
        scores = {c: [r[2][c] for s in seeds for r in rows if r[:2] == (s, d)] for c in CONDITIONS}
        judged = carried_over(*(scores[c] for c in ("never", "elsewhere", "directly", "wrongly", "wiped"))) if len(seeds) > 1 else {}
        result[d] = {"kind": "wiring" if DIRECTIONS[d][0] == "told" else "learned", "scores": scores, **judged}
        print(f"{d:30s}" + "".join(f"{100 * np.mean(scores[c]):11.1f}" for c in CONDITIONS)
              + f"   {result[d]['kind']}, carries over: {judged.get('carries_over')}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "directions": result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
