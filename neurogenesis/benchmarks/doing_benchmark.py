"""
Doing what a verb says after watching somebody: "the girl will gorp the apple", then "gorp the lemon".

A brain that knows its objects, has heard its first verbs (`VerbWorld`) and has played for 800 steps in
the home of `acting_benchmark` watches a person there. The person does three things one after the
other, half of the time with the same object, and one sentence with an invented verb is said about
one of them. There are eight verbs, for fetching, heating, cooling, tasting, listening to, tasting
hot, bringing somewhere and opening. After 1, 3 and 10 such afternoons for each verb the brain is told
to do it, on new days, mostly with other objects, with everything lying elsewhere.

It has 40 actions and has to stop by itself. It counts as done if what the verb stands for is true then.
Each condition starts the same trial with the same play experience and independent records of attempts.

  sentence        finds out what was meant from the whole sentence and what it saw
  names, word     while watching, knows only which names are in it, or only hears the verb (see
                  `verb_benchmark`), so it can only link the verb to what became of anybody
  copying         does the person's steps again, those of the last time it believes the verb was meant
  told_goal       is given the right goal: the most that better understanding could bring
  random_actions  any action on anything in view; done as soon as it happens to be true

    python3 -m neurogenesis.benchmarks.doing_benchmark
    python3 -m neurogenesis.benchmarks.doing_benchmark --final --out results/doing_independent_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.acting import SituationMap
from neurogenesis.brain.doing import Doer, Wish
from neurogenesis.conversation.benchmark import _SYLLABLES, raised_brain
from neurogenesis.conversation.verb_learning import HEEDS, VerbLearner
from neurogenesis.shared.experience import Diary
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.home_people import DOINGS, PLACES, SAFE_THINGS, SAID, Afternoon, Doing, Person, is_done, rooms_of
from neurogenesis.world.home_world import ACTIONS, HomeWorld
from neurogenesis.world.verb_world import VERBS, Scene, VerbWorld

PLAY = 800
BUDGET = 40
AFTERNOONS = 10
TESTED_AFTER = (1, 3, 10)
DAYS = 6                   # on which each verb is tried, each time it is tested
LESSONS_PER_VERB = 12

GOALS: Dict[str, Callable[[HomeWorld, Optional[str]], Wish]] = {
    "fetch": lambda w, p: {"thing": "held"}, "heat": lambda w, p: {"warmth": "hot"}, "cool": lambda w, p: {"warmth": "cold"},
    "taste": lambda w, p: {"sensed": "taste"}, "listen": lambda w, p: {"sensed": "listen"},
    "taste hot": lambda w, p: {"sensed": "taste", "warmth": "hot"}, "bring": lambda w, p: {"room": rooms_of(w, p)},
    "open": lambda w, p: {"lid": "open"},
}


class Trial:
    """A new day, and something to do."""

    def __init__(self, home: HomeWorld, what: str, seed: int):
        self.seed = seed
        rng = np.random.default_rng(seed + 230_000)
        self.what, self.world = what, home.copy(seed + 41)
        self.place = str(rng.choice(PLACES)) if what == "bring" else "cupboard" if what == "open" else None
        while True:
            self.world.new_day()
            could = [i for i, t in enumerate(self.world.things) if t in SAFE_THINGS]
            if could:
                self.thing = int(rng.choice(could))
                if not is_done(self.world, what, self.thing, self.place):
                    break
        self.name = None if what == "open" else self.world.things[self.thing]

    def order(self, word: str) -> List[str]:
        return (SAID[self.what].format(v=word, t=self.name, p=self.place) + " .").split()

    def done(self, sensed: Optional[str]) -> bool:
        return is_done(self.world, self.what, self.thing, self.place, sensed)

    def fresh(self) -> "Trial":
        return copy.deepcopy(self)

    def ready(self, trained: Doer) -> Tuple["Trial", Doer]:
        """Share the frozen model, never the attempts or plans from another test."""
        trial = self.fresh()
        doer = copy.copy(trained)
        doer.learning = False
        doer.rng = np.random.default_rng(self.seed + 250_000)
        doer.tried = trained.tried.copy()
        doer.diary = Diary()
        doer.map, doer.hunches = SituationMap(), SituationMap()
        doer._predicted = {}
        doer.move_to(trial.world)
        return trial, doer


def by_chance(trial: Trial, rng: np.random.Generator) -> bool:
    for _ in range(BUDGET):
        view = trial.world.in_view()
        event = trial.world.act(str(rng.choice(ACTIONS)), view[rng.integers(len(view))] if view else None)
        if trial.done(event.sensed):
            return True
    return False


def by_copying(trial: Trial, doer: Doer, seen: Optional[Doing]) -> bool:
    """The same steps; what was done to the thing is done to the one named now, if it is in sight."""
    event = None
    for action, _ in seen.steps if seen else ():
        here = [i for i in trial.world.in_view() if doer.things[i].word == trial.name]
        event = trial.world.act(action, here[0] if here else None)
        doer.look_around()
    return trial.done(event.sensed if event else None)


def by_wish(trial: Trial, doer: Doer, thing: Optional[str], wish: Wish) -> bool:
    _, event = doer.carry_out(thing, wish, BUDGET)
    return trial.done(event.sensed)


def grow_up(seed: int, folder: str) -> Tuple[Any, HomeWorld, Doer]:
    model, home = raised_brain(seed, Path(folder)), HomeWorld(seed)
    doer = Doer(model, home.copy(seed + 7), seed)
    doer.play(PLAY)
    doer.learning = False
    return model, home, doer


def run_seed(seed: int, folder: str) -> Dict[str, Any]:
    model, home, doer = grow_up(seed, folder)
    rng = np.random.default_rng(seed + 240_000)
    world = VerbWorld(seed)
    words: Dict[str, str] = {}
    for d in DOINGS:
        while (word := "".join(rng.choice(_SYLLABLES, size=2)) + "p") in words.values():
            pass
        words[d] = word
    lessons = [(world.scene(v, v, alone=True), v) for v in map(str, rng.permutation(list(VERBS) * LESSONS_PER_VERB))]
    person = Person(home, world, seed)
    watched: List[List[Tuple[str, Afternoon]]] = [
        [(d, person.afternoon(d, words[d])) for d in map(str, rng.permutation(DOINGS))] for _ in range(AFTERNOONS)
    ]
    trials = [Trial(home, d, 1000 * seed + 10 * k + i) for k in range(DAYS) for i, d in enumerate(DOINGS)]
    out: Dict[str, List[float]] = defaultdict(list)

    def note(name: str, trial: Trial, right: bool) -> None:
        out[name].append(right)
        out[f"{name}: {trial.what}"].append(right)

    for trial in trials:
        note("random_actions", trial, by_chance(trial.fresh(), rng))
        t, d = trial.ready(doer)
        note("told_goal", trial, by_wish(t, d, t.name, GOALS[t.what](t.world, t.place)))
    for heeds in HEEDS:
        verbs = VerbLearner(model, seed, heeds)
        verbs.nouns |= set(PLACES)
        verbs.first_lessons(lessons)
        last: Dict[str, Doing] = {}
        for n, afternoons in enumerate(watched, 1):
            for what, a in afternoons:
                choice = verbs.hear(_as_scene(a))
                last[what] = a.doings[choice]
                out[f"{heeds}: meant {n}"].append(choice == a.about)
            if n not in TESTED_AFTER:
                continue
            for trial in trials:
                t, d = trial.ready(doer)
                thing, wish = d.understand(t.order(words[t.what]), verbs)
                note(f"{heeds} {n}", trial, by_wish(t, d, thing, wish))
                if heeds == "sentence":
                    t, d = trial.ready(doer)
                    note(f"copying {n}", trial, by_copying(t, d, last[t.what]))
        if not verbs.net.verify_dales_law():
            raise AssertionError("Dale's law is broken")
    return {"seed": seed, **{k: float(np.mean(v)) for k, v in out.items()}}


def _as_scene(a: Afternoon) -> Scene:
    return Scene(a.words, [d.happening for d in a.doings], a.about, a.words[3])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or min(len(seeds), os.cpu_count() or 1)) as pool:
        rows = list(pool.map(partial(run_seed, folder=args.brains), seeds))
    summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k in rows[0] if k != "seed" for v in [[r[k] for r in rows]]}
    for k, s in summary.items():
        if ":" not in k or "meant" in k and int(k.split()[-1]) in TESTED_AFTER:
            by = [f"{d} {100 * summary[f'{k}: {d}']['mean']:.0f}" for d in DOINGS if f"{k}: {d}" in summary]
            print(f"{k:22s} {100 * s['mean']:.1f}±{100 * s['std']:.1f}  " + "  ".join(by))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "play": PLAY, "summary": summary, "per_seed": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
