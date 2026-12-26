"""
Does the brain find out by playing what unknown tools are good for, and use them on errands?

The brain with every skill lives alone for some days in a `world.gadgets.GadgetHome`: a home with doers, meters, an opener and
toys that it has never seen and that nobody explains. Then a copy of it is sent on errands: the four kinds that take such a tool, and
the six kinds of `goal_benchmark`, where they only lie in the way.

Lives, all equally long:

  learned     `Discoverer`: plays with whatever it likes, chosen by the circuit that chooses all help
  any         the same, but it plays with anything on anything, at random
  no_play     the same, but it never plays with what can be carried
  nothing_works   plays as `learned` does, while no new tool works; they all work in the exam
  resident    `Resident`, the brain as it was before; it has only furniture to use, and a coin that fits no lock here
  dials       the same, and after that `play_with_new_tools`, the routine written by hand for tools with a dial, for as long as it takes

  told        lives as `learned`, but is told by hand what each new tool does: the best that playing can come to

Exams: all, no_gadgets (the new tools are gone), broken_gadgets (they do nothing, or show anything, from that day on).

`--part old` looks at forgetting: the tests that each older skill was built with.

Seeds follow `fair_benchmark`. Tuning seeds have the tools of the PRACTICE set, the final seeds those of FINAL. `--fresh` has a third set, and an exam `alone`: no tools, no person and no notebook.

    python3 -m neurogenesis.benchmarks.gadget_benchmark --dir /tmp/brains --keep /tmp/gadgets
    python3 -m neurogenesis.benchmarks.gadget_benchmark --final --out results/gadgets_final.json
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.benchmarks.carry_over_benchmark import raise_mind
from neurogenesis.benchmarks.goal_benchmark import _kept, practised_chooser
from neurogenesis.benchmarks.living_benchmark import ACTS, wanted
from neurogenesis.brain.choosing import Chooser
from neurogenesis.brain.consequences import Doing, State
from neurogenesis.brain.discovering import USE, Discoverer, sketch
from neurogenesis.brain.living import Resident
from neurogenesis.brain.tool_use import DIAL_AT, N_QUALITIES, SENSE_OF, SENSE_SIZES
from neurogenesis.mind.benchmark import JOINED, OWN_TEST, get_mind, test_first_skills
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.gadgets import NEW_KINDS, OPENER, GadgetHome
from neurogenesis.world.living_home import KINDS
from neurogenesis.world.workbench import Workbench

HOMES, ERRANDS_FROM, TASKS, DAYS = 70_000, 30_000, 10, 20
MORE_HOMES = 100_000
FRESH_HOMES = 110_000            # for the FRESH tools, on top of HOMES
LIVES = ("learned", "any", "no_play", "nothing_works", "resident", "dials")
PLAYERS = (*LIVES[:1], "told", *LIVES[1:])
EXAMS: Dict[str, Dict[str, Any]] = {"all": {}, "no_gadgets": dict(gadgets_there=False), "broken_gadgets": {},
                                    "alone": dict(gadgets_there=False, tools=False, person=False, notebook=False)}
OLD_LIVES = ("before", "resident", "learned")
ONLY_ALL = ("any", "nothing_works", "dials")


def brain_of(seed: int) -> int:
    """With `--homes`, one brain moves into several homes, each under a number of its own."""
    return seed % MORE_HOMES


def home_of(seed: int, which: str) -> GadgetHome:
    home = GadgetHome(HOMES + seed + (FRESH_HOMES if which == "fresh" else 0), which)
    home.dials = Workbench(brain_of(seed)).dials         # of the make that this brain knows
    return home


def asked_there(seed: int, which: str, tasks: int) -> Tuple[List[Tuple[str, int]], List[Any]]:
    """The errands of the exam, and what no goal of its own may be about."""
    home, asked, barred = home_of(seed, which), [], []
    for kind in (*NEW_KINDS, *KINDS):
        number, found = ERRANDS_FROM, 0
        while found < tasks:
            home.begin(kind, number)
            asks = wanted(home)
            if asks is None or len(asks) > 1 or home.task.goal.thing:
                asked.append((kind, number))
                found += 1
                if asks and len(asks) > 1:
                    barred.append(asks)
            number += 1
    return asked, barred


class Told(Discoverer):
    """Knows by heart what the new tools do. Everything else, also telling them apart, it does as `Discoverer` does."""

    def tell(self) -> "Told":
        known, user, home = self.mind.model.consequences, self.mind.tools.tools, self.home
        for name in [n for n, d in known.doings.items() if d.using is not None and not d.using.startswith("thing ")]:
            known._forget(name)
        self.truth: Dict[str, Any] = {}
        self.keys = {}
        named = set()
        for gadget in home.gadgets.values():
            looks = [{"image": self.model.sensory_brain.look(home._shelf.sample(gadget.name, rng=np.random.default_rng(k)).image)} for k in (1, 2)]
            name = f"told {gadget.name}"
            self.sketches[name] = [sketch(look) for look in looks]
            old = self.explorer.closest(looks, among={k: v for k, v in self.sketches.items() if k != name and v}) if len(self.sketches) > 1 else ("", 9.0)
            if old[1] <= self.explorer.NEW_ABOVE and old[0] not in named:          # what it has met it goes on calling as before
                del self.sketches[name]
                name = old[0]
            named.add(name)
            user.tools.pop(name, None)
            self.n_readings.pop(name, None)
            if gadget.does is not None:
                event = f"{USE} {name}"
                known._cell_for(event)
                known.doings[event] = Doing(USE, name)
                self.truth[event] = gadget.does
            elif gadget.measures is not None:
                sense, index = gadget.measures
                quality = int(np.argmax(SENSE_OF == list(SENSE_SIZES).index(sense))) + index
                both = np.zeros(N_QUALITIES)
                both[quality] = np.sign(gadget.dial.highest - gadget.dial.lowest)
                user.tools[name] = {"times": 100, "dial": 1.0, "felt": np.ones(N_QUALITIES), "both": both,
                                    "seen": np.zeros(len(DIAL_AT)), "feels": np.full((len(DIAL_AT), N_QUALITIES), 0.5)}
                self.n_readings[name] = 100
            elif gadget.sort == OPENER:
                self.keys[name] = [True]
        self._foreseen.clear()
        return self

    def _foresee(self, state: State, event: str) -> State:
        does = self.truth.get(event)
        return super()._foresee(state, event) if does is None else does(state)


def live(seed: int, which: str, life: str, folder: Path, barred: Sequence[Any], days: int) -> Resident:
    mind = get_mind(brain_of(seed), JOINED, folder)
    mind.chooser = Chooser.load(practised_chooser(brain_of(seed), folder))
    sort = Resident if life in ("resident", "dials") else Discoverer
    home = home_of(seed, which)
    if life == "nothing_works":
        home = home.with_help(broken_gadgets=home.gadgets)
    who = sort(mind, home, seed=seed, barred=barred)
    if sort is Discoverer:
        who.plays, who.picks = life != "no_play", "any" if life == "any" else "learned"
    who.live(days, ACTS)
    if life == "dials":
        who.bedtime, who.learning = None, False
        who.play_with_new_tools()
    if life == "nothing_works":
        who.home = home.with_help(broken_gadgets=())
    return who


def exam(who: Any, asked: Sequence[Tuple[str, int]], name: str) -> Dict[str, float]:
    """`who` is changed by it; give it a copy."""
    who.home = who.home.with_help(**(dict(broken_gadgets=who.home.gadgets) if name == "broken_gadgets" else EXAMS[name]))
    who.learning = False
    marks: Dict[str, List[float]] = {}
    acts = []
    for kind, number in asked:
        who.home.begin(kind, number)
        who.do_task()
        marks.setdefault(kind, []).append(float(bool(who.home.done)))
        acts.append(who.home.steps)
    if who.chooser.ties or not who.chooser.values.net.verify_dales_law():
        raise AssertionError("simultaneous spikes, or Dale's law is broken")
    gc.collect()
    out = {k: float(np.mean(m)) for k, m in marks.items()}
    means = {name: float(np.mean([out[k] for k in some if k in out])) for name, some in (("new", NEW_KINDS), ("old", KINDS)) if set(some) & set(out)}
    return {**out, **means, "acts": float(np.mean(acts))}


def found_out(who: Discoverer) -> List[Dict[str, Any]]:
    """What it has made of each new tool, for looking into it."""
    known, user, rows = who.mind.model.consequences, who.mind.tools.tools, []
    for gadget in who.home.gadgets.values():
        looks = [{"image": who.model.sensory_brain.look(who.home._shelf.sample(gadget.name, rng=np.random.default_rng(k)).image)} for k in (1, 2)]
        name, strange = who.explorer.closest(looks, among=who.sketches)
        row = {"sort": gadget.sort, "name": name if strange <= who.explorer.NEW_ABOVE else None, "days_met": len(who.met_on.get(name, ())),
               "played": len(who.came_of.get(name, ())), "news": float(np.sum(who.came_of.get(name, [0]))), "tried_on_locks": len(who.keys.get(name, ())), "opens": any(who.keys.get(name, ())),
               "events": [[n, d.reliable] for n, d in known.doings.items() if d.using == name], "readings": who.n_readings.get(name, 0)}
        if name in user.tools:
            tells = user.tells(name)
            row["tells"] = [int(np.argmax(np.abs(tells))), float(np.max(np.abs(tells)))]
        rows.append(row)
    return rows


def run_job(job: Tuple[int, str], folder: Path, which: str, days: int, tasks: int, exams: Sequence[str]) -> Dict[str, Any]:
    seed, life = job
    asked, barred = asked_there(seed, which, tasks)
    who = live(seed, which, life, folder, barred, days)
    out: Dict[str, Any] = {"seed": seed, "life": life, "exams": {}}
    names = [e for e in exams if e == "all" or life not in ONLY_ALL]
    out["exams"][life] = {e: exam(copy.deepcopy(who), asked, e) for e in names}
    if isinstance(who, Discoverer):
        out["found_out"] = found_out(who)
        out["plays"], out["strange"] = len(who.used_on) + sum(map(len, who.keys.values())), len(who.sketches)
        kinds = sorted(who.came_of)
        out["played_with"] = {"strange": sum(len(who.came_of[k]) for k in kinds if k in who.sketches), "everyday": sum(len(who.came_of[k]) for k in kinds if k not in who.sketches)}
    if life == "learned":
        told = copy.deepcopy(who)
        told.__class__ = Told
        out["exams"]["told"] = {e: exam(copy.deepcopy(told.tell()), asked, e) for e in names}
    return out


def run_old(job: Tuple[int, str], folder: Path, which: str, days: int) -> Dict[str, Any]:
    """The tests that each older skill was built with: before living here, or after living as `Resident` or as `Discoverer`."""
    seed, life = job
    who = live(seed, which, "resident" if life == "before" else life, folder, (), 0 if life == "before" else days)
    out: Dict[str, float] = {}
    for part in (test_first_skills(who.model, seed), *(test(who.mind, seed, False) for test in OWN_TEST.values())):
        for section, marks in part.items():
            out.update({f"{section}: {k}": float(v) for k, v in marks.items() if isinstance(v, (int, float))})
    return {"seed": seed, "life": life, "scores": out}


def judge_old(rows: Sequence[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    at = {(r["seed"], r["life"]): r["scores"] for r in rows}
    out: Dict[str, Any] = {}
    for name in at[seeds[0], "learned"]:
        scores = {life: [at[s, life][name] for s in seeds] for life in OLD_LIVES}
        out[name] = {**{life: float(np.mean(v)) for life, v in scores.items()},
                     "learned - before": paired(scores["learned"], scores["before"])._asdict(),
                     "learned - resident": paired(scores["learned"], scores["resident"])._asdict()}
    return out


def show_old(found: Dict[str, Any]) -> None:
    """Whatever changed for certain, either way."""
    print(f"{len(found)} scores of older skills")
    for name, row in found.items():
        for against in ("learned - before", "learned - resident"):
            d = row[against]
            if d["low"] > 0 or d["high"] < 0:
                print(f"  {name}, {against}: {row[against.split(' - ')[1]]:.3f} to {row['learned']:.3f} ({d['low']:+.3f} to {d['high']:+.3f})")


def judge(rows: Sequence[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    at = {(r["seed"], p): e for r in rows for p, e in r["exams"].items()}
    players = [p for p in PLAYERS if (seeds[0], p) in at]
    score = lambda p, e, what: [at[s, p][e][what] for s in seeds]
    out: Dict[str, Any] = {"done": {f"{p}, {e}": {k: float(np.mean(score(p, e, k))) for k in at[seeds[0], p][e]} for p in players for e in at[seeds[0], p]}, "differences": {}}
    if len(seeds) > 1 and "learned" in players:
        ways = [(f"learned - {p}", ("learned", "all"), (p, "all")) for p in players if p != "learned"]
        ways += [("learned: with the new tools - without", ("learned", "all"), ("learned", "no_gadgets")),
                 ("learned: broken - without", ("learned", "broken_gadgets"), ("learned", "no_gadgets"))]
        for name, a, b in ways:
            for what in (*NEW_KINDS, "new", "old"):
                if a[1] in at[seeds[0], a[0]] and b[1] in at[seeds[0], b[0]]:
                    out["differences"][f"{name}, {what}"] = paired(score(*a, what), score(*b, what))._asdict()
    return out


def show(found: Dict[str, Any]) -> None:
    columns = (*NEW_KINDS, *KINDS, "new", "old", "acts")
    print(f"{'errands done, %':26s}" + "".join(f"{k:>11s}" for k in columns))
    for name, row in found["done"].items():
        print(f"{name:26s}" + "".join(f"{row[k] * (1 if k == 'acts' else 100):11.1f}" for k in columns if k in row))
    for name, d in found["differences"].items():
        print(f"  {name}: {100 * d['mean']:+.1f} ({100 * d['low']:+.1f} to {100 * d['high']:+.1f})")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds, with the FINAL tools")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--lives", nargs="+", choices=LIVES, default=LIVES)
    ap.add_argument("--part", choices=("errands", "old"), default="errands", help="old: what happens to all older skills")
    ap.add_argument("--exams", nargs="+", choices=tuple(EXAMS), default=tuple(EXAMS)[:3])
    ap.add_argument("--fresh", action="store_true", help="with the FRESH tools, in homes and on errands of their own: for scoring the pieces of a round once they are joined")
    ap.add_argument("--homes", type=int, default=1, help="for tuning: so many homes for each brain")
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--tasks", type=int, default=TASKS, help="of each kind")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--keep", type=Path, help="folder for what each job gave, so that a run that was stopped can go on")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    brains, seeds = seeds, [s + MORE_HOMES * h for h in range(args.homes) for s in seeds]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        list(pool.map(partial(raise_mind, folder=args.dir), brains))
        list(pool.map(partial(practised_chooser, folder=args.dir), brains))
        there = dict(folder=args.dir, which="fresh" if args.fresh else "final" if args.final else "practice", days=args.days)
        run = partial(run_old, **there) if args.part == "old" else partial(run_job, **there, tasks=args.tasks, exams=args.exams)
        lives = OLD_LIVES if args.part == "old" else args.lives
        rows = list(pool.map(partial(_kept, run=run, keep=args.keep), [(s, life) for life in lives for s in seeds]))
    found = judge_old(rows, seeds) if args.part == "old" else judge(rows, seeds)
    (show_old if args.part == "old" else show)(found)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "fresh": args.fresh, "part": args.part, "days": args.days, "acts_a_day": ACTS, "tasks_per_kind": args.tasks,
                                        "summary": found, "per_seed": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
