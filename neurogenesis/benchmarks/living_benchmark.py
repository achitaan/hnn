"""
Living benchmark: does a brain that is left alone in a home get better at what it never practised there?

A brain that was brought up elsewhere moves into a `LivingHome`. It has never seen anything heated, cooled,
soaked or dropped, does not know the rooms, and nobody teaches it. After some days a copy of it, which
learns nothing, is given errands of all six kinds, with help (tools, notebook, person) and without.

  alone     chooses its own goals (`brain.living.Dweller`)
  random    has the same goals to choose from, and takes any
  list      nobody lets it choose: it is sent on the same 12 errands over and over
  acts      any act on anything in view, and half of the time that it holds something, drops it or carries it
            to any furniture and uses it there: no goals at all
  no_sleep  as `alone`, but it takes in each day once and does not go over anything at night
  no_person as `alone`, but nobody ever answers it
  lied_to   as `alone`, but a quarter of the answers are false

All of them have the same number of acts per day. Errands in the exam never ask for what was practised:
wishes for one quality alone are left out, and combinations that are asked for (two qualities, or a quality of a
certain thing) are neither in the list nor among the goals that the brain may set itself.

  taught    as `alone`, but it has learned at the workbench what events do before it moves in

`--part words`: the person has words of their own for three qualities, and answers "what do you want ?" with "something
<word> .". The exam is errands in such words, with nobody to ask. `wiped` has forgotten them, and `lied` heard answers
about them that were as often false as true.

`--part old` looks at forgetting: the tests each skill was built with (`mind.benchmark`), before and after living.

Two limits: `housekeeper` is the brain that did learn at the workbench what events do, moved in by a hand-written plan
(`help_benchmark`), and `plan` knows everything.

Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.benchmarks.living_benchmark --dir /tmp/brains
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.benchmarks.carry_over_benchmark import raise_mind
from neurogenesis.benchmarks.help_benchmark import housekeeper
from neurogenesis.brain.living import Bedtime, Dweller
from neurogenesis.mind.benchmark import JOINED, OWN_TEST, _made_up, get_mind, test_first_skills
from neurogenesis.shared.experience import Diary
from neurogenesis.shared.interfaces import Act
from neurogenesis.shared.scoring import paired
from neurogenesis.shared.words import Meanings
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.living_home import ACTIONS, KINDS, QUALITIES, KnowsAll, LivingHome

DAYS = (0, 2, 5, 10, 20)
ACTS = 200                  # a day
LIVES = ("alone", "random", "list", "acts", "no_sleep", "no_person", "lied_to", "taught")
OWN_LIVES = ("alone", "lied", "wiped")
OWN_WORDS = 3
TASKS = 12                  # of each kind in an exam
LISTED = 2                  # of each kind in the list
NO_HELP = dict(tools=False, person=False, notebook=False)


def wanted(home: LivingHome) -> Optional[FrozenSet[str]]:
    """What an errand asks for, if it asks for qualities."""
    goal = home.task.goal
    if goal is None:
        return None
    return frozenset(w for w in (goal.thing, goal.temperature, *goal.qualities) if w)


def errands(seed: int, start: int, n: int, without: Sequence[FrozenSet[str]] = ()) -> List[Tuple[str, int]]:
    """The first n errands of each kind from number `start` on that ask for more than one thing at once, and not for one in `without`."""
    home, out = LivingHome(seed), []
    for kind in KINDS:
        found, number = 0, start
        while found < n:
            home.begin(kind, number)
            asks = wanted(home)
            if asks is None or asks not in without and (len(asks) > 1 or home.task.goal.thing):
                out.append((kind, number))
                found += 1
            number += 1
    return out


class Aimless(Dweller):
    """Does any act to anything in view."""

    def live(self, days: int, acts: int = 200, errands: Any = None) -> None:
        for _ in range(days):
            self.days += 1
            self.home.new_day()
            self._wake()
            self.bedtime = self.acts + acts
            try:
                while True:
                    view = self.home.in_view()
                    pick = lambda: int(self.rng.choice(view)) if view else None
                    if self.held is not None and self.rng.random() < 0.5:
                        self._change(self.held, *self._doable()[self.rng.integers(len(self._doable()))])
                    else:
                        self._do(Act(str(self.rng.choice(ACTIONS)), pick(), pick()))
            except Bedtime:
                pass
            self.bedtime = None
            self.sleep()


def newcomer(seed: int, folder: Path, life: str, barred: Sequence[FrozenSet[str]]) -> Dweller:
    mind = get_mind(seed, JOINED, folder)
    if life != "taught":
        mind.model.consequences = None       # it has not seen anything happen to things yet
    mind.actor, mind.diary = None, Diary()
    home = LivingHome(seed)
    if life == "no_person":
        home = home.with_help(person=False)
    if life == "lied_to":
        home = home.with_help(wrong=0.25)
    who = (Aimless if life == "acts" else Dweller)(mind, home, seed=seed, barred=barred)
    who.chooses = who.any_of_a_sort if life == "random" else who.most_worth
    who.dreams = life != "no_sleep"
    return who


def exam(who: Any, tasks: Sequence[Tuple[str, int]], **help_: Any) -> Dict[str, Any]:
    who = copy.deepcopy(who)
    who.home = who.home.with_help(**{**dict(tools=True, person=True, notebook=True, wrong=0.0), **help_})
    who.learning = False
    marks: Dict[str, List[float]] = {kind: [] for kind in KINDS}
    acts = []
    for kind, number in tasks:
        who.home.begin(kind, number)
        who.do_task()
        marks[kind].append(float(bool(who.home.done)))
        acts.append(who.home.steps)
    out = {kind: float(np.mean(m)) for kind, m in marks.items() if m}
    return {**out, "mean": float(np.mean(list(out.values()))), "acts": float(np.mean(acts))}


def run_job(job: Tuple[int, str], folder: Path, days: Sequence[int], tasks: int) -> Dict[str, Any]:
    seed, life = job
    asked = errands(seed, 1000, tasks)
    home, barred = LivingHome(seed), []
    for kind, number in asked:
        home.begin(kind, number)
        barred.append(wanted(home))
    barred = [b for b in barred if b]
    out: Dict[str, Any] = {"seed": seed, "life": life, "exams": {}}
    if life in ("plan", "housekeeper"):
        for name, help_ in (("all", {}), ("none", NO_HELP)):
            if life == "housekeeper":
                out["exams"].setdefault("0", {})[name] = exam(housekeeper(seed, folder), asked, **help_)
            else:
                marks = {k: [] for k in KINDS}
                there = home.with_help(**help_)
                for kind, number in asked:
                    there.begin(kind, number)
                    marks[kind].append(KnowsAll(there, number).run())
                row = {k: float(np.mean(m)) for k, m in marks.items()}
                out["exams"].setdefault("0", {})[name] = {**row, "mean": float(np.mean(list(row.values())))}
        return out
    who = newcomer(seed, folder, life, barred)
    practised = errands(seed, 0, LISTED, barred)
    order = [practised[int(i)] for i in np.random.default_rng(seed + 241_000).permutation(len(practised))]
    given = (lambda n: order[n % len(order)]) if life == "list" else None
    for day in days:
        who.live(day - who.days, ACTS, given)
        found = {name: exam(who, asked, **help_) for name, help_ in (("all", {}), ("none", NO_HELP))}
        known = who.mind.model.consequences
        found["knows"] = {
            "episodes": len(who.mind.diary), "rooms": len({p for p, _ in who.doors}), "furniture": sorted(who.furniture.items()),
            "person": who.person, "names": sorted(who.taught), "answers": int(who.standards.circuit.times_used.sum()),
            "events": [] if known is None else [[n, d.reliable] for n, d in known.doings.items()],
            "aims": {s: sum(a.sort == s for _, a, _ in who.log) for s in ("go", "do", "make", "name")},
        }
        out["exams"][str(day)] = found
    return out


def judge(rows: Sequence[Dict[str, Any]], seeds: Sequence[int], days: Sequence[int]) -> Dict[str, Any]:
    at = {(r["seed"], r["life"]): r["exams"] for r in rows}
    score = lambda life, day, help_, what="mean": [at[s, life][str(day)][help_][what] for s in seeds]
    lives = [life for life in LIVES if (seeds[0], life) in at]
    out: Dict[str, Any] = {"by_day": {}, "last_day": {}, "differences": {}}
    for help_ in ("all", "none"):
        out["by_day"][help_] = {life: {str(d): float(np.mean(score(life, d, help_))) for d in days} for life in lives}
        out["last_day"][help_] = {life: {k: float(np.mean(score(life, days[-1], help_, k))) for k in (*KINDS, "mean")} for life in lives}
        for limit in ("housekeeper", "plan"):
            if (seeds[0], limit) in at:
                out["last_day"][help_][limit] = {k: float(np.mean(score(limit, 0, help_, k))) for k in (*KINDS, "mean")}
        if len(seeds) > 1 and "alone" in lives:
            over = lambda life: [np.mean([at[s, life][str(d)][help_]["mean"] for d in days[1:]]) for s in seeds]
            out["differences"][help_] = {
                "after living": paired(score("alone", days[-1], help_), score("alone", 0, help_))._asdict(),
                **{f"alone over {life}, last day": paired(score("alone", days[-1], help_), score(life, days[-1], help_))._asdict() for life in lives if life != "alone"},
                **{f"alone over {life}, all days": paired(over("alone"), over(life))._asdict() for life in lives if life != "alone"},
            }
    return out


def show(found: Dict[str, Any], days: Sequence[int]) -> None:
    for help_ in found["by_day"]:
        print(f"\nerrands done, %, help: {help_:6s}" + "".join(f"{'day ' + str(d):>8s}" for d in days))
        for life, row in found["by_day"][help_].items():
            print(f"  {life:28s}" + "".join(f"{100 * row[str(d)]:8.1f}" for d in days))
        print(f"  {'last day':28s}" + "".join(f"{k:>12s}" for k in (*KINDS, "mean")))
        for life, row in found["last_day"][help_].items():
            print(f"  {life:28s}" + "".join(f"{100 * row[k]:12.1f}" for k in (*KINDS, "mean")))
        for name, d in found["differences"].get(help_, {}).items():
            print(f"  {name}: {100 * d['mean']:+.1f} ({100 * d['low']:+.1f} to {100 * d['high']:+.1f})")


# -- Words of somebody's own ------------------------------------------------------------

class OwnWordsHome(LivingHome):
    """The person says `own[q]` for the quality q, and never q itself. Unless `honest`, answers about these words mean nothing."""
    own: Dict[str, str] = {}
    honest = True

    def _start(self, kind: Optional[str], rng: np.random.Generator) -> Any:
        sensed = super()._start(kind, rng)
        if self.task is not None:
            self.task = replace(self.task, words=" ".join(self.own.get(w, w) for w in self.task.words.split()))
        return sensed

    def _answer(self, said: str, about: Optional[int]) -> str:
        if said == "what do you want" and self.task is None and self.own:
            return f"something {self.rng.choice(sorted(self.own.values()))} ."
        *start, word = said.split()
        meant = {w: q for q, w in self.own.items()}
        if word in self.own:
            return "i do not know ."
        if word in meant:
            if not self.honest:
                return str(self.rng.choice(["yes .", "no ."]))
            said = " ".join([*start, meant[word]])
        return super()._answer(said, about)


def words_of_their_own(seed: int) -> Dict[str, str]:
    rng = np.random.default_rng(seed + 242_000)
    return {str(q): _made_up(rng) for q in rng.choice(sorted(QUALITIES), OWN_WORDS, replace=False)}


def run_words(job: Tuple[int, str], folder: Path, days: Sequence[int], tasks: int) -> Dict[str, Any]:
    """Errands in the person's own words, with nobody to ask during the exam."""
    seed, life = job
    home = OwnWordsHome(seed)
    home.own, home.honest = words_of_their_own(seed), life != "lied"
    who = Dweller(newcomer(seed, folder, "taught", ()).mind, home, Meanings(), seed)
    asked, there = [], home.with_help()
    for kind in ("fetch", "change"):
        number, found = 1000, 0
        while found < tasks:
            there.begin(kind, number)
            if set(home.own.values()) & set(there.task.words.split()):
                asked.append((kind, number))
                found += 1
            number += 1
    meant = {w: q for q, w in home.own.items()}
    out: Dict[str, Any] = {"seed": seed, "life": life, "meant": meant, "exams": {}}
    for day in days:
        who.live(day - who.days, ACTS)
        taking = copy.deepcopy(who)
        if life == "wiped":
            taking.means, taking.wondering = {}, {}
        found = exam(taking, asked, person=False)
        out["exams"][str(day)] = {
            "errands": found["mean"], "words": float(np.mean([taking.means.get(w) == q for w, q in meant.items()])),
            "means": dict(taking.means), "answers so far": {w: len(a) for w, a in who.wondering.items()}}
    return out


def judge_words(rows: Sequence[Dict[str, Any]], seeds: Sequence[int], days: Sequence[int]) -> Dict[str, Any]:
    at = {(r["seed"], r["life"]): r["exams"] for r in rows}
    lives = [life for life in OWN_LIVES if (seeds[0], life) in at]
    score = lambda life, day, what="errands": [at[s, life][str(day)][what] for s in seeds]
    out: Dict[str, Any] = {what: {life: {str(d): float(np.mean(score(life, d, what))) for d in days} for life in lives} for what in ("words", "errands")}
    if len(seeds) > 1 and "alone" in lives:
        out["differences"] = {
            "after living": paired(score("alone", days[-1]), score("alone", days[0]))._asdict(),
            **{f"over {life}": paired(score("alone", days[-1]), score(life, days[-1]))._asdict() for life in lives if life != "alone"}}
    return out


def show_words(found: Dict[str, Any], days: Sequence[int]) -> None:
    for what in ("words", "errands"):
        print(f"{what + ' right, %':20s}" + "".join(f"{'day ' + str(d):>8s}" for d in days))
        for life, row in found[what].items():
            print(f"  {life:18s}" + "".join(f"{100 * row[str(d)]:8.1f}" for d in days))
    for name, d in found.get("differences", {}).items():
        print(f"  {name}: {100 * d['mean']:+.1f} ({100 * d['low']:+.1f} to {100 * d['high']:+.1f})")


# -- What it could do before ---------------------------------------------------------------

def run_old(job: Tuple[int, str], folder: Path, days: Sequence[int], tasks: int) -> Dict[str, Any]:
    """The tests of all older skills on the same questions: as it was brought up, or after the last of the days."""
    seed, when = job
    actor = get_mind(seed, JOINED, folder).actor
    who = newcomer(seed, folder, "taught", ())
    if when == "after":
        who.live(days[-1], ACTS)
    mind = who.mind
    actor.model, mind.actor = mind.model, actor
    out: Dict[str, float] = {}
    for part in (test_first_skills(mind.model, seed), *(test(mind, seed, False) for test in OWN_TEST.values())):
        for section, marks in part.items():
            out.update({f"{section}: {k}": float(v) for k, v in marks.items() if isinstance(v, (int, float))})
    return {"seed": seed, "life": when, "scores": out}


def judge_old(rows: Sequence[Dict[str, Any]], seeds: Sequence[int], days: Sequence[int]) -> Dict[str, Any]:
    at = {(r["seed"], r["life"]): r["scores"] for r in rows}
    out: Dict[str, Any] = {}
    for what in at[seeds[0], "before"]:
        before, after = ([at[s, when][what] for s in seeds] for when in ("before", "after"))
        out[what] = {"before": float(np.mean(before)), "after": float(np.mean(after))}
        if len(seeds) > 1:
            out[what]["difference"] = paired(after, before)._asdict()
    return out


def show_old(found: Dict[str, Any], days: Sequence[int]) -> None:
    for what, row in found.items():
        d = row.get("difference")
        print(f"{what:44s}{row['before']:8.3f}{row['after']:8.3f}" + (f"   {d['mean']:+.3f} ({d['low']:+.3f} to {d['high']:+.3f})" if d else ""))


PARTS = {
    "errands": (run_job, judge, show, (*LIVES, "housekeeper", "plan")),
    "words": (run_words, judge_words, show_words, OWN_LIVES),
    "old": (run_old, judge_old, show_old, ("before", "after")),
}


def _kept(job: Tuple[int, str], run: Any, keep: Optional[Path], part: str) -> Dict[str, Any]:
    path = keep / f"{part}-{job[1]}-{job[0]}.json" if keep is not None else None
    if path is not None and path.exists():
        return json.loads(path.read_text())
    row = run(job)
    if path is not None:
        keep.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row))
    return row


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--part", choices=tuple(PARTS), default="errands")
    ap.add_argument("--lives", nargs="+", help="only these")
    ap.add_argument("--days", nargs="+", type=int, default=list(DAYS))
    ap.add_argument("--tasks", type=int, default=TASKS, help="of each kind")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--keep", type=Path, help="folder for what each life gave, so that a run that was stopped can go on")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    run, weigh, tell, lives = PARTS[args.part]
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        list(pool.map(partial(raise_mind, folder=args.dir), seeds))
        jobs = [(s, life) for life in args.lives or lives for s in seeds]
        rows = list(pool.map(partial(_kept, run=partial(run, folder=args.dir, days=args.days, tasks=args.tasks), keep=args.keep, part=args.part), jobs))
    found = weigh(rows, seeds, args.days)
    tell(found, args.days)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "part": args.part, "days": args.days, "acts_a_day": ACTS,
                                        "tasks_per_kind": args.tasks, "summary": found, "per_seed": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
