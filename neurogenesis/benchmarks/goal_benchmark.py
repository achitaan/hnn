"""
The score nearest to the goal: how much better does one brain with every skill do with help around it, and does
living alone raise that?

A brain that has learned everything `mind.learn_skills` teaches moves into a home where it has never been, and is
left alone there for some days. Before and after that it is sent on errands that it never practised. A copy of it
does each exam, so an exam teaches nothing about the home; only how far a help can be trusted still changes within one.

Players, all with the same brain:

  chooses      (`brain.living.Resident`) for things compared and names never heard, the circuit that learned to choose
               help decides what to go by. It practised that on errands in another home, and remembers nothing else of it
  unpractised  the same as `chooses`, but that circuit never practised, and learns nothing in the exam
  by_rules     (`Dweller`) without that circuit
  moved_in     `ChoosingHousekeeper`: did not live there alone but was moved in by a hand-written plan, with everything at hand
  housekeeper  the same without that circuit: the player of `help_benchmark`
  plan         knows everything; written by hand

The first three share one life, so they differ only in how errands are done. Help:

  all, none, no_tools, no_person       what there is
  broken_tools, wrong_person           dials that show anything at all; a quarter of the answers false

HOMES and ERRANDS_FROM set homes and errands apart from all earlier benchmarks. Errands never ask for one quality alone,
and what they ask for is never among the goals that the brain may set itself (`living_benchmark.errands`).

`--part old` looks at forgetting: the tests that each older skill was built with, before and after living alone.

Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.benchmarks.goal_benchmark --dir /tmp/brains --keep /tmp/goal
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
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.benchmarks.carry_over_benchmark import raise_mind
from neurogenesis.benchmarks.choosing_player import PRACTICE, ChoosingHousekeeper
from neurogenesis.benchmarks.home_player import Housekeeper
from neurogenesis.benchmarks.living_benchmark import ACTS, errands, judge_old, show_old, wanted
from neurogenesis.brain.choosing import Chooser
from neurogenesis.brain.living import Dweller, Resident
from neurogenesis.mind.benchmark import JOINED, OWN_TEST, get_mind, test_first_skills
from neurogenesis.mind.mind import Mind
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.living_home import HOME_TOOLS, KINDS, KnowsAll, LivingHome
from neurogenesis.world.workbench import Workbench

HOMES = 50_000               # the home of a brain is that of its seed and this; earlier benchmarks took the seed itself
PRACTICE_HOMES = 60_000      # where it learned to choose
ERRANDS_FROM = 20_000
TASKS = 12                   # of each kind
DAYS = (0, 20)
HELP: Dict[str, Dict[str, Any]] = {
    "all": {}, "none": dict(tools=False, person=False, notebook=False), "no_tools": dict(tools=False), "no_person": dict(person=False),
    "broken_tools": dict(broken=HOME_TOOLS), "wrong_person": dict(wrong=0.25),
}
LIVING = ("chooses", "unpractised", "by_rules")
MOVED_IN = ("moved_in", "housekeeper")
PLAYERS = (*LIVING, *MOVED_IN, "plan")


def strange_home(seed: int, of: int = HOMES) -> LivingHome:
    """A home that this brain has never seen. Its tools are of the make that the brain knows from its workbench: how a dial
    runs, even which way, differs from one `Workbench` to another."""
    home = LivingHome(of + seed)
    home.dials = Workbench(seed).dials
    return home


def practised_chooser(seed: int, folder: Path) -> Path:
    """What the brain learned about choosing help, from errands in another home. Kept in a file."""
    path = folder / "goal-choosing" / f"{seed}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        player = ChoosingHousekeeper(get_mind(seed, JOINED, folder), strange_home(seed, PRACTICE_HOMES), Chooser(seed))
        player.move_in()
        player.practise(PRACTICE)
        player.chooser.save(path)
    return path


def exam(who: Any, tasks: Sequence[Tuple[str, int]], help_: str) -> Dict[str, float]:
    """`who` is changed by it; give it a copy."""
    who.home = who.home.with_help(**HELP[help_])
    who.learning = False
    marks: Dict[str, List[float]] = {kind: [] for kind in KINDS}
    acts = []
    for kind, number in tasks:
        who.home.begin(kind, number)
        who.do_task()
        marks[kind].append(float(bool(who.home.done)))       # the home says whether it was right, not the player
        acts.append(who.home.steps)
    chooser = getattr(who, "chooser", None)
    if chooser is not None and (chooser.ties or not chooser.values.net.verify_dales_law()):
        raise AssertionError("simultaneous spikes, or Dale's law is broken")
    gc.collect()                # a brain refers to itself in many places, and is large
    out = {kind: float(np.mean(m)) for kind, m in marks.items() if m}
    return {**out, "mean": float(np.mean(list(out.values()))), "acts": float(np.mean(acts))}


def as_player(lived: Resident, name: str) -> Any:
    """The same brain after the same life, doing errands in another way."""
    who = copy.deepcopy(lived)
    if name == "by_rules":
        del who.chooser
        who.__class__, who.insists = Dweller, False
    elif name == "unpractised":
        who.chooser = who.mind.chooser = Chooser(who.chooser.seed)
        who.chooser.learns = False
    return who


def asked_there(seed: int, tasks: int = TASKS, start: int = ERRANDS_FROM) -> Tuple[List[Tuple[str, int]], List[FrozenSet[str]]]:
    """The errands of the exam, and what no goal of its own may be about."""
    home, asked = strange_home(seed), errands(HOMES + seed, start, tasks)
    barred = []
    for kind, number in asked:
        home.begin(kind, number)
        barred.append(wanted(home))
    return asked, [b for b in barred if b]


def settle(seed: int, folder: Path, barred: Sequence[FrozenSet[str]], home: Optional[LivingHome] = None) -> Resident:
    """The brain with every skill, on its first day in a strange home."""
    mind: Mind = get_mind(seed, JOINED, folder)
    mind.chooser = Chooser.load(practised_chooser(seed, folder))
    return Resident(mind, home if home is not None else strange_home(seed), seed=seed, barred=barred)


def run_job(job: Tuple[int, str], folder: Path, days: Sequence[int], tasks: int, helps: Sequence[str], players: Sequence[str]) -> Dict[str, Any]:
    """`job`: a seed, and either "lives" for all players that share one life, or one of the others."""
    seed, what = job
    asked, barred = asked_there(seed, tasks)
    exams: Dict[str, Any] = {}
    out = {"seed": seed, "what": what, "exams": exams}
    if what == "plan":
        for help_ in ("all", "none"):
            home = strange_home(seed).with_help(**HELP[help_])
            marks: Dict[str, List[bool]] = {k: [] for k in KINDS}
            for kind, number in asked:
                home.begin(kind, number)
                marks[kind].append(KnowsAll(home, number).run())
            row = {k: float(np.mean(m)) for k, m in marks.items()}
            exams.setdefault(what, {}).setdefault("0", {})[help_] = {**row, "mean": float(np.mean(list(row.values())))}
        return out
    if what in MOVED_IN:
        mind, home = get_mind(seed, JOINED, folder), strange_home(seed)
        who = Housekeeper(mind, home) if what == "housekeeper" else ChoosingHousekeeper(mind, home, Chooser.load(practised_chooser(seed, folder)))
        who.move_in()
        exams[what] = {"0": {h: exam(copy.deepcopy(who), asked, h) for h in helps}}
        return out
    lived = settle(seed, folder, barred)
    for day in days:
        lived.live(day - lived.days, ACTS)
        for name in (p for p in LIVING if p in players):
            exams.setdefault(name, {})[str(day)] = {h: exam(as_player(lived, name), asked, h) for h in helps}
        known = lived.mind.model.consequences
        out.setdefault("knows", {})[str(day)] = {
            "rooms": len({p for p, _ in lived.doors}), "furniture": sorted(lived.furniture.items()), "person": lived.person,
            "names": sorted(lived.taught), "events": [[n, d.using, d.reliable] for n, d in known.doings.items() if n not in lived.elsewhere],
        }
    return out


def run_old(job: Tuple[int, str], folder: Path, days: Sequence[int]) -> Dict[str, Any]:
    """The tests that each older skill was built with, before it lives alone or after the last of the days."""
    seed, when = job
    lived = settle(seed, folder, ())
    if when == "after":
        lived.live(days[-1], ACTS)
    out: Dict[str, float] = {}
    for part in (test_first_skills(lived.model, seed), *(test(lived.mind, seed, False) for test in OWN_TEST.values())):
        for section, marks in part.items():
            out.update({f"{section}: {k}": float(v) for k, v in marks.items() if isinstance(v, (int, float))})
    return {"seed": seed, "life": when, "scores": out}


# -- Adding it up ----------------------------------------------------------------------

def judge(rows: Sequence[Dict[str, Any]], seeds: Sequence[int], days: Sequence[int]) -> Dict[str, Any]:
    at = {(r["seed"], player): exams for r in rows for player, exams in r["exams"].items()}
    last = str(days[-1])

    def score(player: str, help_: str, day: Optional[str] = None, what: str = "mean") -> List[float]:
        there = [at[s, player] for s in seeds]
        return [e[day or list(e)[-1]][help_][what] for e in there]

    players = [p for p in PLAYERS if (seeds[0], p) in at]
    out: Dict[str, Any] = {"done": {}, "differences": {}}
    for p in players:
        for day, exams in at[seeds[0], p].items():
            for h in exams:
                out["done"][f"{p}, day {day}, {h}" if p in LIVING else f"{p}, {h}"] = {
                    k: float(np.mean(score(p, h, day, k))) for k in exams[h]}
    if len(seeds) < 2:
        return out
    diff = out["differences"]

    def against(name: str, a: Tuple[Any, ...], b: Tuple[Any, ...]) -> None:
        try:
            diff[name] = paired(score(*a), score(*b))._asdict()
        except KeyError:
            pass                  # one of them was not asked for

    for p in (p for p in players if p in LIVING):
        for day in map(str, days):
            against(f"{p}: help score, day {day}", (p, "all", day), (p, "none", day))
        for h in ("all", "none"):
            against(f"{p}: after living, {h}", (p, h, last), (p, h, "0"))
        try:
            rise = [[a - n for a, n in zip(score(p, "all", d), score(p, "none", d))] for d in (last, "0")]
            diff[f"{p}: what living adds to the help score"] = paired(*rise)._asdict()
        except KeyError:
            pass
        against(f"{p}: broken tools against none", (p, "broken_tools", last), (p, "no_tools", last))
        against(f"{p}: wrong person against none", (p, "wrong_person", last), (p, "no_person", last))
    for other in players:
        if other not in ("chooses", "plan") and "chooses" in players:
            for h in HELP:
                against(f"chooses over {other}, {h}", ("chooses", h, last), (other, h, last if other in LIVING else None))
    for p in MOVED_IN:
        if p in players:
            against(f"{p}: help score", (p, "all"), (p, "none"))
    return out


def show(found: Dict[str, Any]) -> None:
    print(f"{'errands done, %':44s}" + "".join(f"{k:>12s}" for k in (*KINDS, "mean", "acts")))
    for name, row in found["done"].items():
        print(f"{name:44s}" + "".join(f"{row[k] * (1 if k == 'acts' else 100):12.1f}" for k in (*KINDS, "mean", "acts") if k in row))
    for name, d in found["differences"].items():
        print(f"  {name}: {100 * d['mean']:+.1f} ({100 * d['low']:+.1f} to {100 * d['high']:+.1f})")


def _kept(job: Tuple[int, str], run: Any, keep: Optional[Path]) -> Dict[str, Any]:
    path = keep / f"{job[1]}-{job[0]}.json" if keep is not None else None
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
    ap.add_argument("--part", choices=("errands", "old"), default="errands", help="old: what happens to all older skills")
    ap.add_argument("--players", nargs="+", choices=PLAYERS, default=PLAYERS)
    ap.add_argument("--helps", nargs="+", choices=tuple(HELP), default=tuple(HELP))
    ap.add_argument("--days", nargs="+", type=int, default=list(DAYS))
    ap.add_argument("--tasks", type=int, default=TASKS, help="of each kind")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--keep", type=Path, help="folder for what each job gave, so that a run that was stopped can go on")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    jobs = [(s, "lives") for s in seeds] if set(LIVING) & set(args.players) else []
    jobs += [(s, p) for p in (*MOVED_IN, "plan") if p in args.players for s in seeds]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        list(pool.map(partial(raise_mind, folder=args.dir), seeds))
        list(pool.map(partial(practised_chooser, folder=args.dir), seeds))
        if args.part == "old":
            jobs = [(s, when) for when in ("before", "after") for s in seeds]
            run = partial(run_old, folder=args.dir, days=args.days)
        else:
            run = partial(run_job, folder=args.dir, days=args.days, tasks=args.tasks, helps=args.helps, players=args.players)
        rows = list(pool.map(partial(_kept, run=run, keep=args.keep), jobs))
    found = judge(rows, seeds, args.days) if args.part == "errands" else judge_old(rows, seeds, args.days)
    show(found) if args.part == "errands" else show_old(found, args.days)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "part": args.part, "days": args.days, "acts_a_day": ACTS, "tasks_per_kind": args.tasks,
                                        "practice": PRACTICE, "summary": found, "per_seed": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
