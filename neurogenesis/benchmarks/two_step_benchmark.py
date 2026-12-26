"""
Errands that need two changes, one after the other ("bring me something hard and wet ."), many of them per brain.

`goal_benchmark` asks each brain for 12, too few to tell one way of doing them from another. Here the brain with every
skill lives alone for 20 days in a home that no other benchmark uses, and is then sent on 40 of them, on 20 that
need one change, and on a few of every other kind, to see whether anything is lost. A copy of it does each exam.

  all, none        with all help and without any
  wrong_person     a quarter of the person's answers are false

What the brain knows by then of what comes of doings is marked too: `foreseen` is how often nothing turns out clearly
unlike what it expects, for everyday things as they are (1) and after one other event (2), by its doings at home and by
the words "heat", "cool", "soak" and "drop".

To compare two versions of the code, run this file in both checkouts with --keep, and give the folder of the
older one as --against. Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.benchmarks.two_step_benchmark --dir /tmp/brains --keep /tmp/two_step
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from neurogenesis.benchmarks.goal_benchmark import _kept, as_player, exam, settle, strange_home
from neurogenesis.benchmarks.living_benchmark import ACTS, errands, wanted
from neurogenesis.brain.living import Resident
from neurogenesis.shared.experience import join
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.events import EVENTS, happen
from neurogenesis.world.living_home import DOES, KINDS, LOOSE_THINGS, _usual, hurts

HOMES = 80_000
ERRANDS_FROM = 30_000
TASKS = {"two_changes": 40, "change": 20}
OTHERS = 8                      # of every other kind
DAYS = 20
HELPS = ("all", "none", "wrong_person")
UNLIKE = 0.25


def foreseen(who: Resident) -> Dict[str, float]:
    known = who.mind.model.consequences
    once = [s for c in LOOSE_THINGS if not hurts(s := _usual(c))]
    twice = [after for s in once for e in EVENTS if not hurts(after := happen(s, e))]
    found: Dict[str, List[float]] = {}
    for name in known.events:
        step = known.step(name)
        if name in EVENTS:
            sort, really = "words", name
        elif name in who.elsewhere:
            continue
        else:
            sort = "doings"
            really = "drop" if step.action == "drop" else None if step.using is None else DOES.get(who.home.things[int(step.using.split()[1])].kind)
        if really is not None:
            for n, states in ((1, once), (2, twice)):
                miss = [np.abs(join(happen(s, really)) - join(known.foresee(s, name))).max() for s in states]
                found.setdefault(f"{sort} {n}", []).append(float(np.mean(np.array(miss) < UNLIKE)))
    return {k: float(np.mean(v)) for k, v in found.items()}


def run_job(job: Sequence[Any], folder: Path, days: int, helps: Sequence[str]) -> Dict[str, Any]:
    seed = job[0]
    home, asked, barred = strange_home(seed, HOMES), [], []
    for kind in KINDS:
        n = TASKS.get(kind, OTHERS)
        asked += [task for task in errands(HOMES + seed, ERRANDS_FROM, n) if task[0] == kind]
    for kind, number in asked:
        home.begin(kind, number)
        barred.append(wanted(home))
    lived = settle(seed, folder, [b for b in barred if b], strange_home(seed, HOMES))
    lived.live(days, ACTS)
    return {"seed": seed, "foreseen": foreseen(lived), "exams": {h: exam(as_player(lived, "chooses"), asked, h) for h in helps}}


def judge(rows: Sequence[Dict[str, Any]], older: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    def scores(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[int, float]]:
        out: Dict[str, Dict[int, float]] = {}
        for r in rows:
            for group, marks in {**r["exams"], "foreseen": r["foreseen"]}.items():
                for k, v in marks.items():
                    out.setdefault(f"{group}: {k}", {})[r["seed"]] = v
        return out

    now, then = scores(rows), scores(older)
    found = {}
    for name, by_seed in now.items():
        found[name] = {"mean": float(np.mean(list(by_seed.values())))}
        both = sorted(set(by_seed) & set(then.get(name, ())))
        if len(both) > 1:
            before = [then[name][s] for s in both]
            found[name].update(before=float(np.mean(before)), difference=paired([by_seed[s] for s in both], before)._asdict())
    return found


def show(found: Dict[str, Any]) -> None:
    for name, row in found.items():
        times = 1 if name.endswith("acts") else 100
        line = f"{name:32s}{times * row['mean']:8.1f}"
        if d := row.get("difference"):
            line += f"   before {times * row['before']:6.1f}   {times * d['mean']:+.1f} ({times * d['low']:+.1f} to {times * d['high']:+.1f})"
        print(line)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--helps", nargs="+", choices=HELPS, default=HELPS)
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised brains and practised choosers are kept")
    ap.add_argument("--keep", type=Path, help="folder for what each brain gave, so that a run that was stopped can go on")
    ap.add_argument("--against", type=Path, help="such a folder, from an older version of the code")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    run = partial(run_job, folder=args.dir, days=args.days, helps=args.helps)
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(partial(_kept, run=run, keep=args.keep), [(s, "two_step") for s in seeds]))
    older = [json.loads(p.read_text()) for s in seeds if (p := args.against / f"two_step-{s}.json").exists()] if args.against else []
    found = judge(rows, older)
    show(found)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "days": args.days, "acts_a_day": ACTS, "tasks": {**dict.fromkeys(KINDS, OTHERS), **TASKS},
                                        "summary": found, "per_seed": rows, "per_seed_before": older}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
