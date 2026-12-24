"""
Planning benchmark: does the first plan work, and does the brain say so when there is none?

The brain has played with 12 of the 24 everyday things and makes plans for the others (see
`reasoning_benchmark`), in four lives with other things played with each time. Two ways to plan, with
the same knowledge of what events do:

  one forecast   the shortest plan that a single forecast says will work (the way until now)
  many times     `brain.planning`: every plan is lived through 16 times, a little differently each time

  asked   "how do i make the pillow hard ?" about a thing it imagines; how_2 needs two events; "why"
  felt    the plan for a real thing that it feels, carried out without feeling in between: goals that need
          one event or two, and "no way", the share of unreachable goals for which it says it knows none
  trust   how many of the plans of `felt` work, by how much the brain trusts them
  trying  two-step goals reached when it feels the thing after each event, learns and plans again
  later   what it then foresees for things, "i heat the bread . is it dry ?", having learned while trying

Seeds follow `fair_benchmark`. Raised brains are kept in --brains-dir and used again.

    python3 -m neurogenesis.benchmarks.planning_benchmark --brains-dir /tmp/brains      # about 5 min on 4 cores
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.benchmarks.acting_benchmark import get_brain
from neurogenesis.brain.consequences import State
from neurogenesis.brain.planning import Plan, Planner
from neurogenesis.shared.experience import Moment
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer import reasoning
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS, summarize
from neurogenesis.transformer.reasoning import certainty, plans_for, play_with_things, profile_of, things_played_with
from neurogenesis.transformer.reasoning_benchmark import QUALITIES, ask, build_questions, has, real_state
from neurogenesis.transformer.trying import try_until
from neurogenesis.transformer.trying_benchmark import BUDGET, LIVES, WITHIN, RealThing, two_step_goals
from neurogenesis.world.events import EVENTS, happen_in_turn
from neurogenesis.world.sensory_world import CORE_CONCEPTS


class OneForecast(Planner):
    """The shortest plan that seems to work if all goes just as foreseen, and of those the best fitting one."""

    def rank(self, now: Moment, fits: Callable[[Moment], float], max_steps: int = 2) -> List[Plan]:
        reached = [((), now)]
        for _ in range(max_steps):
            reached = [((*done, step), self.outcomes.foresee(m, *step)[0]) for done, m in reached for step in self.steps]
            plans = [Plan(done, 1.0, float(fits(m))) for done, m in reached]
            best = max(plans, key=lambda p: p.margin)
            if best.margin > 0:
                return [best]
        return []


WAYS = {"one forecast": OneForecast, "many times": Planner}
TRUST = (0.0, 0.5, 0.9, 1.01)


def goals_for(concepts: List[str]) -> Dict[str, List[Tuple[str, str]]]:
    """Qualities that the things lack, by how many events it takes to bring them about."""
    out: Dict[str, List[Tuple[str, str]]] = {"one event": [], "two events": two_step_goals(concepts), "no way": []}
    for c in concepts:
        for q in QUALITIES:
            if has(real_state(c), q) is not False:
                continue
            ends = {n: [has(happen_in_turn(real_state(c), p), q) for p in itertools.product(EVENTS, repeat=n)] for n in (1, 2)}
            if any(ends[1]):
                out["one event"].append((c, q))
            elif all(e is False for e in (*ends[1], *ends[2])):
                out["no way"].append((c, q))
    return out


def live(model: Any, seed: int) -> Dict[str, Any]:
    play_with_things(model, seed)
    others = [c for c in CORE_CONCEPTS if c not in things_played_with(seed)]
    questions = [q for q in build_questions(others, seed) if q.kind in ("how_1", "how_2", "why")]
    foresight = [q for q in build_questions(others, seed, per_kind=80) if q.kind in ("if_1", "if_2")]
    goals, learned = goals_for(others), model.consequences
    seen: Dict[Tuple[bytes, str], State] = {}
    calm = copy.deepcopy(learned)      # the same forecasts, remembered, since nothing is learned while asking

    def foresee(state: State, event: str) -> State:
        key = (b"".join(state[k].tobytes() for k in sorted(state)), event)
        if key not in seen:
            seen[key] = learned.foresee(state, event)
        return seen[key]
    calm.foresee = foresee
    out: Dict[str, Any] = {}
    try:
        for name, way in WAYS.items():
            reasoning.Planner = way
            model.consequences = calm
            out[f"{name}, asked"] = ask(model, questions)
            felt = out[f"{name}, felt"] = {}
            trusted: List[Tuple[float, bool]] = []
            for kind, wanted in goals.items():
                marks = []
                for concept, quality in wanted:
                    thing = RealThing(concept, seed)
                    plans = plans_for(calm, thing.fresh(), lambda s: certainty(profile_of(model, s), quality))
                    for event in plans[0].names if plans else ():
                        thing.do(event)
                    works = has(thing.state, quality) is True
                    marks.append(not plans if kind == "no way" else works)
                    if plans:
                        trusted.append((plans[0].trust, works))
                if marks:
                    felt[kind] = float(np.mean(marks))
            if way is Planner:
                out[f"{name}, trust"] = {
                    f"{a:.1f} to {min(b, 1.0):.1f}": float(np.mean(some)) for a, b in zip(TRUST, TRUST[1:])
                    if (some := [works for trust, works in trusted if a <= trust < b])}
            model.consequences, took = copy.deepcopy(learned), []
            for i, (concept, quality) in enumerate(goals["two events"]):
                thing = RealThing(concept, seed * 1000 + i)
                res = try_until(model, thing, quality, BUDGET, seed=seed * 1000 + i)
                took.append(res.tried if res.reached and has(thing.state, quality) else BUDGET + 1)
            out[f"{name}, trying"] = {f"within_{n}": float(np.mean([t <= n for t in took])) for n in WITHIN}
            out[f"{name}, later"] = ask(model, foresight)
    finally:
        reasoning.Planner, model.consequences = Planner, learned
    return out


def run_job(job: Tuple[int, int], folder: Optional[Path]) -> Dict[str, Any]:
    seed, life = job
    return live(get_brain(seed, folder), 100 * seed + life)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--brains-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        list(pool.map(partial(_raise, folder=args.brains_dir), seeds))
        jobs = [(s, i) for s in seeds for i in range(LIVES)]
        lives = list(pool.map(partial(run_job, folder=args.brains_dir), jobs))
    rows = []
    for k, seed in enumerate(seeds):
        own = lives[k * LIVES:(k + 1) * LIVES]
        rows.append({"seed": seed, **{part: {m: float(np.mean([x[part][m] for x in own if m in x[part]]))
                                             for m in {m: 0 for x in own for m in x[part]}} for part in own[0]}})
    summary = summarize(rows)
    gains = {}
    for part in ("asked", "felt", "trying", "later"):
        for m in summary[f"many times, {part}"]:
            new, old = ([r[f"{way}, {part}"][m] for r in rows] for way in ("many times", "one forecast"))
            gains[f"{part} {m}"] = paired(new, old)._asdict()
    for section, metrics in summary.items():
        print(f"{section:22s}" + "  ".join(f"{m} {100*v['mean']:.1f}±{100*v['std']:.1f}" for m, v in metrics.items()))
    print("many times against one forecast, points with their 95% interval:")
    for m, g in gains.items():
        print(f"  {m:18s}{100*g['mean']:+6.1f}  ({100*g['low']:+.1f} to {100*g['high']:+.1f})")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "gains": gains, "per_seed": rows}, indent=2))
    return 0


def _raise(seed: int, folder: Path) -> None:
    get_brain(seed, folder)


if __name__ == "__main__":
    raise SystemExit(main())
