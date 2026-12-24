"""
Acting benchmark: can the brain reach goals in several steps, also goals it never practised?

A brain that knows its everyday objects moves into a home it does not know (`HomeWorld`). It plays
there without any goal, then practises half of the goals, 24 days in all. After that it stops
learning, and every goal is tried on new days, with the objects lying elsewhere.

  brain           plays, learns what its actions do, and imagines ways to the goal
  only_lived      the same brain, but it can only retrace steps that it has really taken
  random_play     like `brain`, but its play is random instead of curious
  random_actions  any action, on anything in view
  written_plan    a plan written by hand, which is given the floor plan and knows what every action
                  does; it uses the brain's own eyes and memories to choose a thing

All get the same days and 40 actions per goal. Seeds follow `fair_benchmark`: tune on DEV_SEEDS,
report on FINAL_SEEDS. Each seed is another home and another brain, raised from scratch.

    python3 -m neurogenesis.benchmarks.acting_benchmark --brains-dir /tmp/brains
    python3 -m neurogenesis.benchmarks.acting_benchmark --final --out results/x.json
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.acting import Actor
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.home_world import ACTIONS, COIN, Goal, HomeWorld, split_goals
from neurogenesis.world.room_world import RoomWorld

BUDGET = 40
PLAY = 800
PRACTICE_DAYS = 24
PLAY_CURVE: Tuple[int, ...] = (0, 100, 200, 400, 1600)
Policy = Callable[[HomeWorld, Goal], Optional[int]]


def get_brain(seed: int, folder: Optional[Path]) -> SpikingCorticalTransformer:
    """Raise the brain of `gpt-train --everything` for this seed, or load it if it is in `folder`."""
    from neurogenesis.transformer.whole_brain_benchmark import raise_brain

    path = folder / f"{seed}.npz" if folder else None
    if path is not None and path.exists():
        return SpikingCorticalTransformer.load_checkpoint(path)
    model = raise_brain("together", seed)
    if path is not None:
        folder.mkdir(parents=True, exist_ok=True)
        model.save_checkpoint(path)
    return model


def random_actions(rng: np.random.Generator, budget: int = BUDGET) -> Policy:
    def run(world: HomeWorld, goal: Goal) -> Optional[int]:
        for step in range(1, budget + 1):
            view = world.in_view()
            thing = view[rng.integers(len(view))] if view else None
            if world.act(str(rng.choice(ACTIONS)), thing).satisfied:
                return step
        return None
    return run


def written_plan(model: SpikingCorticalTransformer, layout: Optional[HomeWorld] = None, budget: int = BUDGET) -> Policy:
    """
    Walk round the rooms and open every cupboard until something suitable turns up, fetch it, take
    it to the stove or freezer if its temperature is wrong, and try it. If that disappoints, go on.
    A locked cupboard waits until everything else has been searched; then the coin is fetched.
    `layout` is the home as the author of the plan knew it, if that differs from how it is.
    """
    def run(world: HomeWorld, goal: Goal) -> Optional[int]:
        eyes = Actor(model, world)      # only to see, recall and feel; it never decides here
        known_home = layout or world
        unfit: set = set()
        useless = 0

        def unlock() -> Optional[Tuple[str, Any]]:
            locked = [p for p, lid in eyes.lids.items() if lid == "locked"]
            coin = next((t for t, r in eyes.things.items() if r.word == COIN and not (t in unfit and t != world.held)), None)
            if not locked or coin is None:
                return None
            if world.held == coin:
                way = min((world.route(world.place, p) for p in locked), key=len)
                return (way or ["open"])[0], coin
            if world.held is not None:
                return "drop", world.held
            return (world.route(world.place, eyes.things[coin].where) or ["grab"])[0], coin

        def next_action() -> Tuple[str, Any]:
            held = world.held
            known = {t: eyes.promise(r, goal) for t, r in eyes.things.items() if t not in unfit and not r.harm}
            best = max(known, key=known.get, default=None)
            good = best is not None and known[best] >= Actor.GOOD_ENOUGH
            if held is not None and held not in unfit and known.get(held, 0) >= Actor.GOOD_ENOUGH:
                if not Actor.right_warmth(goal, eyes.things[held].warmth):
                    hot = goal.temperature == "hot" or goal.avoid == "cold"
                    room = known_home.stove if hot else known_home.freezer
                    return (world.route(world.place, room) or ["use"])[0], held
                if goal.sense == "touch":
                    unfit.add(held)     # it is in the hand and still not what was asked for
                    return "drop", held
                return goal.sense, held
            if not good:
                if world.cupboard_here() == "shut":
                    return "open", None
                unseen = [p for p in range(world.n_places) if p not in eyes.looked_in or eyes.lids.get(p) == "shut"]
                if unseen:
                    return min((world.route(world.place, p) for p in unseen), key=len)[0], None
                action = unlock()
                if action:
                    return action
            if held is not None and held != best:
                return "drop", held
            if best is None:
                return "drop", None
            if held == best:            # nothing better anywhere: try it all the same
                if goal.sense == "touch":
                    unfit.add(held)
                    return "drop", held
                return goal.sense, held
            return (world.route(world.place, eyes.things[best].where) or ["grab"])[0], best

        for step in range(1, budget + 1):
            action, thing = next_action()
            event = world.act(action, thing)
            before = eyes.things[thing].warmth if action == "use" else None
            eyes.look_around()
            if event.satisfied:
                return step
            if event.sensed or event.hurt:
                unfit.add(thing)
            if action == "use":
                useless = useless + 1 if eyes.things[thing].warmth == before else 0
                if useless == 3:
                    unfit.add(thing)
                    useless = 0
        return None
    return run


def brain_policy(actor: Actor, budget: int = BUDGET) -> Policy:
    def run(world: HomeWorld, goal: Goal) -> Optional[int]:
        actor.move_to(world)
        return actor.pursue(goal, budget)
    return run


def try_goals(policy: Policy, home: HomeWorld, goals: Sequence[Goal], seed: int, days: int) -> Dict[str, float]:
    """The same days for every policy: they depend only on the seed."""
    results = []
    for i, goal in enumerate([g for g in goals for _ in range(days)]):
        world = home.copy(seed * 1000 + i)
        world.new_day(goal)
        results.append((goal, policy(world, goal)))

    def reached(which: Callable[[Goal], bool]) -> float:
        return float(np.mean([s is not None for g, s in results if which(g)]))
    steps = [s for _, s in results if s is not None]
    return {
        "reached": reached(lambda g: True),
        "reached_any_temperature": reached(lambda g: g.temperature is None),
        "reached_hot_or_cold": reached(lambda g: g.temperature is not None),
        "steps_when_reached": float(np.mean(steps)) if steps else float("nan"),
    }


def live(model: SpikingCorticalTransformer, home: HomeWorld, seed: int, practise: Sequence[Goal],
         play: int, **how: bool) -> Actor:
    curious = how.pop("curious", True)
    world = home.copy(seed + 7)
    actor = Actor(model, world, seed, **how)
    actor.play(play, curious=curious)
    order = np.random.default_rng(seed + 150_000).permutation(len(practise))
    for i in range(PRACTICE_DAYS if play else 0):
        goal = practise[order[i % len(order)]]
        world.new_day(goal)
        actor.wake_up()
        actor.pursue(goal, BUDGET)
    actor.learning = False
    return actor


def run_seed(seed: int, folder: Optional[Path], days: int, busy: bool) -> Dict[str, Any]:
    model = get_brain(seed, folder)
    home = HomeWorld(seed)
    practised, unpractised = split_goals(seed)
    actors = {"brain": live(model, home, seed, practised, PLAY)}
    policies = {
        "random_actions": random_actions(np.random.default_rng(seed + 160_000)),
        "written_plan": written_plan(model),
    }
    if not busy:                     # looking around in busy rooms is slow
        actors["only_lived"] = live(model, home, seed, practised, PLAY, imagines=False)
        actors["random_play"] = live(model, home, seed, practised, PLAY, curious=False)
        for steps in PLAY_CURVE:
            actors[f"brain_after_{steps}"] = live(model, home, seed, practised, steps)
    policies.update({name: brain_policy(a) for name, a in actors.items()})
    out: Dict[str, Any] = {"seed": seed}
    if busy:
        home.senses = RoomWorld(seed)
    for name, policy in policies.items():
        out[f"{name}: unpractised"] = try_goals(policy, home, unpractised, seed, days)
        if not busy and name in ("brain", "only_lived", "written_plan"):
            out[f"{name}: practised"] = try_goals(policy, home, practised, seed + 500_000, days)
    for actor in actors.values():
        if not actor.consequences.net.verify_dales_law():
            raise AssertionError("Dale's law is broken")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--busy", action="store_true", help="after a life with plain pictures, goals are tried with the busy ones of RoomWorld")
    ap.add_argument("--days", type=int, default=4, help="days on which each goal is tried")
    ap.add_argument("--brains-dir", type=Path, help="keep raised brains here and use them again")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or min(len(seeds), os.cpu_count() or 1)) as pool:
        rows = list(pool.map(partial(run_seed, folder=args.brains_dir, days=args.days, busy=args.busy), seeds))
    summary = {
        section: {
            m: {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))}
            for m in rows[0][section] for v in [[r[section][m] for r in rows]]
        }
        for section in rows[0] if section != "seed"
    }
    for section, metrics in summary.items():
        print(f"{section:32s} " + "  ".join(
            f"{m} {s['mean']:.1f}" if m.startswith("steps") else f"{m} {100*s['mean']:.1f}±{100*s['std']:.1f}"
            for m, s in metrics.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "busy": args.busy, "days_per_goal": args.days, "play": PLAY, "practice_days": PRACTICE_DAYS,
            "seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
