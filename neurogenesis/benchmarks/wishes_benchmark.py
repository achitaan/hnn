"""
Wishes benchmark: told in a sentence what someone wants, can the brain get it, in a large home?

A brain that knows its everyday objects and can converse hears 3000 wishes in other words, plays 3000
steps in a home it does not know (`HomeWorld.large`), and then stops learning. The test uses
wishes that it never heard, in wordings that no lesson uses, on new days.

  brain, sentence       understands the sentence, then acts
  brain, goal given     gets the goal itself, so that only acting is tested
  brain, word spotting  takes every quality in the sentence as wanted, then acts
  written plan          see `acting_benchmark`; gets the goal, the floor plan and all rules
  random actions
  brain, little play / random play     the goal itself, after 1000 steps, or 3000 random ones

Then all furniture is moved. The brain goes on learning; the written plan still has the old places
of stove and freezer ("old plan") or was written anew ("new plan").

Seeds follow `fair_benchmark`: tune on DEV_SEEDS (with the DEV wordings), report on FINAL_SEEDS.

    python3 -m neurogenesis.benchmarks.wishes_benchmark --brains-dir /tmp/brains   # about 2 min
    python3 -m neurogenesis.benchmarks.wishes_benchmark --final --out results/x.json
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.benchmarks.acting_benchmark import get_brain, random_actions, written_plan
from neurogenesis.brain.acting import Actor
from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.conversation.goals import GoalListener, say, spot_words, ways_to_say
from neurogenesis.conversation.held_out_goals import DEV, FINAL, Wordings
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.home_world import Goal, HomeWorld, split_wishes

PLAY = 3000
BUDGET = 80
PER_WAY = 16          # wishes tried for each group of wordings
MOVED_DAYS = 60
NEW_WORD = "blicky"   # told in one sentence what it means


def same(a: Optional[Goal], b: Goal) -> bool:
    return a is not None and (a.sense, set(a.qualities), a.temperature, a.avoid, a.thing) == (
        b.sense, set(b.qualities), b.temperature, b.avoid, b.thing)


def wishes_in_words(goals: Sequence[Goal], wordings: Wordings, seed: int, n: int) -> List[Tuple[str, Goal, str]]:
    rng = np.random.default_rng(seed + 180_000)
    out = []
    for way, templates in wordings.items():
        fitting = [g for g in goals if way in ways_to_say(g)]
        for i in range(n):
            goal = fitting[rng.integers(len(fitting))]
            out.append((way, goal, " ".join(say(goal, templates[i % len(templates)], rng).words)))
    return out


def run_seed(seed: int, folder: Optional[Path], final: bool) -> Dict[str, Any]:
    model = get_brain(seed, folder)
    ear = learn_to_converse(model, seed).listener
    listener = GoalListener(ear, seed)
    known, unheard = split_wishes(seed)
    listener.learn(known)
    wordings = FINAL if final else DEV
    wishes = wishes_in_words(unheard, wordings, seed, PER_WAY)
    home = HomeWorld.large(seed)

    def grown(play: int, curious: bool = True) -> Actor:
        actor = Actor(model, home.copy(seed + 7), seed)
        actor.play(play, curious=curious)
        actor.learning = False
        return actor
    brain = grown(PLAY)

    def by_brain(actor: Actor):
        def run(world: HomeWorld, goal: Optional[Goal]) -> Optional[int]:
            if goal is None:
                return None           # it did not understand that anything was wanted
            actor.move_to(world)
            return actor.pursue(goal, BUDGET)
        return run
    understood = [listener.understand(s) for _, _, s in wishes]
    spotted = [spot_words(listener, s) for _, _, s in wishes]
    given = [g for _, g, _ in wishes]
    ways = [w for w, _, _ in wishes]
    runs = {
        "brain, sentence": (by_brain(brain), understood),
        "brain, goal given": (by_brain(brain), given),
        "brain, word spotting": (by_brain(brain), spotted),
        "written plan": (written_plan(model, budget=BUDGET), given),
        "random actions": (random_actions(np.random.default_rng(seed + 160_000), BUDGET), given),
        "brain, little play": (by_brain(grown(1000)), given),
        "brain, random play": (by_brain(grown(PLAY, curious=False)), given),
    }
    out: Dict[str, Any] = {"seed": seed}
    for name, heard in (("understood", understood), ("word spotting", spotted)):
        right = [same(h, g) for h, g in zip(heard, given)]
        out[name] = {"all": float(np.mean(right)), **{
            way: float(np.mean([r for r, w in zip(right, ways) if w == way])) for way in wordings}}

    # A word it has never heard, explained once: "blicky means cold ."
    told = [(g, s) for (_, g, s) in wishes if len(g.qualities) == 1 and g.qualities[0] in s.split()]
    right = []
    for goal, sentence in told:
        ear.told(NEW_WORD, goal.qualities[0])
        right.append(same(listener.understand(" ".join(
            NEW_WORD if w == goal.qualities[0] else w for w in sentence.split())), goal))
    out["understood"]["with a new word"] = float(np.mean(right))

    def day(i: int, base: HomeWorld, goal: Goal) -> HomeWorld:
        world = base.copy(seed * 1000 + i)
        world.new_day(goal)           # what is really wanted decides whether it is reached
        return world
    for name, (policy, goals) in runs.items():
        steps = [policy(day(i, home, true), goal) for i, (goal, true) in enumerate(zip(goals, given))]
        done = [s for s in steps if s is not None]
        out[name] = {
            "reached": len(done) / len(steps), "steps": float(np.mean(done)) if done else float("nan"),
            **{way: float(np.mean([s is not None for s, w in zip(steps, ways) if w == way])) for way in wordings},
        }

    # Moving day
    moved = home.rearranged(seed + 11)
    rng = np.random.default_rng(seed + 190_000)
    warm = [g for g in unheard if g.temperature is not None]
    goals = [warm[rng.integers(len(warm))] for _ in range(MOVED_DAYS)]
    brain.learning = True
    for name, policy in (
        ("brain", by_brain(brain)),
        ("old plan", written_plan(model, layout=home, budget=BUDGET)),
        ("new plan", written_plan(model, budget=BUDGET)),
    ):
        reached = [policy(day(10_000 + i, moved, g), g) is not None for i, g in enumerate(goals)]
        out[f"furniture moved, {name}"] = {
            f"days {a + 1}-{a + 20}": float(np.mean(reached[a:a + 20])) for a in range(0, MOVED_DAYS, 20)}
    if not (brain.consequences.net.verify_dales_law() and listener.plays.net.verify_dales_law()):
        raise AssertionError("Dale's law is broken")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--brains-dir", type=Path, help="keep raised brains here and use them again")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or min(len(seeds), os.cpu_count() or 1)) as pool:
        rows = list(pool.map(partial(run_seed, folder=args.brains_dir, final=args.final), seeds))
    summary = {
        section: {
            m: {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))}
            for m in rows[0][section] for v in [[r[section][m] for r in rows]]
        }
        for section in rows[0] if section != "seed"
    }
    for section, metrics in summary.items():
        print(f"{section:26s} " + "  ".join(
            f"{m} {s['mean']:.1f}" if m == "steps" else f"{m} {100*s['mean']:.1f}±{100*s['std']:.1f}" for m, s in metrics.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "final": args.final, "play": PLAY, "seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
