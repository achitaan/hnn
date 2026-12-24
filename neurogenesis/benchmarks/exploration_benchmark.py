"""
Exploration benchmark: does choosing its own experiences teach the brain more?

A grown-up brain is put in a room with everything it knows plus objects it has never met.
One experience is seeing one object, sensing it in one way (look, touch, taste, listen)
and hearing its name. Every policy gets the same number of experiences:

  curious          looks at what is within reach and picks object and sense itself
  random           any object, any sense
  rounds           a fixed lesson plan: every object once with one sense, then the next sense
  object_by_object a fixed lesson plan: all four senses of one object, then the next object
  random_new_only  random, but a teacher takes away everything already known

Afterwards it names the new and old objects from fresh sensations, with its word neurons and,
for `sight_memory`, by remembering what they looked like (two glances). The "noticing" section
measures how often new objects are noticed, and known ones wrongly taken for new.

Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.benchmarks.exploration_benchmark
    python3 -m neurogenesis.benchmarks.exploration_benchmark --final --world big --out results/x.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.exploration import SENSES, Explorer
from neurogenesis.training.curriculum import train_developmental_curriculum
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.big_world import BigWorld
from neurogenesis.world.sensory_world import EmbodiedWorld

POLICIES: Tuple[str, ...] = ("curious", "random", "rounds", "object_by_object", "random_new_only")
WITHIN_REACH = 8
TESTS: Dict[str, Tuple[str, ...]] = {
    "sight": ("image",), "touch_and_taste": ("touch", "taste"), "all_senses": SENSES,
}
NOISE: Dict[str, Tuple[float, float]] = {"clear": (0.035, 0.0), "noisy": (0.12, 0.06), "very_noisy": (0.20, 0.12)}


def make_world(kind: str, seed: int) -> Tuple[EmbodiedWorld, List[str], List[str]]:
    """A world, the objects to grow up with, and the ones to meet later."""
    if kind == "original":
        world = EmbodiedWorld(seed=seed)
        return world, world.core_concepts, world.novel_concepts
    # Seven families of five. New: one look-alike from each of six families, and a whole new family.
    world = BigWorld(35, seed=seed)
    names = world.all_concepts
    known = [n for i, n in enumerate(names) if i < 30 and i % 5 != 4]
    new = [n for n in names if n not in known]
    world.core_concepts, world.novel_concepts = known, new
    return world, known, new


def play(brain: NeuroGenesisBrain, world: EmbodiedWorld, known: Sequence[str], new: Sequence[str],
         policy: str, steps: int, seed: int) -> float:
    """Let the brain live through `steps` experiences; returns the share spent on new objects."""
    rng = np.random.default_rng(seed + 90_000)
    explorer = Explorer(brain, rng)
    things = list(new) if policy == "random_new_only" else [*known, *new]
    rng.shuffle(things)
    on_new = 0
    for step in range(steps):
        if policy == "curious":
            reach = rng.choice(len(things), size=min(WITHIN_REACH, len(things)), replace=False)
            thing, sense = explorer.choose({
                things[i]: [{"image": world.sample(things[i], rng=rng).image} for _ in range(2)] for i in reach
            })
        elif policy == "rounds":
            thing, sense = things[step % len(things)], SENSES[step // len(things) % 4]
        elif policy == "object_by_object":
            thing, sense = things[step // 4 % len(things)], SENSES[step % 4]
        else:
            thing, sense = things[rng.integers(len(things))], SENSES[rng.integers(4)]
        if explorer.explore(world.sample(thing, rng=rng), sense).simultaneous_count:
            raise AssertionError("simultaneous spikes while exploring")
        on_new += thing in new
    return on_new / steps


def naming_from_memory(brain: NeuroGenesisBrain, world: EmbodiedWorld, names: Sequence[str], seed: int, tries: int) -> float:
    """Share named from two glances by recalling what each object looked like; "that is new" counts as wrong."""
    rng = np.random.default_rng(seed + 96_000)
    explorer = Explorer(brain, rng)
    return float(np.mean([
        explorer.name([{"image": world.sample(n, rng=rng).image} for _ in range(2)]) == n
        for n in names for _ in range(tries)
    ]))


def naming(brain: NeuroGenesisBrain, world: EmbodiedWorld, names: Sequence[str], seed: int, tries: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed + 95_000)
    samples = [world.sample(n, rng=rng) for n in names for _ in range(tries)]
    out = {}
    for test, senses in TESTS.items():
        said = [brain.perceive(**{s: getattr(x, s) for s in senses}).predicted_nouns for x in samples]
        out[test] = float(np.mean([bool(w) and w[0][0] == x.concept for w, x in zip(said, samples)]))
    return out


def noticing(brain: NeuroGenesisBrain, world: EmbodiedWorld, known: Sequence[str], new: Sequence[str], seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 97_000)
    explorer = Explorer(brain, rng)

    def take(name: str, noise: float, grain: float, senses: Sequence[str]) -> Dict[str, np.ndarray]:
        s = world.sample(name, sensory_noise=noise, rng=rng)
        s.image = np.clip(s.image + rng.normal(0.0, grain, s.image.shape), 0.0, 1.0).astype(np.float32)
        return {x: getattr(s, x) for x in senses}

    out = {}
    for level, (noise, grain) in NOISE.items():
        for test, senses in TESTS.items():
            def share(names: Sequence[str], tries: int) -> float:
                return float(np.mean([
                    explorer.is_new([take(n, noise, grain, senses) for _ in range(2)])
                    for n in names for _ in range(tries)
                ]))
            out[f"noticing_{level}_{test}"] = {"new_noticed": share(new, 8), "known_mistaken_for_new": share(known, 4)}
    return out


def run_seed(seed: int, kind: str, policies: Sequence[str] = POLICIES) -> Dict[str, Any]:
    world, known, new = make_world(kind, seed)
    grown = NeuroGenesisBrain(seed=seed, nouns=known)
    train_developmental_curriculum(grown, world, seed=seed, verbose=False)
    out: Dict[str, Any] = {"seed": seed, **noticing(grown, world, known, new, seed)}
    out["before"] = {
        **{f"old_{k}": v for k, v in naming(grown, world, known, seed, 3).items()},
        "old_sight_memory": naming_from_memory(grown, world, known, seed, 3),
    }
    for policy in policies:
        for per_object in (3, 6, 12):
            brain = copy.deepcopy(grown)
            share = play(brain, world, known, new, policy, per_object * len(new), seed)
            out[f"{policy}_{per_object}x"] = {
                **{f"new_{k}": v for k, v in naming(brain, world, new, seed, 6).items()},
                **{f"old_{k}": v for k, v in naming(brain, world, known, seed, 3).items()},
                "new_sight_memory": naming_from_memory(brain, world, new, seed, 6),
                "old_sight_memory": naming_from_memory(brain, world, known, seed, 3),
                "time_on_new": share,
            }
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", choices=("original", "big"), default="big")
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or min(len(seeds), os.cpu_count() or 1)) as pool:
        rows = list(pool.map(partial(run_seed, kind=args.world), seeds))
    summary = {
        section: {
            m: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for m in rows[0][section] for v in [[r[section][m] for r in rows]]
        }
        for section in rows[0] if section != "seed"
    }
    for section, metrics in summary.items():
        print(f"{section:36s} " + "  ".join(
            f"{m} {100*s['mean']:.1f}±{100*s['std']:.1f}" for m, s in metrics.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"world": args.world, "seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
