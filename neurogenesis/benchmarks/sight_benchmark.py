"""
Sight benchmark: can the brain name what it sees when seeing is hard?

Pictures come from `SceneWorld`: 30 invented objects that move about, turn, change size, hide
behind things and stand in front of busy backgrounds. No picture is ever shown twice.
Guessing names 3.3%.

  pixels      the most similar of 60 stored pictures per object, pixel by pixel
  before      a brain with the old sight, which takes in the whole picture
  after       a brain that turns its eyes to objects and has a direct path from eye to words
              (the default)

`pixels` and `before` are raised separately on each kind of picture they are tested on, which
is the best case for them. `after` grows up watching films with every difficulty, and is then
tested on all kinds; the `raised_on_it` rows are for others that grew up on easy pictures, like
`before`. "centred" pictures are those of `BigWorld`, already cut out and upright. Brains also
learn 6 new objects from 6 films or pictures each.

Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.benchmarks.sight_benchmark
    python3 -m neurogenesis.benchmarks.sight_benchmark --final --out results/x.json
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain import gaze
from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.training.curriculum import train_developmental_curriculum
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.big_world import BigWorld
from neurogenesis.world.scene_world import HARD, SceneWorld

KNOWN, NEW, LOOKS, TRIES = 30, 6, 60, 5
KINDS: Dict[str, Tuple[str, ...]] = {"plain": (), **{h: (h,) for h in HARD}, "everything": HARD}
CENTRED = "centred"
BRAINS: Dict[str, Dict[str, bool]] = {
    "before": {"seeks_objects": False, "eye_to_words": False, "senses_to_words": False},
    "only_seeking": {"seeks_objects": True, "eye_to_words": False, "senses_to_words": False},
    "only_eye_path": {"seeks_objects": False, "eye_to_words": True, "senses_to_words": False},
    "after": {"seeks_objects": True, "eye_to_words": True},
}


def make_world(seed: int, kind: str, films: bool) -> BigWorld:
    if kind == CENTRED:
        world = BigWorld(KNOWN + NEW, seed=seed)
    else:
        world = SceneWorld(KNOWN + NEW, seed=seed, hard=KINDS[kind], films=films)
    world.core_concepts, world.novel_concepts = world.all_concepts[:KNOWN], world.all_concepts[KNOWN:]
    return world


def pixels(seed: int, kind: str) -> float:
    world, rng = make_world(seed, kind, films=False), np.random.default_rng(seed + 98_000)

    def look(name: str) -> np.ndarray:
        x = gaze.shrink(world.sample(name, rng=rng).image)
        x = (x - x.mean(axis=(0, 1))).ravel()
        return x / np.linalg.norm(x)

    stored = np.array([look(n) for n in world.core_concepts for _ in range(LOOKS)])
    return float(np.mean([
        (stored @ look(n)).argmax() // LOOKS == i for i, n in enumerate(world.core_concepts) for _ in range(TRIES)
    ]))


def naming(brain: NeuroGenesisBrain, world: BigWorld, names: Sequence[str], seed: int, all_senses: bool = False,
           grain: float = 0.0) -> float:
    rng = np.random.default_rng(seed + 99_000)
    right = []
    for name in names:
        for _ in range(TRIES):
            s = world.sample(name, rng=rng)
            if grain:
                s.image = np.clip(s.image + rng.normal(0.0, grain, s.image.shape), 0.0, 1.0).astype(np.float32)
            other = dict(touch=s.touch, taste=s.taste, sound=s.sound) if all_senses else {}
            heard = brain.perceive(image=s.image, **other)
            if heard.sim.simultaneous_count:
                raise AssertionError("simultaneous spikes while naming")
            right.append(bool(heard.predicted_nouns) and heard.predicted_nouns[0][0] == name)
    return float(np.mean(right))


def raise_brain(seed: int, world: BigWorld, which: str) -> NeuroGenesisBrain:
    brain = NeuroGenesisBrain(seed=seed, nouns=world.core_concepts, **BRAINS[which])
    train_developmental_curriculum(brain, world, seed=seed, verbose=False)
    if not brain.net.verify_dales_law():
        raise AssertionError("Dale's law is broken")
    return brain


def run_job(job: Tuple[int, str, str]) -> Dict[str, float]:
    seed, which, kind = job
    if which == "pixels":
        return {f"{kind}_still": pixels(seed, kind)}
    if not BRAINS[which].get("seeks_objects"):
        # It takes in one whole picture either way, so films add nothing
        world = make_world(seed, kind, films=False)
        brain = raise_brain(seed, world, which)
        out = {f"{kind}_still": naming(brain, world, world.core_concepts, seed)}
        out[f"{kind}_still_all_senses"] = naming(brain, world, world.core_concepts, seed, all_senses=True)
    elif kind != "everything":
        world = make_world(seed, kind, films=True)
        brain = raise_brain(seed, world, which)
        out = {f"{kind}_still_raised_on_it": naming(brain, make_world(seed, kind, False), world.core_concepts, seed)}
        if kind != CENTRED:
            out[f"{kind}_film_raised_on_it"] = naming(brain, world, world.core_concepts, seed)
    else:
        world = make_world(seed, kind, films=True)
        brain = raise_brain(seed, world, which)
        out = {}
        for test in (KINDS if which == "after" else (kind,)):
            for films in (False, True):
                seen = make_world(seed, test, films)
                out[f"{test}_{'film' if films else 'still'}"] = naming(brain, seen, world.core_concepts, seed)
        for films in (False, True):
            seen = make_world(seed, kind, films)
            out[f"{kind}_{'film' if films else 'still'}_all_senses"] = naming(
                brain, seen, world.core_concepts, seed, all_senses=True)
    if kind == CENTRED:
        out["centred_grainy"] = naming(brain, world, world.core_concepts, seed, grain=0.06)
        rng = np.random.default_rng(seed + 97_500)
        for name in world.novel_concepts:
            brain.teach_concept(name, views=[world.sample(name, rng=rng) for _ in range(6)])
        out["centred_new_objects"] = naming(brain, world, world.novel_concepts, seed)
        out["centred_old_objects_after_new"] = naming(brain, world, world.core_concepts, seed)
    if kind == "everything":
        rng = np.random.default_rng(seed + 97_500)
        for name in world.novel_concepts:
            brain.teach_concept(name, views=[world.sample(name, rng=rng) for _ in range(6)])
        for films in ((False, True) if BRAINS[which]["seeks_objects"] else (False,)):
            seen, suffix = make_world(seed, kind, films), "film" if films else "still"
            out[f"new_objects_{suffix}"] = naming(brain, seen, world.novel_concepts, seed)
            out[f"old_objects_after_new_{suffix}"] = naming(brain, seen, world.core_concepts, seed)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--parts", nargs="+", choices=("pixels", *BRAINS), default=["pixels", "before", "after"])
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    jobs = [
        (seed, which, kind) for which in reversed(args.parts) for seed in seeds
        for kind in {
            "pixels": tuple(KINDS), "before": (*KINDS, CENTRED), "after": ("everything", "plain", CENTRED),
        }.get(which, ("everything",))
    ]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_job, jobs))
    per_seed: Dict[str, Dict[str, Dict[int, float]]] = {}
    for (seed, which, _), row in zip(jobs, rows):
        for test, value in row.items():
            per_seed.setdefault(which, {}).setdefault(test, {})[seed] = value
    summary: Dict[str, Any] = {
        which: {t: {"mean": float(np.mean(list(v.values()))), "std": float(np.std(list(v.values())))} for t, v in tests.items()}
        for which, tests in per_seed.items()
    }
    for which, tests in summary.items():
        for test, s in tests.items():
            print(f"{which:14s} {test:34s} {100 * s['mean']:5.1f} ± {100 * s['std']:.1f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": per_seed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
