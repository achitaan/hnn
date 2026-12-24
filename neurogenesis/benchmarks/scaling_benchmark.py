"""
Scaling benchmark: how many objects can one small brain learn, one after the other?

A brain grows up with 24 invented objects (`BigWorld`, families of look-alikes) and is then
taught new ones, one lesson of six looks each, never to see the earlier ones again. At each
milestone it is asked to name what it senses:

  first    the 24 objects it grew up with: what is lost here is forgetting or crowding
  recent   the 24 objects learned last
  all      everything it knows

  before   word neurons listen to the sensory cortices and the hub, except for sight. Such a
           brain has room for 12 new words; here it is given room for all of them from birth.
           (Recorded before `_tune_eye`, which it would now have as well)
  after    word neurons also listen to the receptors of every sense, and more of them grow
           when they run out (the default)

`lookup` compares what is seen with the average of the same looks for each object, as numbers.
It shows how much of what the eye reports is used; some invented objects do look the same.
`--hard` uses films of busy rooms (`SceneWorld`) instead of ready-centred pictures, without the noisy test.

Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.benchmarks.scaling_benchmark          # about 6 min on 4 cores
    python3 -m neurogenesis.benchmarks.scaling_benchmark --final --out results/x.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.exploration import Explorer
from neurogenesis.training.curriculum import train_developmental_curriculum
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.big_world import BigWorld
from neurogenesis.world.scene_world import HARD, SceneWorld

START, LOOKS = 24, 6
MILESTONES = (24, 60, 100, 200, 300)
SENSES = ("image", "touch", "taste", "sound")
# Senses used, noise of touch, taste and sound, graininess of the picture
TESTS: Dict[str, Tuple[Tuple[str, ...], float, float]] = {
    "sight": (("image",), 0.035, 0.0),
    "touch_taste": (("touch", "taste"), 0.035, 0.0),
    "all_senses": (SENSES, 0.035, 0.0),
    "all_senses_noisy": (SENSES, 0.15, 0.06),
}


class RoomyBrain(NeuroGenesisBrain):
    """The brain as it was, but with room for every word from the start."""

    SPARE_WORDS = max(MILESTONES) - START
    EYE_TO_WORD_DRIVE = 0.8


def sense(world: BigWorld, name: str, rng: np.random.Generator, test: str) -> Dict[str, np.ndarray]:
    senses, noise, grain = TESTS[test]
    s = world.sample(name, sensory_noise=noise, rng=rng)
    if grain:
        s.image = np.clip(s.image + rng.normal(0.0, grain, s.image.shape), 0.0, 1.0).astype(np.float32)
    return {k: getattr(s, k) for k in senses}


def naming(brain: NeuroGenesisBrain, world: BigWorld, names: Sequence[str], seed: int, test: str) -> Dict[str, float]:
    """Accuracy on the first, the most recent and all objects, and the time one naming takes."""
    rng = np.random.default_rng(seed + 99_000)
    right = np.zeros(len(names))
    looked_up, took = [], 0.0
    # Two tries each, and four for the 24 objects it grew up with and the 24 learned last
    tries = [4 if i < START or i >= len(names) - START else 2 for i in range(len(names))]
    for i, name in enumerate(names):
        for _ in range(tries[i]):
            felt = sense(world, name, rng, test)
            start = time.perf_counter()
            heard = brain.perceive(**felt)
            took += time.perf_counter() - start
            if heard.sim.simultaneous_count:
                raise AssertionError("simultaneous spikes while naming")
            right[i] += (bool(heard.predicted_nouns) and heard.predicted_nouns[0][0] == name) / tries[i]
            if test == "sight":
                best = int(brain.match_pictures([brain.look(felt["image"])])[0].argmax())
                looked_up.append((brain.noun_slot_to_word[best] == name) / tries[i])
    out = {"first": right[:START].mean(), "recent": right[-START:].mean(), "all": right.mean(),
           "ms": 1000 * took / sum(tries)}
    if looked_up:
        out["lookup"] = sum(looked_up) / len(names)
    return {k: float(v) for k, v in out.items()}


def imagining(brain: NeuroGenesisBrain, world: BigWorld, names: Sequence[str]) -> Dict[str, float]:
    """Share of words that bring to mind a feel closer to the right object's than to any other's."""
    true = np.array([world.specs[n].touch for n in names])
    right = []
    for i, name in enumerate(names):
        feel = brain.perceive(words=[name]).imagined_touch
        right.append(feel is not None and int(((true - feel) ** 2).sum(axis=1).argmin()) == i)
    return {"first": float(np.mean(right[:START])), "recent": float(np.mean(right[-START:])), "all": float(np.mean(right))}


def noticing(brain: NeuroGenesisBrain, world: BigWorld, known: Sequence[str], strange: Sequence[str], seed: int) -> Dict[str, float]:
    """From two takes with all senses: is a new object noticed, and is a known one taken for new?"""
    rng = np.random.default_rng(seed + 97_000)
    explorer = Explorer(brain, rng)

    def share(names: Sequence[str]) -> float:
        return float(np.mean([explorer.is_new([sense(world, n, rng, "all_senses") for _ in range(2)]) for n in names]))

    return {"new_noticed": share(strange), "known_mistaken_for_new": share(known)}


def run_job(job: Tuple[int, str, bool, Tuple[int, ...]]) -> Dict[str, Any]:
    seed, which, hard, milestones = job
    total, unmet = max(milestones), 30
    # Grain breaks a busy picture into very many patches, which takes far too long to look through
    tests = [t for t, (_, _, grain) in TESTS.items() if not (hard and grain)]
    world = (SceneWorld(total + unmet, seed=seed, hard=HARD, films=True) if hard
             else BigWorld(total + unmet, seed=seed))
    names, strange = world.all_concepts[:total], world.all_concepts[total:]
    world.core_concepts = names[:START]
    if which == "before":
        brain = RoomyBrain(seed=seed, nouns=world.core_concepts, senses_to_words=False)
    else:
        brain = NeuroGenesisBrain(seed=seed, nouns=world.core_concepts)
    train_developmental_curriculum(brain, world, seed=seed, verbose=False)
    rng = np.random.default_rng(seed + 97_500)
    out: Dict[str, Any] = {}
    lessons: List[float] = []
    for n in range(START, total + 1):
        if n in milestones:
            known = names[:n]
            out[str(n)] = {
                **{test: naming(brain, world, known, seed, test) for test in tests},
                "imagined_feel": imagining(brain, world, known),
                "noticing": noticing(brain, world, known, strange, seed),
                "size": {
                    "neurons": brain.net.n_neurons, "synapses": brain.net.n_synapses,
                    "memories": len(brain.episodic_buffer),
                    "lesson_ms": 1000 * float(np.mean(lessons[-START:])) if lessons else 0.0,
                },
            }
        if n < total:
            looks = [world.sample(names[n], rng=rng) for _ in range(LOOKS)]
            start = time.perf_counter()
            # The old brain gains nothing from sleeping after every lesson, which takes it ever longer
            brain.teach_concept(names[n], views=looks, sleep_after=False)
            lessons.append(time.perf_counter() - start)
    if not brain.net.verify_dales_law():
        raise AssertionError("Dale's law is broken")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--brains", nargs="+", choices=("before", "after"), default=["before", "after"])
    ap.add_argument("--hard", action="store_true", help="films of busy rooms; slow")
    ap.add_argument("--milestones", nargs="+", type=int, default=list(MILESTONES))
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    milestones = tuple(sorted(args.milestones))
    if milestones[0] < START or milestones[-1] > max(MILESTONES):
        ap.error(f"milestones must lie between {START} and {max(MILESTONES)}")
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    jobs = [(seed, which, args.hard, milestones) for which in args.brains for seed in seeds]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_job, jobs))
    summary: Dict[str, Any] = {}
    for which in args.brains:
        mine = [row for job, row in zip(jobs, rows) if job[1] == which]
        summary[which] = {
            n: {section: {m: {"mean": float(np.mean(v)), "std": float(np.std(v))}
                          for m in metrics for v in [[row[n][section][m] for row in mine]]}
                for section, metrics in sections.items()}
            for n, sections in mine[0].items()
        }
        for n, sections in summary[which].items():
            print(f"{which}, {n} objects")
            for section, metrics in sections.items():
                print(f"  {section:18s}" + "  ".join(
                    f"{m} {s['mean']:.1f}" if section == "size" or m == "ms" else f"{m} {100*s['mean']:.1f}±{100*s['std']:.1f}"
                    for m, s in metrics.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "seeds": list(seeds), "hard": args.hard, "summary": summary,
            "per_seed": {which: {str(j[0]): r for j, r in zip(jobs, rows) if j[1] == which} for which in args.brains},
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
