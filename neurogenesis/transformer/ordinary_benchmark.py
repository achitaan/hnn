"""
The brain against an ordinary small transformer: same lessons, same fresh questions.

The transformer (`ordinary_transformer.py`) has about as many parameters as the brain has
synapses, and is raised once per seed on what a brain with everything on gets. It answers the
questions of `whole_brain_benchmark` through the same functions, so its rows sit next to the
"operations" brain in `results/whole_brain_operations_final.json`. The brain has no use for a second pass
over its lessons; the transformer goes over them thousands of times.

After growing up, it is told about 6 new objects, one after another, in two ways:
  rehearsing   practises the new object mixed with all its old lessons
  only_new     practises only the new object
It never asks by itself. `sure_*` is how sure it was of the name it said, for known and for never-met
objects: `told_apart` is how often it was less sure of a new object than of a known one (chance: 50%).

Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.transformer.ordinary_benchmark
    python3 -m neurogenesis.transformer.ordinary_benchmark --final --out results/ordinary_transformer_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from neurogenesis.transformer.asking_benchmark import answer_about, ask as ask_twice
from neurogenesis.transformer.fair_benchmark import (
    DEV_SEEDS, FINAL_SEEDS, _actions_for, ask, build_fair_questions, choose_objects, summarize, withheld_folds,
)
from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS, evaluate_noisy_senses, sense_object
from neurogenesis.transformer.operations_benchmark import combined
from neurogenesis.transformer.whole_brain_benchmark import in_busy_rooms
from neurogenesis.world.room_world import RoomWorld
from neurogenesis.world.sensory_world import CORE_CONCEPTS, NOVEL_CONCEPTS, EmbodiedWorld

BRAIN_RESULTS = Path(__file__).resolve().parents[2] / "results" / "whole_brain_operations_final.json"


PRACTICE = {
    "rehearsing": {},
    "only_new": {"rehearse": False, "new_steps": 60, "new_learning_rate": 2e-4},
}


# Which qualities can go with which act. This is written into the brain (the tiers in
# `SpikingCorticalTransformer.pretrain_episode`), while the transformer has to find it out.
_TOUCH = "hot cold soft hard smooth rough sharp wet dry"
ACT_QUALITIES = {act: frozenset(words.split()) for act, words in {
    "taste_bite": "sweet sour salty bitter spicy savory hazard crunchy hot cold edible wet",
    "touch_feel": f"{_TOUCH} hazard",
    "look_see": "red yellow green blue brown white bright round hard smooth rough wet dry",
    "listen_hear": "loud quiet crunchy soft hard hot wet smooth",
    "safety_check": f"edible hazard {_TOUCH} sweet bitter",
}.items()}


def untold(model: Any, seed: int) -> Dict[str, Dict[str, float]]:
    """
    As `describe_untold`: every object/act combination is left out of the lessons once. `hinted`
    is the same transformer when it is also given ACT_QUALITIES, as the brain is.
    """
    questions = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS)
    parts: Dict[str, List[Dict[str, float]]] = {"untold": [], "untold_hinted": []}
    for withheld in withheld_folds(seed):
        learner = model.without(withheld)
        asked = [q for q in questions if (q.target_noun, q.action_mode) in withheld]
        for which, hint in (("untold", {}), ("untold_hinted", ACT_QUALITIES)):
            learner.may_say = hint
            parts[which].append(ask(learner, asked))
    return {which: {k: sum(p[k] * p["n"] for p in ps) / sum(p["n"] for p in ps) for k in ps[0] if k != "n"}
            for which, ps in parts.items()}


def after_answers(model: Any, seed: int) -> Dict[str, Any]:
    """As in `whole_brain_benchmark`: told what 6 new objects are, then asked about new and old ones."""
    few = {"plain": (2, 4), "busy_film": (1, 2)}
    out: Dict[str, Any] = {}
    for room, (n_old, n_new) in few.items():
        world = EmbodiedWorld(seed=seed) if room == "plain" else RoomWorld(seed, films=True)
        old_q = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=n_old)
        new_q = build_fair_questions(seed, NOVEL_CONCEPTS, CORE_CONCEPTS, per_action=n_new)
        rng = np.random.default_rng(seed + 85_000)
        told = {w: set(rng.permutation(_actions_for(w))[: len(_actions_for(w)) // 2]) for w in NOVEL_CONCEPTS}
        before = ask_twice(model, old_q, "clear", seed, world=world)
        for way, practice in PRACTICE.items():
            if room == "busy_film" and way != "rehearsing":
                continue
            learner = copy.copy(model)
            # Each practice condition must sample from the same initial state.
            learner.rng = copy.deepcopy(model.rng)
            learner.lessons = copy.copy(model.lessons)
            learner.lessons.of, learner._new = dict(model.lessons.of), []
            learner.cfg = replace(model.cfg, **practice, asks_below=np.inf)   # so that it is told in any case
            start = time.perf_counter()
            for w in NOVEL_CONCEPTS:
                answer_about(learner, w, told[w], seed, world)
            learner.cfg = replace(learner.cfg, asks_below=0.0)
            out[f"seconds_per_new_object_{room}_{way}"] = (time.perf_counter() - start) / len(NOVEL_CONCEPTS)
            row = {f"old_before_{k}": v for k, v in before.items() if k != "asks"}
            for which, qs in (("new", new_q), ("old", old_q)):
                res = ask_twice(learner, qs, "clear", seed, world=world)
                row.update({f"{which}_{k}": v for k, v in res.items() if k != "asks"})
            out[f"answered_{room}_{way}"] = row
    return out


def notices_new(model: Any, seed: int) -> Dict[str, float]:
    world, rng, sure = EmbodiedWorld(seed=seed), np.random.default_rng(seed + 83_000), {}
    for which, concepts in (("known", CORE_CONCEPTS), ("new", NOVEL_CONCEPTS)):
        met = [sense_object(world, c, CONDITIONS["clear"], rng) for c in concepts for _ in range(8)]
        sure[which] = np.array([model.think_and_generate("what is it ?", raw_stimuli={0: s}).sure for s in met])
    less = sure["new"][:, None] < sure["known"][None]
    return {"sure_known": float(sure["known"].mean()), "sure_new": float(sure["new"].mean()), "told_apart": float(less.mean())}


def run_job(seed: int) -> Dict[str, Any]:
    from neurogenesis.transformer.ordinary_transformer import Config, OrdinaryTransformer
    start = time.perf_counter()
    model = OrdinaryTransformer(Config(), seed).grow_up()
    return {
        "seed": seed, "parameters": model.n_parameters, "raising_seconds": time.perf_counter() - start,
        "told": ask(model, build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=2)),
        **{f"plain_{k}": v for k, v in evaluate_noisy_senses(model, seed).items()},
        **in_busy_rooms(model, build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=1), seed),
        "notices_new": notices_new(model, seed), **after_answers(model, seed),
        "object_choice": choose_objects(model, seed), "combined": combined(model, seed), **untold(model, seed),
    }


def _one_thread() -> None:
    """Before jax starts: one core per brain, as several are raised side by side."""
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    rows, context = [], multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1, mp_context=context, initializer=_one_thread) as pool:
        for seed, row in zip(seeds, pool.map(run_job, seeds)):
            rows.append(row)
            print(f"finished seed {seed}", flush=True)
            if args.out:   # after every one, since a whole run takes long
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summarize(rows), "per_seed": rows}, indent=2))
    brain = json.loads(BRAIN_RESULTS.read_text())["summary"]["operations"] if args.final else {}
    print(f"{'':50s}{'transformer':>16s}{'brain':>16s}")
    for section, metrics in summarize(rows).items():
        same = brain.get(section.removesuffix("_rehearsing").removesuffix("_only_new").removesuffix("_hinted"), {})
        for metric, v in metrics.items():
            both = "".join(f"{100*x['mean']:9.1f}±{100*x['std']:4.1f}  " if x else f"{'-':>16s}" for x in (v, same.get(metric)))
            print(f"{section + ' ' + metric:50s}{both}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
