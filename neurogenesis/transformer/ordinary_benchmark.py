"""
The brain against an ordinary small transformer on the same fresh questions.

The transformer (`ordinary_transformer.py`) has about as many parameters as the brain has
synapses. It gets matching sensory counts and text lessons. Sensory draws differ and the
transformer can pair earlier sensations with names during practice. For a side-by-side table
pass --brain-results with a whole_brain_benchmark report for the same seeds.

After growing up, it is told about 6 new objects, one after another. In the plain room:
  rehearsing       mixes the current target with lessons about earlier objects
  current_target   keeps the steps and learning rate but targets only the current object
  only_new         historical short, lower-rate version targeting the current object
All can show familiar objects as distractors. The busy room uses rehearsing alone.
The model is always told. `sure_*` is its confidence in the name it said, zero if it said none.
`told_apart` ranks new objects below familiar ones by confidence, counting ties as half.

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
    DEV_SEEDS, FINAL_SEEDS, ask, build_fair_questions, choose_objects, summarize, withheld_folds,
)
from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS, evaluate_noisy_senses, sense_object
from neurogenesis.transformer.operations_benchmark import combined
from neurogenesis.transformer.whole_brain_benchmark import actions_by_room, in_busy_rooms
from neurogenesis.world.room_world import RoomWorld
from neurogenesis.world.sensory_world import CORE_CONCEPTS, NOVEL_CONCEPTS, EmbodiedWorld

PRACTICE = {
    "rehearsing": {},
    "current_target": {"rehearse": False},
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
    told = actions_by_room(seed)
    for room, (n_old, n_new) in few.items():
        world = EmbodiedWorld(seed=seed) if room == "plain" else RoomWorld(seed, films=True)
        old_q = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=n_old)
        new_q = build_fair_questions(seed, NOVEL_CONCEPTS, CORE_CONCEPTS, per_action=n_new)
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
                answer_about(learner, w, told[room][w], seed, world)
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
    delta = sure["known"][None, :] - sure["new"][:, None]
    tied = float((delta == 0).mean())
    return {"sure_known": float(sure["known"].mean()), "sure_new": float(sure["new"].mean()),
            "tied": tied, "told_apart": float((delta > 0).mean()) + 0.5 * tied}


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
    ap.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--brain-results", type=Path, help="also print scores for the operations brain on these seeds")
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error("workers must be positive")
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    brain = {}
    if args.brain_results:
        reference = json.loads(args.brain_results.read_text())
        if sorted(reference.get("seeds", [])) != sorted(seeds):
            ap.error("the comparison requires the same seeds")
        brain = reference.get("summary", {}).get("operations")
        if not brain:
            ap.error("the comparison needs an operations summary from whole_brain_benchmark")
    rows, context = [], multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context, initializer=_one_thread) as pool:
        for seed, row in zip(seeds, pool.map(run_job, seeds)):
            rows.append(row)
            print(f"finished seed {seed}", flush=True)
            if args.out:   # after every one, since a whole run takes long
                args.out.parent.mkdir(parents=True, exist_ok=True)
                report = {"seeds": [r["seed"] for r in rows], "final": args.final,
                          "summary": summarize(rows), "per_seed": rows}
                args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    heading = f"{'brain':>16s}" if brain else ""
    print(f"{'':50s}{'transformer':>16s}{heading}")
    for section, metrics in summarize(rows).items():
        label = section.removesuffix("_hinted")
        for way in PRACTICE:
            label = label.removesuffix(f"_{way}")
        same = brain.get(label, {})
        for metric, v in metrics.items():
            columns = (v, same.get(metric)) if brain else (v,)
            both = "".join(f"{100*x['mean']:9.1f}±{100*x['std']:4.1f}  " if x else f"{'-':>16s}" for x in columns)
            print(f"{section + ' ' + metric:50s}{both}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
