"""
Whole brain benchmark: one brain with every improvement, tested on every skill.

The other benchmarks raise a brain for the skill they test. Here one brain per seed grows up
once and then has to do all of it: choose the object that is meant, describe it, recognise it
from noisy senses, find it in busy pictures, ask about what it has never met, learn from the
answer and from exploring, and still know the old objects afterwards.

  separate   without the two improvements that had never been tried with the rest: it takes in
             whole pictures, grew up on plain ones, and has the meaning of question words wired in
  sight      grew up on close-ups and on films of a busy room, learned from them what objects
             look like, turns its eyes to them, and has a direct path from eye to words
  words      learned from pointing what question words mean
  together   both the visual and pointing lessons
  operations as together, but it also learns what words such as "not" and "next to" do

Neither of these last two brains watches events during pretraining. The CLI
option `gpt-train --everything` adds that stage. In mind.operations_benchmark
the brains encounter events later while learning the other skills.

All brains get the same questions and pictures: plain ones, and busy rooms with the everyday
objects that they can speak about (`RoomWorld`).
Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.transformer.whole_brain_benchmark    # about 25 min on 4 cores
    python3 -m neurogenesis.transformer.whole_brain_benchmark --final --out results/x.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.benchmarks.exploration_benchmark import play
from neurogenesis.transformer.asking_benchmark import answer_about, ask as ask_twice
from neurogenesis.transformer.curriculum import CLOSE_UPS, pretrain_neurogenesis_gpt
from neurogenesis.transformer.fair_benchmark import (
    DEV_SEEDS, FINAL_SEEDS, _actions_for, ask, build_fair_questions, choose_objects, describe_untold, summarize,
)
from neurogenesis.transformer.noisy_senses_benchmark import (
    CONDITIONS, Condition, ask_from_senses, evaluate_noisy_senses,
)
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.room_world import RoomWorld
from neurogenesis.world.sensory_world import CORE_CONCEPTS, NOVEL_CONCEPTS, EmbodiedWorld

OLD_SIGHT = {"eye_to_words": False, "senses_to_words": False, "seeks_objects": False}
BRAINS: Dict[str, Dict[str, Any]] = {
    "separate": {"brain_options": OLD_SIGHT},
    "sight": {"films": True},
    "words": {"brain_options": OLD_SIGHT, "learned_attention": True},
    "together": {"films": True, "learned_attention": True},
    "operations": {"films": True, "learned_attention": True, "learned_operations": True},
}
EXPERIENCES = 36   # self-chosen, with every known object and 6 new ones around


def raise_brain(which: str, seed: int) -> SpikingCorticalTransformer:
    options = dict(BRAINS[which])
    world = RoomWorld(seed, films=True, close_ups=CLOSE_UPS) if options.pop("films", False) else None
    with tempfile.TemporaryDirectory() as tmp:
        run = pretrain_neurogenesis_gpt(
            checkpoint_dir=tmp, seed=seed, reuse_sensory_checkpoint=False, world=world, verbose=False, **options
        )
    model = run["model"]
    if run["summary"]["pretrain_simultaneous_ties"]:
        raise AssertionError(f"simultaneous spikes while raising {which}, seed {seed}")
    if not (model.cortex.verify_dales_law() and model.sensory_brain.net.verify_dales_law()):
        raise AssertionError(f"Dale's law violated while raising {which}, seed {seed}")
    return model


def in_busy_rooms(model: SpikingCorticalTransformer, questions: Sequence[Any], seed: int) -> Dict[str, Dict[str, float]]:
    out = {}
    for shown in ("still", "film"):
        world = RoomWorld(seed, films=shown == "film")
        for senses, cond in (("sight", Condition(senses=("image",))), ("all_senses", CONDITIONS["clear"])):
            res = ask_from_senses(model, questions, cond, seed, world)
            out[f"busy_{shown}_{senses}"] = {k: res[k] for k in ("right_object", "correct_description", "contradiction")}
    return out


def actions_by_room(seed: int) -> Dict[str, Dict[str, set[str]]]:
    """Use the original whole-brain draws for both models, including the second room."""
    rng = np.random.default_rng(seed + 85_000)
    return {
        room: {w: set(rng.permutation(_actions_for(w))[: len(_actions_for(w)) // 2]) for w in NOVEL_CONCEPTS}
        for room in ("plain", "busy_film")
    }


def run_job(job: Tuple[str, int]) -> Dict[str, Any]:
    which, seed = job
    model = raise_brain(which, seed)
    plain = EmbodiedWorld(seed=seed)
    old = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=2)
    new = build_fair_questions(seed, NOVEL_CONCEPTS, CORE_CONCEPTS, per_action=4)
    # Turning the eyes to things in films is slow, so there are fewer questions about those
    old_few = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=1)
    new_few = build_fair_questions(seed, NOVEL_CONCEPTS, CORE_CONCEPTS, per_action=2)
    out: Dict[str, Any] = {
        "brain": which, "seed": seed,
        "object_choice": choose_objects(model, seed),
        "told": ask(model, old), "untold": describe_untold(model, seed),
        **{f"plain_{k}": v for k, v in evaluate_noisy_senses(model, seed, world=plain).items()},
        **in_busy_rooms(model, old_few, seed),
    }
    rooms = {"plain": (plain, new, old), "busy_film": (RoomWorld(seed, films=True), new_few, old_few)}
    for room, (world, new_q, old_q) in rooms.items():
        out[f"asks_{room}"] = {
            "about_new": ask_twice(model, new_q, "clear", seed, world=world)["asks"],
            "about_known": ask_twice(model, old_q, "clear", seed, world=world)["asks"],
        }

    # Asking what the 6 new objects are, and hearing the answer
    told = actions_by_room(seed)
    for room, (world, new_q, old_q) in rooms.items():
        learner = copy.deepcopy(model)
        asked = [answer_about(learner, w, told[room][w], seed, world) for w in NOVEL_CONCEPTS]
        out[f"answered_{room}"] = {
            "asked_first": float(np.mean(asked)),
            **{f"new_{k}": v for k, v in ask_twice(learner, new_q, "clear", seed, world=world).items() if k != "asks"},
            **{f"old_{k}": v for k, v in ask_twice(learner, old_q, "clear", seed, world=world).items() if k != "asks"},
        }

        # Finding out about them alone, by choosing what to look at and touch
        learner = copy.deepcopy(model)
        time_on_new = play(learner.sensory_brain, world, CORE_CONCEPTS, NOVEL_CONCEPTS, "curious", EXPERIENCES, seed)
        out[f"explored_{room}"] = {
            "time_on_new": time_on_new,
            "new_right_object": ask_from_senses(learner, new_q, CONDITIONS["clear"], seed, world)["right_object"],
            "old_right_object": ask_from_senses(learner, old_q, CONDITIONS["clear"], seed, world)["right_object"],
        }
    if not (model.cortex.verify_dales_law() and model.sensory_brain.net.verify_dales_law()):
        raise AssertionError("Dale's law is broken")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--brains", nargs="+", choices=tuple(BRAINS), default=["separate", "together"])
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    jobs = [(which, seed) for which in args.brains for seed in seeds]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = []
        for (which, seed), row in zip(jobs, pool.map(run_job, jobs)):
            rows.append(row)
            print(f"finished {which}, seed {seed}", flush=True)
    summary = {which: summarize([r for r in rows if r["brain"] == which]) for which in args.brains}
    print(f"{'':44s}" + "".join(f"{which:>14s}" for which in args.brains))
    for section, metrics in summary[args.brains[0]].items():
        for metric in metrics:
            values = [summary[which][section][metric] for which in args.brains]
            print(f"{section + ' ' + metric:44s}" + "".join(f"{100*v['mean']:8.1f}±{100*v['std']:4.1f} " for v in values))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
