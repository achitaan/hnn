"""
Whole brain benchmark: one brain with every improvement, tested on every skill.

The other benchmarks raise a brain for the skill they test. Here one brain per seed grows up
once and then has to do all of it: choose the object that is meant, describe it, recognise it
from noisy senses, find it in busy pictures, ask about what it has never met, learn from the
answer and from exploring, and still know the old objects afterwards.

  separate   the default brain: raised on plain pictures, takes in the whole picture, and has
             the meaning of question words wired in
  together   raised on films of a busy room, turns its eyes to objects, has a direct path from
             eye to words, and learned from pointing what question words mean

Each brain gets plain pictures of the kind it knows. Busy rooms are the same for both, and the
objects in them are the everyday ones it can speak about (`RoomWorld`).
Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.transformer.whole_brain_benchmark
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
from neurogenesis.transformer.curriculum import pretrain_neurogenesis_gpt
from neurogenesis.transformer.fair_benchmark import (
    DEV_SEEDS, FINAL_SEEDS, _actions_for, ask, build_fair_questions, choose_objects, describe_untold, summarize,
)
from neurogenesis.transformer.noisy_senses_benchmark import (
    CONDITIONS, Condition, ask_from_senses, evaluate_noisy_senses,
)
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.room_world import RoomWorld
from neurogenesis.world.sensory_world import CORE_CONCEPTS, NOVEL_CONCEPTS, EmbodiedWorld

BRAINS: Dict[str, Dict[str, Any]] = {
    "separate": {},
    "sight": {"films": True, "brain_options": {"eye_to_words": True, "seeks_objects": True}},
    "words": {"learned_attention": True},
    "together": {
        "films": True, "brain_options": {"eye_to_words": True, "seeks_objects": True}, "learned_attention": True,
    },
}
EXPERIENCES = 36   # self-chosen, with every known object and 6 new ones around


def raise_brain(which: str, seed: int) -> SpikingCorticalTransformer:
    options = dict(BRAINS[which])
    world = RoomWorld(seed, films=True) if options.pop("films", False) else None
    with tempfile.TemporaryDirectory() as tmp:
        return pretrain_neurogenesis_gpt(
            checkpoint_dir=tmp, seed=seed, reuse_sensory_checkpoint=False, world=world, verbose=False, **options
        )["model"]


def in_busy_rooms(model: SpikingCorticalTransformer, questions: Sequence[Any], seed: int) -> Dict[str, Dict[str, float]]:
    out = {}
    for shown in ("still", "film"):
        world = RoomWorld(seed, films=shown == "film")
        for senses, cond in (("sight", Condition(senses=("image",))), ("all_senses", CONDITIONS["clear"])):
            res = ask_from_senses(model, questions, cond, seed, world)
            out[f"busy_{shown}_{senses}"] = {k: res[k] for k in ("right_object", "correct_description", "contradiction")}
    return out


def run_job(job: Tuple[str, int]) -> Dict[str, Any]:
    which, seed = job
    model = raise_brain(which, seed)
    plain = RoomWorld(seed, hard=()) if model.sensory_brain.seeks_objects else EmbodiedWorld(seed=seed)
    old = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=2)
    new = build_fair_questions(seed, NOVEL_CONCEPTS, CORE_CONCEPTS, per_action=4)
    out: Dict[str, Any] = {
        "brain": which, "seed": seed,
        "object_choice": choose_objects(model, seed),
        "told": ask(model, old), "untold": describe_untold(model, seed),
        **{f"plain_{k}": v for k, v in evaluate_noisy_senses(model, seed, world=plain).items()},
        **in_busy_rooms(model, old, seed),
    }
    rooms = {"plain": plain, "busy_film": RoomWorld(seed, films=True)}
    for room, world in rooms.items():
        out[f"asks_{room}"] = {
            "about_new": ask_twice(model, new, "clear", seed, world=world)["asks"],
            "about_known": ask_twice(model, old, "clear", seed, world=world)["asks"],
        }

    # Asking what the 6 new objects are, and hearing the answer
    rng = np.random.default_rng(seed + 85_000)
    for room, world in rooms.items():
        learner = copy.deepcopy(model)
        actions = {w: set(rng.permutation(_actions_for(w))[: len(_actions_for(w)) // 2]) for w in NOVEL_CONCEPTS}
        asked = [answer_about(learner, w, actions[w], seed, world) for w in NOVEL_CONCEPTS]
        out[f"answered_{room}"] = {
            "asked_first": float(np.mean(asked)),
            **{f"new_{k}": v for k, v in ask_twice(learner, new, "clear", seed, world=world).items() if k != "asks"},
            **{f"old_{k}": v for k, v in ask_twice(learner, old, "clear", seed, world=world).items() if k != "asks"},
        }

        # Finding out about them alone, by choosing what to look at and touch
        learner = copy.deepcopy(model)
        time_on_new = play(learner.sensory_brain, world, CORE_CONCEPTS, NOVEL_CONCEPTS, "curious", EXPERIENCES, seed)
        out[f"explored_{room}"] = {
            "time_on_new": time_on_new,
            "new_right_object": ask_from_senses(learner, new, CONDITIONS["clear"], seed, world)["right_object"],
            "old_right_object": ask_from_senses(learner, old, CONDITIONS["clear"], seed, world)["right_object"],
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
        rows = list(pool.map(run_job, jobs))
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
