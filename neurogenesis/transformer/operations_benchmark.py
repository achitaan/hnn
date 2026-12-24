"""
Are "not" and "next to" learned as well as they were built in, and can other such words be learned?

Two brains per seed grow up on the same lessons: `listed` picks what each such word does from a
fixed list (`MEANINGS`), `learned` finds it out from pointing (`operations.py`). Both answer the
fresh questions of `choose_objects`. Then both get lessons with two invented words that no list
holds: "blick" is two places to the right of something, "wug" two places to the left.

`after_n_lessons` is the learned brain with only the first n lessons about whole sentences.
Seeds follow `fair_benchmark`. Use `whole_brain_benchmark --brains operations` for every other skill.

    python3 -m neurogenesis.transformer.operations_benchmark --final --out results/operations_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.transformer.curriculum import everything_on, pretrain_neurogenesis_gpt
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS, choose_objects, summarize
from neurogenesis.transformer.operations import Operations
from neurogenesis.transformer.word_learning import ALL_KINDS, build_word_lessons, related_slots

INVENTED = (("blick", "two_right"), ("wug", "two_left"))
FEW = (70, 210, 700)


def invented_words(model: Any, seed: int, n_lessons: int = 300, n_questions: int = 200) -> float:
    """Right object for the invented words, on object pairs never seen together, after some lessons."""
    train = build_reasoning_datasets(seed=seed)["train"]
    learner = copy.deepcopy(model)
    kinds = {"kinds": ("relation",), "relation_phrases": INVENTED}
    lessons = build_word_lessons(train, n_lessons, seed + 2, **kinds)
    if learner.operations is not None:
        for lesson, lr in zip(lessons, np.geomspace(Operations.LR, Operations.LR_END, n_lessons)):
            learner.learn_operations(lesson, lr)
    else:
        settled = frozenset(w for w, _ in learner.hear(list(learner.heard_words)))
        for lesson, lr in zip(lessons, np.geomspace(learner.WORD_LR, learner.WORD_LR_END, n_lessons)):
            learner.learn_words(lesson, lr, settled)
    questions = build_word_lessons(train, n_questions, seed, held_out=True, **kinds)
    return float(np.mean([
        learner.think_and_generate(q.prompt, max_gen_tokens=1).attended_slot == q.target_slot for q in questions]))


def two_in_one(model: Any, seed: int, n_questions: int = 200) -> float:
    """Two such words about one thing, "the one next to the one that is not hot", which no lesson has."""
    train = build_reasoning_datasets(seed=seed)["train"]
    hits = []
    for q in build_word_lessons(train, 6 * n_questions, seed, ("not",), held_out=True):
        beside = related_slots("rel_adjacent", q.target_slot, len(q.scene))
        if len(q.scene) < 3 or len(beside) != 1 or "the one that is" not in q.question or len(hits) == n_questions:
            continue
        said = q.question.replace("the one that is", "the one next to the one that is")
        res = model.think_and_generate(f"i see a {' , a '.join(q.scene)} . {said} .", max_gen_tokens=1)
        hits.append(res.attended_slot == beside[0])
    return float(np.mean(hits))


def run_job(job: Tuple[str, int]) -> Dict[str, Any]:
    which, seed = job
    with tempfile.TemporaryDirectory() as tmp:
        model = pretrain_neurogenesis_gpt(
            checkpoint_dir=tmp, seed=seed, learned_operations=which == "learned", verbose=False, **everything_on(seed)
        )["model"]
    out: Dict[str, Any] = {
        "brain": which, "seed": seed, "object_choice": choose_objects(model, seed),
        "invented": {"right_object": invented_words(model, seed)},
        "two_in_one": {"right_object": two_in_one(model, seed)},
    }
    if which == "learned":
        out["weights"] = {w: [round(float(x), 3) for x in v] for w, v in model.operations.weights.items()}
        train = build_reasoning_datasets(seed=seed)["train"]
        later = build_word_lessons(train, 3000, seed + 1)
        for n in (0, *FEW):
            model.operations = Operations()
            for lesson, lr in zip(later[:n], np.geomspace(Operations.LR, Operations.LR_END, max(n, 1))):
                model.learn_operations(lesson, lr)
            out[f"after_{n}_lessons"] = {
                k: v for k, v in choose_objects(model, seed).items() if k in ALL_KINDS}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    jobs = [(which, seed) for which in ("listed", "learned") for seed in seeds]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_job, jobs))
    summary = {b: summarize([{k: v for k, v in r.items() if k != "weights"} for r in rows if r["brain"] == b])
               for b in ("listed", "learned")}
    for section, metrics in summary["learned"].items():
        for metric, v in metrics.items():
            old = summary["listed"].get(section, {}).get(metric)
            print(f"{section + ' ' + metric:40s}" + "".join(
                f"{100*x['mean']:8.1f}±{100*x['std']:4.1f}" if x else f"{'-':>13s}" for x in (old, v)))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
