"""
Are "not" and "next to" learned as well as they were built in, and can other such words be learned?

Two brains per seed grow up on the same lessons: `listed` picks what each such word does from a
fixed list (`MEANINGS`), `learned` finds it out from pointing (`operations.py`). Both answer the
fresh questions of `choose_objects`. Then both get lessons with two invented words that no list
holds: "blick" is two places to the right of something, "wug" two places to the left.

`after_n_lessons` is the learned brain with only the first n lessons about whole sentences.
Seeds follow `fair_benchmark`. Use `whole_brain_benchmark --brains operations` for every other skill.

    python3 -m neurogenesis.transformer.operations_benchmark --workers 1 --out /tmp/operations-dev.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.curriculum import everything_on, pretrain_neurogenesis_gpt
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS, choose_objects, summarize
from neurogenesis.transformer.operations import Operations
from neurogenesis.transformer.word_learning import ALL_KINDS, WordLesson, build_word_lessons, related_slots

INVENTED = (("blick", "two_right"), ("wug", "two_left"))
FEW = (70, 210, 700)


def teach_invented(
    model: Any, lessons: Sequence[WordLesson], *, rng: Optional[np.random.Generator] = None
) -> Any:
    """Teach a copy. An optional common stream pairs the fixed-rule draws across checkpoints."""
    learner = copy.deepcopy(model)
    n_lessons = len(lessons)
    if learner.operations is not None:
        for lesson, lr in zip(lessons, np.geomspace(Operations.LR, Operations.LR_END, n_lessons)):
            learner.learn_operations(lesson, lr)
    else:
        if rng is not None:
            learner.rng = copy.deepcopy(rng)
        settled = frozenset(w for w, _ in learner.hear(list(learner.heard_words)))
        for lesson, lr in zip(lessons, np.geomspace(learner.WORD_LR, learner.WORD_LR_END, n_lessons)):
            if learner.learn_words(lesson, lr, settled):
                raise AssertionError("simultaneous spikes during an invented word lesson")
    return learner


def attended_slot(model: Any, prompt: str) -> int:
    """Score the chosen object only for a sequential run."""
    result = model.think_and_generate(prompt, max_gen_tokens=1)
    if result.simultaneous_count:
        raise AssertionError(f"simultaneous spikes on {prompt!r}")
    return result.attended_slot


def invented_words(model: Any, seed: int, n_lessons: int = 300, n_questions: int = 200) -> float:
    """Right object for the invented words, on object pairs never seen together, after some lessons."""
    train = build_reasoning_datasets(seed=seed)["train"]
    kinds = {"kinds": ("relation",), "relation_phrases": INVENTED}
    learner = teach_invented(model, build_word_lessons(train, n_lessons, seed + 2, **kinds))
    questions = build_word_lessons(train, n_questions, seed, held_out=True, **kinds)
    return float(np.mean([attended_slot(learner, q.prompt) == q.target_slot for q in questions]))


def combined_questions(seed: int, n: int = 150) -> Dict[str, List[Tuple[Tuple[str, ...], str, int]]]:
    """
    Up to `n` (scene, question, meant object) per combination. The underlying
    lesson holds out the reference with every other object. The extra step can
    lead to a target previously paired with another object in this scene.
    For held-out final targets and balanced positions use direction_benchmark.
    """
    train = build_reasoning_datasets(seed=seed)["train"]
    rng = np.random.default_rng(seed + 71_000)
    said = {"rel_adjacent": ("next to", "beside", "near", "adjacent to"),
            "rel_left": ("left of", "before"), "rel_right": ("right of", "after")}
    out: Dict[str, List[Tuple[Tuple[str, ...], str, int]]] = {}

    def add(kind: str, lesson: Any, phrase: str, target: int) -> None:
        start = re.search(r"the (one that is|\w+ not \w+ one|not \w+ one|\w+ one)", lesson.question).start()
        question = f"{lesson.question[:start]}the one {phrase} {lesson.question[start:]}"
        if len(out.setdefault(kind, [])) < n:
            out[kind].append((lesson.scene, question, target))

    for base in ("not", "quality_not"):
        for q in build_word_lessons(train, 6 * n, seed, (base,), held_out=True):
            size = len(q.scene)
            for relation in ("rel_adjacent", str(rng.choice(["rel_left", "rel_right"]))):
                found = related_slots(relation, q.target_slot, size)
                if size > 2 and len(found) == 1:
                    where = "next_to" if relation == "rel_adjacent" else "left_or_right_of"
                    add(f"{where}_{base}", q, str(rng.choice(said[relation])), found[0])
    for q in build_word_lessons(train, 6 * n, seed, ("quality",), held_out=True):
        for relation, step in (("rel_left", -2), ("rel_right", 2)):
            if 0 <= q.target_slot + step < len(q.scene):
                first, second = rng.choice(said[relation], 2)
                add("left_of_left_of", q, f"{first} the one {second}", q.target_slot + step)
    return out


def combined(model: Any, seed: int) -> Dict[str, float]:
    return {
        kind: float(np.mean([
            attended_slot(model, f"i see a {' , a '.join(scene)} . {said} .") == t
            for scene, said, t in questions]))
        for kind, questions in combined_questions(seed).items()
    }


def fresh_model(which: str, seed: int) -> Any:
    if which not in ("listed", "learned"):
        raise ValueError(f"unknown operation condition {which}")
    with tempfile.TemporaryDirectory() as tmp:
        options = {**everything_on(seed), "learned_operations": which == "learned"}
        run = pretrain_neurogenesis_gpt(checkpoint_dir=tmp, seed=seed, verbose=False, **options)
        model = run["model"]
        if run["summary"]["pretrain_simultaneous_ties"] or not (
            model.cortex.verify_dales_law() and model.sensory_brain.net.verify_dales_law()
        ):
            raise AssertionError(f"Invalid training run for {which}, seed {seed}")
    return model


def run_job(job: Tuple[str, int]) -> Dict[str, Any]:
    which, seed = job
    model = fresh_model(which, seed)
    out: Dict[str, Any] = {
        "brain": which, "seed": seed, "object_choice": choose_objects(model, seed),
        "invented": {"right_object": invented_words(model, seed)},
        "combined": combined(model, seed),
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
    ap.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error("workers must be positive")
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    jobs = [(which, seed) for which in ("listed", "learned") for seed in seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_job, jobs))
    summary = {b: summarize([{k: v for k, v in r.items() if k != "weights"} for r in rows if r["brain"] == b])
               for b in ("listed", "learned")}
    differences = {}
    for section, metrics in summary["learned"].items():
        for metric, v in metrics.items():
            old = summary["listed"].get(section, {}).get(metric)
            if old is not None:
                scores = {r["brain"]: {} for r in rows}
                for r in rows:
                    scores[r["brain"]][r["seed"]] = r[section][metric]
                differences.setdefault(section, {})[metric] = paired(
                    [scores["learned"][s] for s in seeds], [scores["listed"][s] for s in seeds],
                )._asdict()
            print(f"{section + ' ' + metric:40s}" + "".join(
                f"{100*x['mean']:8.1f}±{100*x['std']:4.1f}" if x else f"{'-':>13s}" for x in (old, v)))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "learned_minus_listed": differences,
                                        "per_seed": rows}, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
