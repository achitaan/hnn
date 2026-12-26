"""
Can a brain follow a direction when the answer is not necessarily at the end?

In a scene of three objects, two steps to the right always ends at the last
object. First score that shortcut on the original development questions.
Then ask about four objects, changing just the quality in a question or just
the order of the two reference objects. Either change must switch the answer.
Both possible targets are held out with every other object in the scene.

    python -m neurogenesis.transformer.direction_benchmark --workers 2 --out /tmp/directions.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple, Sequence

import numpy as np

from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.episodes import build_reasoning_datasets, concept_sensory_profile
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS
from neurogenesis.transformer.operations_benchmark import INVENTED, attended_slot, combined_questions, fresh_model, teach_invented
from neurogenesis.transformer.word_learning import _GAP, _WORDS_FOR, WordLesson, build_word_lessons, training_pairs
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CONCEPT_SPECS, CORE_CONCEPTS

Choose = Callable[[tuple[str, ...], str], int]
Question = tuple[tuple[str, ...], str, int]
PHRASES = {
    "twice": ("the one left of the one left of ", "the one right of the one right of "),
    "invented": ("the one wug ", "the one blick "),
    "direct": ("", ""),
}


class Scene(NamedTuple):
    targets: tuple[str, str]
    references: tuple[str, str]
    qualities: tuple[str, str]


def scenes(seed: int) -> list[Scene]:
    """Enumerate eligible roles, choosing one unambiguous quality per reference."""
    seen = training_pairs(build_reasoning_datasets(seed=seed)["train"])
    # Ground truth is used to build items only. The model receives plain text.
    values = {c: concept_sensory_profile(CONCEPT_SPECS[c]) for c in CORE_CONCEPTS}
    rng = np.random.default_rng(seed + 72_000)
    out = []
    for four in itertools.combinations(CORE_CONCEPTS, 4):
        unseen = [x for x in four if all(frozenset((x, y)) not in seen for y in four if y != x)]
        for targets in itertools.combinations(unseen, 2):
            refs = tuple(x for x in four if x not in targets)
            # Use the same minimum evidence and margin as build_word_lessons.
            options = [[a for a in ATTRIBUTE_WORDS if values[x][a] >= 0.55 and
                        all(values[x][a] - values[y][a] >= _GAP.get(a, 0.4) for y in four if y != x)]
                       for x in refs]
            if all(options):
                cues = tuple(str(rng.choice(_WORDS_FOR[str(rng.choice(attrs))])) for attrs in options)
                out.append(Scene(targets, refs, cues))
    if not out:
        raise ValueError(f"no eligible four-object scenes for seed {seed}")
    return out


def blocks(items: Sequence[Scene], kind: str) -> Iterable[list[Question]]:
    """Four trials per block. Vary reference order on rows and the spoken quality on columns."""
    for targets, refs, cues in items:
        for order, rightward in itertools.product((targets, targets[::-1]), (False, True)):
            trials = []
            for positions in (refs, refs[::-1]):
                scene = order + positions
                if rightward:
                    scene = scene[::-1]
                for ref, cue in zip(refs, cues):
                    at = scene.index(ref)
                    target = at if kind == "direct" else at + (2 if rightward else -2)
                    question = f"i touch {PHRASES[kind][rightward]}the {cue} one"
                    trials.append((scene, question, target))
            yield trials


def endpoint_rule(lessons: Sequence[WordLesson]) -> Choose:
    """Use familiar English directions. Fit invented words from training endpoint counts only."""
    counts = {word: [0, 0] for word, _ in INVENTED}
    for lesson in lessons:
        word, = counts.keys() & set(lesson.question.split())
        counts[word][0] += int(lesson.target_slot == 0)
        counts[word][1] += int(lesson.target_slot == len(lesson.scene) - 1)
    if any(first == last for first, last in counts.values()):
        raise ValueError("cannot infer an endpoint for each new word")
    left = {"left", "before"} | {word for word, (first, last) in counts.items() if first > last}
    right = {"right", "after"} | (counts.keys() - left)

    def choose(scene: tuple[str, ...], question: str) -> int:
        tokens = set(question.split())
        if bool(tokens & left) == bool(tokens & right):
            raise ValueError(f"expected one direction in {question!r}")
        return 0 if tokens & left else len(scene) - 1

    return choose


def ask(model: Any) -> Choose:
    def choose(scene: tuple[str, ...], question: str) -> int:
        prompt = f"i see a {' , a '.join(scene)} . {question} ."
        return attended_slot(model, prompt)

    return choose


def score(
    choose: Choose, items: Sequence[Scene], kind: str, *, outcomes: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Keep the order of scenes and cues so direct and relational answers can be paired."""
    trials = [trial for group in blocks(items, kind) for trial in group]
    correct = np.array([choose(scene, question) == target for scene, question, target in trials])
    ends = np.array([target in (0, 3) for _, _, target in trials])
    hits = correct.reshape(-1, 2, 2)
    if outcomes is not None:
        outcomes[kind] = hits
    return {
        "accuracy": float(hits.mean()),
        "endpoint": float(correct[ends].mean()),
        "interior": float(correct[~ends].mean()),
        "both_qualities": float(hits.all(axis=2).mean()),
        "both_orders": float(hits.all(axis=1).mean()),
        "all_four": float(hits.all(axis=(1, 2)).mean()),
    }


def paired_outcomes(direct: np.ndarray, shifted: np.ndarray) -> dict[str, dict[str, int]]:
    """Was each question about the reference itself answered correctly on the same scene?"""
    if direct.shape != shifted.shape or direct.shape[1:] != (2, 2) or not len(direct):
        raise ValueError("expected matching groups with two reference orders and two cues")

    def counts(a, b):
        return {
            "both": int((a & b).sum()),
            "direct_only": int((a & ~b).sum()),
            "shifted_only": int((~a & b).sum()),
            "neither": int((~a & ~b).sum()),
        }

    return {
        "questions": counts(direct, shifted),
        "groups": counts(direct.all(axis=(1, 2)), shifted.all(axis=(1, 2))),
    }


def original_question_counts(seed: int) -> dict[str, dict[str, int]]:
    """How often a constant position suffices, and which pair the split holds out."""
    pairs = training_pairs(build_reasoning_datasets(seed=seed)["train"])
    counts = {}
    for kind, questions in combined_questions(seed).items():
        seen = sum(
            any(frozenset((scene[target], other)) in pairs for other in scene if other != scene[target])
            for scene, _, target in questions
        )
        counts[kind] = {
            "n": len(questions),
            "second_position": sum(target == 1 for _, _, target in questions),
            "target_paired_in_training": seen,
        }
    return counts


def run_seed(seed: int) -> dict[str, Any]:
    train = build_reasoning_datasets(seed=seed)["train"]
    lessons = build_word_lessons(train, 300, seed + 2, kinds=("relation",), relation_phrases=INVENTED)
    questions = build_word_lessons(train, 200, seed, kinds=("relation",), relation_phrases=INVENTED, held_out=True)
    original = {
        "twice": combined_questions(seed)["left_of_left_of"],
        "invented": [(q.scene, q.question, q.target_slot) for q in questions],
    }
    items, rule = scenes(seed), endpoint_rule(lessons)
    counts = {k: {"n": len(qs), "three_objects": sum(len(s) == 3 for s, _, _ in qs)} for k, qs in original.items()}
    scores, matched = {}, {}
    for way in ("endpoint", "listed", "learned"):
        if way == "endpoint":
            choices = {"twice": rule, "invented": rule}
        else:
            model = fresh_model(way, seed)
            choices = {"twice": ask(model), "invented": ask(teach_invented(model, lessons)), "direct": ask(model)}
        outcomes: dict[str, np.ndarray] = {}
        results = {}
        for kind, choose in choices.items():
            if kind in original:
                qs = original[kind]
                correct = sum(choose(s, q) == t for s, q, t in qs)
                results[f"original_{kind}"] = {"accuracy": float(correct / len(qs))}
            results[kind] = score(choose, items, kind, outcomes=outcomes)
        scores[way] = results
        if "direct" in outcomes:
            matched[way] = {kind: paired_outcomes(outcomes["direct"], outcomes[kind])
                            for kind in ("twice", "invented")}
        print(f"Finished {way}, seed {seed}, {len(items)} sets of targets and references", flush=True)
    return {"seed": seed, "original": counts, "trials_per_condition": 16 * len(items),
            "scores": scores, "paired_with_direct": matched}


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    seeds = [r["seed"] for r in rows]
    if len(seeds) != len(set(seeds)) or len(seeds) < 2:
        raise ValueError("need at least two distinct seed pairs")
    summary: dict[str, Any] = {}
    for kind, metrics in rows[0]["scores"]["learned"].items():
        summary[kind] = {}
        ways = ("learned", "listed") if kind == "direct" else ("learned", "listed", "endpoint")
        for metric in metrics:
            by = {w: [r["scores"][w][kind][metric] for r in rows] for w in ways}
            summary[kind][metric] = {
                **{w: float(np.mean(v)) for w, v in by.items()},
                **{f"learned_minus_{w}": paired(by["learned"], by[w])._asdict() for w in ways[1:]},
            }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--counts-only", action="store_true", help="inspect the original questions without training")
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error("workers must be positive")
    report = {"seeds": list(DEV_SEEDS), "final": False,
              "original_combined": {str(seed): original_question_counts(seed) for seed in DEV_SEEDS}}
    if not args.counts_only:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(run_seed, DEV_SEEDS))
        report.update(summary=summarize(rows), per_seed=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
