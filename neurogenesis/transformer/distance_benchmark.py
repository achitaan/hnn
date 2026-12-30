"""Do the same words pick different distances after the teacher points elsewhere?

Two copies see identical lessons in identical order. For each word, the teacher
points one place from the reference in one copy and two in the other. Both
positions are possible in every scene. At test time the text and scene are
identical across copies. Count a pair only if both answers are correct.

Repeat with the distractor moved from one end to the other. A complete
group requires both answers in both placements. Development seeds only.

    python -m neurogenesis.transformer.distance_benchmark --out /tmp/distances.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import numpy as np

from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.direction_benchmark import Choose, ask, scenes
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS
from neurogenesis.transformer.operations_benchmark import INVENTED, teach_invented
from neurogenesis.transformer.whole_brain_benchmark import raise_brain
from neurogenesis.transformer.word_learning import WordLesson, build_word_lessons

# In the first copy the original words still mean two places, the others one.
# In the second copy exchange the two distances on each side.
NEAR = {"wug": "zup", "blick": "dax"}
STEP = {"wug": -1, "blick": 1}


class Trial(NamedTuple):
    word: str
    first: WordLesson
    alternate_slot: int

    def lesson(self, swap: bool) -> WordLesson:
        return replace(self.first, target_slot=self.alternate_slot) if swap else self.first

    def reference(self, choose: Choose) -> int:
        question = self.first.question.replace(f"the one {self.word} ", "")
        return choose(self.first.scene, question)


def alternatives(far: WordLesson, word: str) -> tuple[Trial, Trial]:
    other = NEAR[word]
    near = replace(far, question=far.question.replace(f" {word} ", f" {other} "), target_slot=far.target_slot - STEP[word])
    return Trial(word, far, near.target_slot), Trial(other, near, far.target_slot)


def training(seed: int) -> list[Trial]:
    """Choose 75 examples per side, each eligible for both distances and the same action."""
    original = build_word_lessons(build_reasoning_datasets(seed=seed)["train"], 300, seed + 2,
                                  kinds=("relation",), relation_phrases=INVENTED)
    counts: Counter[str] = Counter()
    lessons = []
    for item in original:
        if item.action in ("taste_bite", "safety_check"):  # admissibility depends on the target
            continue
        word, = set(STEP).intersection(item.question.split())
        if counts[word] < 75:
            counts[word] += 1
            lessons.extend(alternatives(item, word))
    if len(lessons) != 300:
        raise ValueError(f"too few lessons on seed {seed}: {counts}")
    np.random.default_rng(seed + 73_000).shuffle(lessons)
    return lessons


def questions(seed: int) -> list[Trial]:
    """Consecutive pairs share the same words. Move the distractor between ends."""
    items = []
    for targets, refs, cues in scenes(seed):
        for index, cue in enumerate(cues):
            ref, distractor = refs[index], refs[1 - index]
            for order in (targets, targets[::-1]):
                for word, step in STEP.items():
                    placements = []
                    for row in (order + (ref, distractor), (distractor,) + order + (ref,)):
                        scene = row if step < 0 else row[::-1]
                        q = f"i touch the one {word} the {cue} one"
                        far = WordLesson("relation", q, scene, scene.index(ref) + 2 * step, "touch_feel")
                        placements.append(alternatives(far, word))
                    for pair in zip(*placements, strict=True):
                        items.extend(pair)
    return items


def offsets(trials: Sequence[Trial], references: Sequence[int], swap: bool) -> dict[str, int]:
    """Fit a simple control to pointing lessons. The references are predictions."""
    hist: dict[str, Counter[int]] = defaultdict(Counter)
    for trial, position in zip(trials, references, strict=True):
        hist[trial.word][trial.lesson(swap).target_slot - position] += 1
    # In a tie take the first observation, as in Counter.most_common.
    return {word: counts.most_common(1)[0][0] for word, counts in hist.items()}


def rates(answers: Sequence[Sequence[int]], test: Sequence[Trial]) -> dict[str, float]:
    """Score one and two steps and paired successes on the same wording."""
    correct = np.array([[q.lesson(swap).target_slot for q in test] for swap in (False, True)])
    if not test or np.shape(answers) != correct.shape:
        raise ValueError("expected answers from both copies on every prompt")
    if len(test) % 2 or any(a.first.question != b.first.question or
                            abs(a.first.target_slot - b.first.target_slot) != 1
                            for a, b in zip(test[::2], test[1::2])):
        raise ValueError("expected both placements of each reference together")
    choices = np.asarray(answers)
    right = choices == correct
    near = np.array([q.word in NEAR.values() for q in test])
    one = np.stack([near, ~near])
    return {
        "accuracy": float(right.mean()),
        "one": float(right[one].mean()),
        "two": float(right[~one].mean()),
        "switched": float((choices[0] != choices[1]).mean()),
        "both_correct": float(right.all(axis=0).mean()),
        "both_placements": float(right.all(axis=0).reshape(-1, 2).all(axis=1).mean()),
    }


def run_seed(seed: int) -> dict[str, Any]:
    lessons, test = training(seed), questions(seed)
    # A position per word, fitted only to four-object training examples.
    four = [q for q in lessons if len(q.first.scene) == 4]
    positions = [offsets(four, [0] * len(four), swap) for swap in (False, True)]
    slots = [[table[q.word] for q in test] for table in positions]
    scores = {"position": rates(slots, test)}
    moves = {}
    for way in ("together", "operations"):
        base = raise_brain(way, seed)
        known = set(base.heard_words) | set(base.vocab)
        if base.operations is not None:
            known.update(base.operations.weights)
        if any(q.word in known for q in lessons):
            raise ValueError("invented words must be new to the brain")
        predictions = []
        for swap in (False, True):
            model = teach_invented(base, [q.lesson(swap) for q in lessons])
            if not (model.cortex.verify_dales_law() and model.sensory_brain.net.verify_dales_law()):
                raise AssertionError(f"Dale's law violated for {way}, seed {seed}")
            choose = ask(model)
            predictions.append([choose(q.first.scene, q.first.question) for q in test])
        scores[way] = rates(predictions, test)
        print(f"Finished {way}, seed {seed}", flush=True)
        if way == "operations":
            # This control is told which word to remove. It never gets a gold
            # reference or distance, either in the lessons or at test time.
            direct = ask(base)
            samples = [q.reference(direct) for q in lessons]
            start = [q.reference(direct) for q in test]
            control = []
            for swap in (False, True):
                mapping = offsets(lessons, samples, swap)
                moves["swapped" if swap else "first"] = mapping
                control.append([min(3, max(0, p + mapping[q.word])) for p, q in zip(start, test, strict=True)])
            scores["offset"] = rates(control, test)
    return {"seed": seed, "pairs": len(test), "scores": scores, "offsets": moves,
            "positions": dict(zip(("first", "swapped"), positions, strict=True))}


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if sorted(r["seed"] for r in rows) != list(DEV_SEEDS):
        raise ValueError("expected each development seed once")
    result = {}
    for key in ("accuracy", "one", "two", "switched", "both_correct", "both_placements"):
        by = {way: [r["scores"][way][key] for r in rows] for way in ("together", "operations", "offset", "position")}
        result[key] = {
            **{w: float(np.mean(col)) for w, col in by.items()},
            **{f"operations_minus_{w}": paired(by["operations"], by[w])._asdict() for w in ("together", "offset", "position")},
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [run_seed(seed) for seed in DEV_SEEDS]
    report = {"seeds": list(DEV_SEEDS), "final": False, "lessons": 300,
              "summary": summarize(rows), "per_seed": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
