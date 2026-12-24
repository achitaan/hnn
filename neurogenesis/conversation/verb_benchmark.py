"""
New verbs: does the sentence around a verb help to find out what it means?

A brain first hears sentences with familiar verbs, 20 for each, while seeing what they say. Then
come verbs from 12 of the 45 VerbNet classes, none of which it has ever heard a verb of. They have
invented names, sit in sentences that start in a way no lesson does, and are said while three or four
things are going on among the same people and things. Nobody tells which one is meant.

  sentence        uses the whole sentence and what is seen
  names           knows which people and things are named, but not their order or the prepositions
  word            hears only the verb, and goes by what is seen whenever it is said
  sentence_only   hears the sentence, but sees nothing
  pointed         is shown the right happening alone: the most that can be learned from so many hearings
  hard_childhood  like `sentence`, but in only a quarter of its first lessons is nothing else going on

Scores, after 1, 3 and 10 hearings of every new verb:

  meant   picks the right one of the things going on, at that hearing (`one_of` is what guessing gives)
  side    a gift is giving as well as getting: picks the right side of it (of two), also before any hearing
  which   "where is somebody gorping ?": picks the right one of four new happenings, nothing else said
  who     "who is gorping ?": picks the right one of those taking part (`acts`: always the one who
          visibly does something, whatever the verb)

All get the same sentences and happenings. Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on
FINAL_SEEDS. Each seed is another brain, raised from scratch, with other new verbs.

    python3 -m neurogenesis.conversation.verb_benchmark            # first raises the brains, 3 min each
    python3 -m neurogenesis.conversation.verb_benchmark --final --out results/verbs_final.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.benchmark import _SYLLABLES, raised_brain
from neurogenesis.conversation.verb_learning import NAMES, SENTENCE, WORD, VerbLearner
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.verb_world import CLASS_OF, VERBS, Happening, Scene, VerbWorld

CONDITIONS = ("sentence", "names", "word", "sentence_only", "pointed", "hard_childhood")
TWO_SIDED = ("give-13.1", "get-13.5.1", "steal-10.5")    # one of them is new for every brain
NEW_CLASSES = 12
LESSONS_PER_VERB = 20
HEARINGS = 10
TESTED_AFTER = (1, 3, 10)
SIDED = 40                  # sentences about happenings with two sides, for every brain
QUESTIONS = 8               # of each kind for every new verb, each time it is tested
FOILS = 3


def split_verbs(rng: np.random.Generator) -> Tuple[List[str], List[str]]:
    """Familiar verbs, and new ones whose whole classes are new."""
    others = sorted(set(CLASS_OF.values()) - set(TWO_SIDED))
    new = {TWO_SIDED[rng.integers(len(TWO_SIDED))], *rng.choice(others, NEW_CLASSES - 1, replace=False)}
    return [v for v in VERBS if CLASS_OF[v] not in new], [v for v in VERBS if CLASS_OF[v] in new]


class Exam:
    """All that is said and seen, the same for every condition."""

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed + 190_000)
        world = VerbWorld(seed)
        familiar, self.new = split_verbs(rng)
        self.word: Dict[str, str] = {}
        for v in self.new:
            while (word := "".join(rng.choice(_SYLLABLES, size=2)) + "p") in self.word.values():
                pass
            self.word[v] = word
        order = rng.permutation(familiar * LESSONS_PER_VERB)
        self.lessons = {
            hard: [(world.scene(v, v, alone=not hard or rng.random() < 0.25), v) for v in map(str, order)] for hard in (False, True)
        }
        self.hearings: List[List[Tuple[str, Scene]]] = [
            [(v, world.scene(v, self.word[v], around="test")) for v in map(str, rng.permutation(self.new))] for _ in range(HEARINGS)
        ]
        self.which: List[Tuple[str, List[Happening], int]] = []
        self.who: List[Tuple[str, Happening, int]] = []
        for v in self.new * QUESTIONS:
            foils = [str(f) for f in rng.choice([f for f in VERBS if CLASS_OF[f] != CLASS_OF[v]], FOILS, replace=False)]
            order = rng.permutation(1 + FOILS)
            shown = [world.glimpse(world.happen(x)[0]) for x in (v, *foils)]
            self.which.append((v, [shown[i] for i in order], int(np.flatnonzero(order == 0)[0])))
            frame = VERBS[v]["frames"][rng.integers(len(VERBS[v]["frames"]))]
            h, roles = world.happen(v, frame)
            if len(h.who) > 1:
                h, subject = world.glimpse(h), roles[frame["sentence"][0][1]]
                self.who.append((v, h, next(i for i, p in enumerate(h.who) if p.word == subject)))
        # What a sentence is about and the same from its other side, the right one first or last in turn
        self.sides: List[Tuple[Scene, int]] = []
        sided = [v for v in self.new if CLASS_OF[v] in TWO_SIDED]
        while len(self.sides) < SIDED:
            v = sided[rng.integers(len(sided))]
            scene = world.scene(v, self.word[v], around="test")
            twin = [h for h in scene.happenings if h.verb == ""]
            if twin:
                at = len(self.sides) % 2
                both = [scene.happenings[scene.about], twin[0]]
                self.sides.append((replace(scene, happenings=both[::-1] if at else both), at))


def examine(learner: VerbLearner, exam: Exam, condition: str) -> Dict[str, float]:
    learner.first_lessons(exam.lessons[condition == "hard_childhood"])
    out: Dict[str, List[float]] = defaultdict(list)

    def side() -> List[bool]:
        return [learner.meant(scene.words, scene.happenings) == at for scene, at in exam.sides]

    out["side 0"] = side()
    for n, hearings in enumerate(exam.hearings, 1):
        for v, scene in hearings:
            word = exam.word[v]
            out["verb found"].append(learner.find_verb(scene.words) == word)
            if condition == "sentence_only":
                learner.hear_unseen(scene.words)
            elif condition == "pointed":
                learner.hear(Scene(scene.words, [scene.happenings[scene.about]], 0, scene.subject))
            else:
                right = learner.hear(scene) == scene.about
                if n in TESTED_AFTER:
                    out[f"meant {n}"].append(right)
                    out["meant one_of"].append(1 / len(scene.happenings))
        if n in TESTED_AFTER:
            out[f"which {n}"] += [learner.which(exam.word[v], shown) == at for v, shown, at in exam.which]
            out[f"side {n}"] = side()
            out[f"who {n}"] += [learner.who(exam.word[v], h) == at for v, h, at in exam.who]
    out["who one_of"] = [1 / len(h.who) for _, h, _ in exam.who]
    out["who acts"] = [int(np.argmax(["acts" in p.seen for p in h.who])) == at for _, h, at in exam.who]
    if not learner.net.verify_dales_law():
        raise AssertionError("Dale's law is broken")
    return {k: float(np.mean(v)) for k, v in out.items()}


def run_seed(seed: int, folder: str, conditions: Sequence[str]) -> List[Dict[str, Any]]:
    model, exam = raised_brain(seed, Path(folder)), Exam(seed)
    rows = []
    for condition in conditions:
        learner = VerbLearner(model, seed, {"names": NAMES, "word": WORD}.get(condition, SENTENCE))
        rows.append({"seed": seed, "condition": condition, **examine(learner, exam, condition)})
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or min(len(seeds), os.cpu_count() or 1)) as pool:
        rows = [r for part in pool.map(partial(run_seed, folder=args.brains, conditions=args.conditions), seeds) for r in part]
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for c in args.conditions:
        mine = [r for r in rows if r["condition"] == c]
        summary[c] = {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for k in mine[0] if k not in ("seed", "condition") for v in [[r[k] for r in mine if k in r]]
        }
        print(f"{c:15s} " + "  ".join(f"{k} {100 * s['mean']:.1f}±{100 * s['std']:.1f}" for k, s in summary[c].items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
