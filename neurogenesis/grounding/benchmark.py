"""
Does the brain understand real words by what it senses, in sentences that it never heard?

Each seed is another brain, raised from scratch in its own `EverydayWorld`. Every question offers
four choices that differ in one respect, in random order, so guessing gives 25%.

  heard      pairs of words that the lessons may have contained
  new        every pair that matters was withheld from the lessons
  reworded   new pairs, in wordings that no lesson uses
  no order   the new questions again, by a brain that ignores the order of the words

Then commands ("put the cat in the box") with four things around, and new nouns after one and
after five looks. "New nouns in sentences" says little about the noun itself: the other words of
those sentences are often enough to rule out the wrong choices. Go by the naming rows. Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python -m neurogenesis.grounding.benchmark [--final] [--out results/grounding_final.json]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Dict, List

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):     # each process has one core
    os.environ.setdefault(_name, "1")

import numpy as np

from neurogenesis.grounding.brain import GroundedBrain
from neurogenesis.grounding.senses import MOVE, THING, WHERE
from neurogenesis.grounding.sentences import (
    DEV_FORMS, FINAL_FORMS, QUESTIONS, Examiner, Lesson, does, doing, done, fill, phrase, withheld,
)
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.everyday_things import KINDS
from neurogenesis.world.everyday_world import (
    ACTING, ADJECTIVES, GOING, PATHS, PLACES, STAYING, EverydayWorld, places_alike,
)

NEW_NOUNS = 12


def right(brain: GroundedBrain, question, rng, **kw) -> bool:
    order = rng.permutation(len(question.choices))
    return bool(order[brain.choose(question.words, [question.choices[i] for i in order], **kw)] == 0)


def sort_words(brain: GroundedBrain, world: EverydayWorld) -> Dict[str, float]:
    """How many words of each kind the brain has tied to the sense that they are about."""
    places = {w for p in (*PLACES, *PATHS) for w in p.split()} - {"the", "to", "of"}
    verbs = [f(v) for v in ACTING for f in (does, doing, done)] + [f(v) for v in STAYING + GOING for f in (does, doing)]
    groups = {"nouns": (world.words, {THING}), "adjectives": (ADJECTIVES, {THING}), "places and directions": (places, {WHERE, MOVE}),
              "verb forms": (verbs, {WHERE, MOVE}), "little words": (("the", "a", "is", "there", "and", "now", "look"), {None})}
    return {g: 100.0 * float(np.mean([brain.lexicon.kind(w) in fits for w in words])) for g, (words, fits) in groups.items()}


def obey(brain: GroundedBrain, world: EverydayWorld, n: int) -> Dict[str, float]:
    """Commands about new pairs: right only if the right thing is done with the right things."""
    rng, qualities = world.rng, list(ADJECTIVES)
    out: Dict[str, List[bool]] = {"put it there": [], "do it": []}
    acts = [name for name, _ in brain.abilities if name not in PLACES]
    while min(map(len, out.values())) < n:
        a, b, c = (str(w) for w in rng.choice(world.words, 3, replace=False))
        q = str(rng.choice(qualities))
        putting = len(out["put it there"]) < n
        what = str(rng.choice(PLACES if putting else acts))
        pairs = [(what, a), (what, b), (q, b)] if putting else [(what + " done", b), (q, b)]
        if not all(withheld(*p) for p in pairs):
            continue
        # The same kind of thing without the quality is there too
        things = [world.thing(a), world.thing(b, [q]), world.thing(b, but=[q]), world.thing(c)]
        words = fill("put {A} {p} {B}" if putting else "{do} {B}", a=a, b=phrase(b, [q]), p=what, verb=what)
        order = rng.permutation(4)
        ability, first, second = brain.obey(words, [things[i] for i in order])
        did = brain.abilities[ability][0]
        fits = did in PLACES and places_alike(did, what) if putting else did == what
        out["put it there" if putting else "do it"].append(
            fits and second is not None and order[second] == 1 and (not putting or first is not None and order[first] == 0))
    return {k: 100.0 * float(np.mean(v)) for k, v in out.items()}


def evaluate(seed: int, final: bool, n: int) -> Dict[str, object]:
    start = time.time()
    new_nouns = [str(w) for w in np.random.default_rng(seed + 180_000).choice(list(KINDS), NEW_NOUNS, replace=False)]
    if "hand" in new_nouns:         # it sees that one whenever it does something
        new_nouns.remove("hand")
    world = EverydayWorld(seed, words=[w for w in KINDS if w not in new_nouns])
    brain = GroundedBrain(world, seed).grow_up()
    raised = time.time() - start
    test = EverydayWorld(seed + 50_000, words=world.words)
    rng = np.random.default_rng(seed + 190_000)
    scores: Dict[str, Dict[str, float]] = {"words tied to their sense": sort_words(brain, world)}
    vague = [q for q in ADJECTIVES if brain.lexicon.kind(q) != THING]
    reworded = FINAL_FORMS if final else DEV_FORMS
    for name, examiner in (("heard", Examiner(test, False)), ("new", Examiner(test, True)), ("reworded", Examiner(test, True, reworded))):
        kinds = QUESTIONS if name != "reworded" else QUESTIONS[1:]
        asked = {kind: [examiner.ask(kind) for _ in range(n)] for kind in kinds}
        scores[name] = {k: 100.0 * float(np.mean([right(brain, q, rng) for q in qs])) for k, qs in asked.items()}
        if name == "new":
            scores["no order"] = {k: 100.0 * float(np.mean([right(brain, q, rng, order=False) for q in qs])) for k, qs in asked.items()}
    scores["commands"] = obey(brain, test, n)
    naming = {"known nouns": 100.0 * float(np.mean([brain.name(t) == t.word for t in (test.thing() for _ in range(3 * n))]))}
    for looks in (1, 5):
        for noun in new_nouns:
            for _ in range(1 if looks == 1 else 4):
                brain.attend(Lesson(["a", noun], test.thing(noun), name=True))
        times = "after one look" if looks == 1 else "after five looks"
        naming[f"new nouns {times}"] = 100.0 * float(np.mean(
            [brain.name(t) == t.word for t in (test.thing(new_nouns[i % len(new_nouns)]) for i in range(2 * n))]))
        examiner = Examiner(test, True, first=new_nouns)
        naming[f"new nouns in sentences {times}"] = 100.0 * float(np.mean([right(brain, examiner.ask("place"), rng) for _ in range(n)]))
    naming["known nouns afterwards"] = 100.0 * float(np.mean([brain.name(t) == t.word for t in (test.thing() for _ in range(3 * n))]))
    scores["naming"] = naming
    return {"seed": seed, "words": len(brain.lexicon), "seconds_to_raise": round(raised, 1), "adjectives_not_learned": vague, "scores": scores}


def summarize(runs: List[Dict]) -> Dict[str, Dict[str, List[float]]]:
    """Mean and spread between brains."""
    out: Dict[str, Dict[str, List[float]]] = {}
    for part, rows in runs[0]["scores"].items():
        values = {row: [r["scores"][part][row] for r in runs] for row in rows}
        if part in ("heard", "new", "reworded", "no order"):
            values["all"] = [float(np.mean(list(r["scores"][part].values()))) for r in runs]
        out[part] = {row: [round(float(np.mean(v)), 1), round(float(np.std(v)), 1)] for row, v in values.items()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--n", type=int, default=100, help="questions of each kind")
    parser.add_argument("--out")
    args = parser.parse_args()
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(min(len(seeds), os.cpu_count() or 1), mp_context=get_context("spawn")) as pool:
        runs = list(pool.map(evaluate, seeds, [args.final] * len(seeds), [args.n] * len(seeds)))
    summary = summarize(runs)
    for part, rows in summary.items():
        print(part)
        for row, (mean, spread) in rows.items():
            print(f"    {row:42s}{mean:6.1f} ± {spread:.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"seeds": list(seeds), "questions_of_each_kind": args.n, "summary": summary, "runs": runs}, f, indent=1)


if __name__ == "__main__":
    main()
