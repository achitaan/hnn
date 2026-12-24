"""
Which words does a brain learn from real talk to children that nobody explains?

Every brain is new and hears about 98,000 utterances from the families that are not reserved for
tests, in an order of its own, each with a few things around (`world/overheard_talk.py`: the talk is
real, the scenes are made up). Six things are kept away from it. Then, with sensations it never had:

  things            "flower": which of four things is it? (chance 25%)
  qualities         "hot": which of four? The right one is a thing it has met / one that was kept away
  sentences         talk from families it never heard: which of the things around is it about?
  naming            the first word that comes to mind about a thing, out of all words it has a cell for

for words heard at least 20 times, next to brains that lack one part, whose scenes do not fit the
talk, or that hear it in harder scenes (six things around, the mentioned one there half the time).

`written_down` is a separate test in which the scenes are real too: 619 utterances to two babies, with
what was in view, against the published figures for the same data (Frank, Goodman & Tenenbaum 2009).

Seeds and families: tune on DEV, report on FINAL.

    git clone --depth 1 https://github.com/UIUCLearningLanguageLab/AOCHILDES /tmp/aochildes
    git clone --depth 1 https://github.com/eisape/Intentional-Model /tmp/intentional
    python3 -m neurogenesis.benchmarks.overhearing_benchmark --talk /tmp/aochildes --scenes /tmp/intentional
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.overhearing import Overhearer, receptor_spikes
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.overheard_talk import (
    DEV_FAMILIES, FINAL_FAMILIES, HAVING, HOW_MANY, LACKING, PRESENT, QUALITIES, THINGS, Utterance, make_scene, read_talk,
)
from neurogenesis.world.sensory_world import CONCEPT_SPECS, EmbodiedWorld

Moments = List[List[Utterance]]
FELT = 0.5            # how often a thing around is also touched, tasted or heard, for each of these
LOOKS = 40            # sensations of each thing while learning, and as many others for the tests
HEARD = 20
STEPS = (1000, 3000, 10000, 30000)
_talk: Dict[str, Moments] = {}      # shared with the worker processes


class TakesNothingOff(Overhearer):
    """Without the inhibition that matches what is around anyway."""

    def meanings(self) -> np.ndarray:
        usual, self.usual = self.usual, np.zeros_like(self.usual)
        out = super().meanings()
        self.usual = usual
        return out


class TrustsAtOnce(Overhearer):
    """Without distrust of words that were heard only a few times."""

    DOUBT = 1e-9


# name: (kind of learner, how often what is mentioned is there, how many things there are, whether scenes fit the talk)
BRAINS: Dict[str, Tuple[type, float, np.ndarray, bool]] = {
    "whole": (Overhearer, PRESENT, HOW_MANY, True),
    "takes nothing off": (TakesNothingOff, PRESENT, HOW_MANY, True),
    "trusts at once": (TrustsAtOnce, PRESENT, HOW_MANY, True),
    "scenes do not fit": (Overhearer, PRESENT, HOW_MANY, False),
    "harder scenes": (Overhearer, 0.5, np.eye(6)[5], True),
}


class _Senses:
    def __init__(self, seed: int):
        brain, world = NeuroGenesisBrain(seed=seed), EmbodiedWorld(seed=seed + 77)
        self.brain = brain
        self.of = {c: [receptor_spikes(brain, vars(world.sample(c))) for _ in range(2 * LOOKS)] for c in CONCEPT_SPECS}

    def around(self, thing: str, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        look = self.of[thing][int(rng.integers(LOOKS))]
        return {s: v for s, v in look.items() if s == "image" or rng.random() < FELT}

    def new(self, thing: str, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        return self.of[thing][LOOKS + int(rng.integers(LOOKS))]


def test(ear: Overhearer, senses: _Senses, met: Sequence[str], kept: Sequence[str], seed: int, talk: Moments,
         trials: int = 12, sentences: int = 600, naming: int = 8) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 9)
    known = {w for w, i in ear.words.items() if ear.times[i, 0] >= HEARD}

    def right_of_four(word: str, right: Sequence[str], wrong: Sequence[str]) -> bool:
        thing = right[int(rng.integers(len(right)))]
        four = [thing, *(wrong[i] for i in rng.permutation(len(wrong))[:3])]
        order = rng.permutation(4)      # so that no answer is favoured by its place
        return ear.which([word], [senses.new(four[i], rng) for i in order]) == int(np.argmin(order))

    words: Dict[str, Dict[str, float]] = {"things": {}, "qualities, met things": {}, "qualities, new things": {}}
    for word, thing in THINGS.items():
        if word in known and thing in met:
            words["things"][word] = float(np.mean([right_of_four(word, [thing], [m for m in met if m != thing]) for _ in range(trials)]))
    for word, quality in QUALITIES.items():
        for column, among in (("qualities, met things", met), ("qualities, new things", kept)):
            having = [c for c in HAVING[quality] if c in among]
            lacking = [c for c in LACKING[quality] if c in met]
            if word in known and having and len(lacking) >= 3:
                words[column][word] = float(np.mean([right_of_four(word, having, lacking) for _ in range(trials)]))
    out: Dict[str, Any] = {k: float(np.mean(list(v.values()))) if v else 0.25 for k, v in words.items()}

    right, chance = [], []
    for i in rng.permutation(len(talk)):
        for utterance in talk[i]:
            if len({m.what for m in utterance.mentions}) != 1:
                continue
            kind, what = utterance.mentions[0]
            scene = make_scene([utterance], met, rng, present=1.0, at_least=2)
            fits = [c == what if kind == "thing" else c in HAVING[what] for c in scene]
            if any(fits) and not all(fits):
                said = ear.which(utterance.words, [senses.new(c, rng) for c in scene])
                right.append(np.mean(fits) if said is None else fits[said])
                chance.append(np.mean(fits))
        if len(right) >= sentences:
            break
    out.update({"sentences": float(np.mean(right)), "sentences, by chance": float(np.mean(chance))})
    if naming:
        first = {c: [(ear.names(senses.new(c, rng)) or [""])[0] for _ in range(naming)] for c in met}
        out["naming"] = float(np.mean([THINGS.get(w) == c for c, said in first.items() for w in said]))
        out["words it has cells for"] = len(ear.words)
        out["said"] = first
    out["by word"] = words
    return out


def raise_and_test(job: Tuple[int, str]) -> Dict[str, Any]:
    seed, name = job
    make, present, how_many, fits = BRAINS[name]
    senses, rng = _Senses(seed), np.random.default_rng(seed)
    things = [str(c) for c in np.random.default_rng(seed + 3).permutation(list(CONCEPT_SPECS))]
    kept, met = things[:6], things[6:]
    ear = make.for_brain(senses.brain, seed)
    heard, after = 0, {}
    due = list(STEPS) if name == "whole" else []
    for i in rng.permutation(len(_talk["learn"])):
        moment = _talk["learn"][i]
        scene = make_scene(moment, met, rng, present, how_many)
        if not fits:
            scene = [met[j] for j in rng.permutation(len(met))[: len(scene)]]
        around = [senses.around(c, rng) for c in scene]
        for utterance in moment:
            ear.overhear(utterance.words, around)
        heard += len(moment)
        if due and heard >= due[0]:
            after[str(due.pop(0))] = test(ear, senses, met, kept, seed, _talk["test"], trials=6, sentences=200, naming=0)
    out = {"seed": seed, "brain": name, "utterances": heard, "after": after, **test(ear, senses, met, kept, seed, _talk["test"])}
    if not ear.net.verify_dales_law():
        raise AssertionError("Dale's law is broken")
    return out


# -- Scenes that were written down ---------------------------------------------------------------

PUBLISHED = {     # precision, recall, F of the words learned and of what each utterance was found to be about
    "association frequency": ((0.06, 0.26, 0.10), (0.27, 0.81, 0.40)),
    "conditional probability (word|object)": ((0.07, 0.32, 0.11), (0.32, 0.79, 0.46)),
    "mutual information": ((0.06, 0.47, 0.11), (0.36, 0.37, 0.37)),
    "translation model (word|object)": ((0.15, 0.38, 0.22), (0.40, 0.57, 0.47)),
    "intentional model": ((0.67, 0.47, 0.55), (0.83, 0.45, 0.58)),
}


def _prf(hits: int, found: int, wanted: int) -> Tuple[float, float, float]:
    return tuple(round(float(x), 3) for x in (hits / max(found, 1), hits / wanted, 2 * hits / max(found + wanted, 1)))


def real_scenes(folder: str | Path) -> Tuple[List[Tuple[List[str], List[int]]], List[Set[int]], Set[Tuple[str, int]]]:
    """Per utterance its words and the things in view, which of those it is about, and the right (word, thing) pairs."""
    from scipy.io import loadmat
    data = next(Path(folder).glob("**/clean_paper_model/data"))
    load = lambda name: loadmat(data / f"{name}.mat", simplify_cells=True)
    ids = lambda x: [int(v) - 1 for v in np.atleast_1d(x).ravel() if not isinstance(v, str)]
    words = [str(w) for w in load("world")["world"]["words_key"]]
    talk = [([words[w] for w in ids(u["words"])], ids(u["objects"])) for u in load("corpus")["corpus"]]
    gold = {(words[w - 1], int(o) - 1) for w, o in load("gold_standard")["gold_standard"]["map"].T}
    return talk, [set(ids(x)) for x in load("coded_intents")["intents"]], gold


def written_down(folder: str | Path) -> Dict[str, Any]:
    """
    The same learner where each kind of thing has one receptor. As in the published comparison, the
    number of words it is taken to have learned is the one with the best F for each model.
    """
    talk, about, gold = real_scenes(folder)
    n_objects = 1 + max(o for _, there in talk for o in there)

    def learn(make: type) -> Dict[str, Any]:
        ear = make({"seen": n_objects}, familiar=1)
        for said, there in talk:
            ear.overhear(said, [{"seen": np.eye(n_objects)[o]} for o in there])
        meanings, forms = ear.meanings(), list(ear.words)
        best: Dict[str, Any] = {"words": (0.0, 0.0, 0.0)}
        for least in np.unique(meanings[meanings > 0]):
            links: Set[Tuple[str, int]] = {(forms[w], int(o)) for w, o in zip(*np.nonzero(meanings >= least))}
            score = _prf(len(links & gold), len(links), len(gold))
            if score[2] > best["words"][2]:
                best = {"words": score, "links": links}
        links = best.pop("links")
        found = [{k for k, o in enumerate(there) if any((w, o) in links for w in said)} for said, there in talk]
        best["about"] = _prf(sum(len(a & b) for a, b in zip(found, about)), sum(map(len, found)), sum(map(len, about)))
        best["learned"] = sorted(f"{w}={sorted(ow for ow, oo in gold if oo == o)[0]}" + ("" if (w, o) in gold else " (wrong)") for w, o in links if any(oo == o for _, oo in gold))
        return best

    ours = {"overhearer": learn(Overhearer), "takes nothing off": learn(TakesNothingOff), "trusts at once": learn(TrustsAtOnce)}
    return {"ours": ours, "published": PUBLISHED}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--talk", type=Path, help="clone of AO-CHILDES")
    ap.add_argument("--scenes", type=Path, help="clone of the recording with written-down scenes")
    ap.add_argument("--final", action="store_true", help="report on the reserved seeds and families")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    report: Dict[str, Any] = {}
    if args.scenes:
        report["written down"] = rows = written_down(args.scenes)
        for name, r in rows["ours"].items():
            print(f"{name:40s} words P R F {r['words']}  about {r['about']}")
        for name, (w, a) in PUBLISHED.items():
            print(f"{name:40s} words P R F {w}  about {a}  (published)")
    if args.talk:
        seeds = FINAL_SEEDS if args.final else DEV_SEEDS
        _talk.update(learn=read_talk(args.talk), test=read_talk(args.talk, FINAL_FAMILIES if args.final else DEV_FAMILIES))
        with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
            rows = list(pool.map(raise_and_test, [(s, name) for name in BRAINS for s in seeds]))
        columns = ("things", "qualities, met things", "qualities, new things", "sentences", "sentences, by chance", "naming")
        mean = lambda rs, k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs])))
        summary = {name: {k: mean([r for r in rows if r["brain"] == name], k) for k in columns} for name in BRAINS}
        whole = [r["after"] for r in rows if r["brain"] == "whole"]
        curve = {str(n): {k: mean([a[str(n)] for a in whole], k) for k in columns[:4]} for n in STEPS}
        for title, table in (("", summary), ("after hearing", curve)):
            print(f"{title:20s}" + "".join(f"{k:>24s}" for k in next(iter(table.values()))))
            for name, row in table.items():
                print(f"{name:20s}" + "".join(f"{100 * m:17.1f}±{100 * s:5.1f} " for m, s in row.values()))
        report.update(seeds=list(seeds), utterances=rows[0]["utterances"], summary=summary, after=curve, per_brain=rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
