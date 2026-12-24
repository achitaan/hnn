"""
Can a talking brain pick up other people's names for things it knows, and use them?

A brain raised with everything (`gpt-train --everything`) overhears the same real talk as in
`overhearing_benchmark`, in two days. It recognises what is around by itself; six of the thirty things
are unknown to it. `NameFinder` then says which words are names ("penny" for its coin), next to one
that does not mind whether the thing was just called by its name.

The brain is then asked yes-or-no questions with those names, before and after, and with its own names
for comparison. Scenes are made up from what is mentioned, so a word such as "cream" only has "ice"
around it because someone said "ice": telling them apart is easier here than in a real room.
`written_down_names` runs the same rule on the 619 utterances with real scenes.

    python3 -m neurogenesis.benchmarks.overheard_names_benchmark --talk DIR --scenes DIR
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from neurogenesis.benchmarks.overhearing_benchmark import FELT, real_scenes
from neurogenesis.brain.exploration import SENSES, Explorer
from neurogenesis.brain.overhearing import NameFinder
from neurogenesis.conversation.benchmark import QUALITIES, WORDINGS, _Bookkeeper, evaluate, raised_brain
from neurogenesis.conversation.conversation import Conversation, learn_to_converse
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.overheard_talk import THINGS, Utterance, make_scene, read_talk
from neurogenesis.world.sensory_world import CONCEPT_SPECS, EmbodiedWorld

LOOKS = 30
OFTEN = 10      # names heard at least this often on the second day count as missed when not found
_talk: List[List[Utterance]] = []


class NamedOrNot(NameFinder):
    """Links words to whatever is around, also when it was just called by its name."""

    def named(self, word: str, now: Set[str], lately: Set[str]) -> Set[str]:
        return set()


def recognised(brain: Any, seed: int) -> Dict[str, List[Optional[str]]]:
    """What the brain takes each thing for, from two glances (and touches, ...), over and over; None if new to it."""
    explorer, world, rng = Explorer(brain), EmbodiedWorld(seed=seed + 77), np.random.default_rng(seed + 5)
    out: Dict[str, List[Optional[str]]] = {}
    for thing in CONCEPT_SPECS:
        out[thing] = []
        for _ in range(LOOKS):
            using = [s for s in SENSES if s == "image" or rng.random() < FELT]
            word, strangeness = explorer.recognise([{s: getattr(sample, s) for s in using} for sample in (world.sample(thing), world.sample(thing))])
            out[thing].append(None if strangeness > explorer.NEW_ABOVE else word)
    return out


def overhear(finder: NameFinder, takes: Dict[str, List[Optional[str]]], seed: int) -> Dict[str, str]:
    rng = np.random.default_rng(seed)
    for day in np.array_split(rng.permutation(len(_talk)), 2):
        for i in day:
            scene = make_scene(_talk[i], list(CONCEPT_SPECS), rng)
            finder.overhear([u.words for u in _talk[i]], [takes[c][int(rng.integers(LOOKS))] for c in scene])
        heard = finder.heard
        finder.sleep()
    finder.heard = heard
    return finder.found


def judge(finder: NameFinder) -> Dict[str, Any]:
    right = {w: t for w, t in THINGS.items() if t in finder.own_names and w not in finder.own_names}
    to_find = [w for w in right if finder.heard[w] >= OFTEN]
    return {
        "found": dict(finder.found), "n found": len(finder.found),
        "right": float(np.mean([right.get(w) == t for w, t in finder.found.items()])) if finder.found else 0.0,
        "of those there are": float(np.mean([finder.found.get(w) == right[w] for w in to_find])),
    }


def questions(talk: Conversation, names: Dict[str, str], seed: int, which: str, own: bool, n: int = 120) -> float:
    """Share of right answers to "is the penny hard ?" and the like, in unheard wordings; `own` asks with the brain's own names."""
    right = []
    for k in range(n):
        book = _Bookkeeper(7000 * seed + k, *WORDINGS[which])
        opening = book.begin()
        name = book.pick(sorted(names))
        if names[name] not in book.scene:
            book.scene[0] = names[name]
            opening = type(opening)("scene", "i see a " + " and a ".join(book.scene) + " .", opening.right)
        thing = names[name]
        yes = book.rng.random() < 0.5
        quality = book.pick([q for q, v in book.values[thing].items() if q in QUALITIES and (v >= 0.7 if yes else v <= 0.25)])
        text = book.fill("confirm", [("the", ""), (thing if own else name, "")], q=quality)
        fresh = copy.deepcopy(talk)
        fresh.say(opening.text)
        right.append(book.confirmed(thing, quality)(fresh.say(text).text))
    return float(np.mean(right))


def run_job(job: Tuple[int, str, str]) -> Dict[str, Any]:
    seed, folder, which = job
    model = raised_brain(seed, Path(folder))
    own_names = list(model.sensory_brain.noun_word_to_slot)
    takes = recognised(model.sensory_brain, seed)
    finder, blind = NameFinder(own_names), NamedOrNot(own_names)
    overhear(finder, takes, seed)
    overhear(blind, takes, seed)
    out: Dict[str, Any] = {"seed": seed, "names": judge(finder), "names, named or not": judge(blind)}
    out["recognises"] = float(np.mean([(t == c) if c in own_names else t is None for c, ts in takes.items() for t in ts]))

    talk = learn_to_converse(model, seed)
    names = {w: t for w, t in THINGS.items() if t in own_names and w not in own_names and finder.heard[w] >= OFTEN}

    def talks() -> float:
        def start() -> Any:
            fresh = copy.deepcopy(talk)
            return lambda text: fresh.say(text).text
        return evaluate(start, seed, which, 40)["every turn"]

    out["before"] = {"asked with overheard names": questions(talk, names, seed, which, own=False), "whole conversations": talks()}
    talk.listener.other_names = dict(finder.found)
    out["after"] = {"asked with overheard names": questions(talk, names, seed, which, own=False), "whole conversations": talks()}
    out["asked with its own names"] = questions(talk, names, seed, which, own=True)
    return out


def written_down_names(folder: str | Path) -> Dict[str, Any]:
    """
    Real scenes, with no names known beforehand. There is too little talk for two days, so the same
    day is lived twice, and every utterance is a stretch of its own.
    """
    talk, _, gold = real_scenes(folder)
    out = {}
    for name, make in (("names", NameFinder), ("names, named or not", NamedOrNot)):
        finder = make()
        for _ in range(2):
            for words, things in talk:
                finder.overhear([words], things)
            finder.sleep()
        hits = len(set(finder.found.items()) & gold)
        out[name] = {"right": hits / max(len(finder.found), 1), "of those there are": hits / len(gold), "found": finder.found}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--talk", type=Path, required=True, help="clone of AO-CHILDES")
    ap.add_argument("--scenes", type=Path, help="clone of the recording with written-down scenes")
    ap.add_argument("--final", action="store_true", help="report on the reserved seeds")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    _talk.extend(read_talk(args.talk))
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_job, [(s, args.brains, "second" if args.final else "dev") for s in seeds]))
    get = {
        **{f"{which}: {k}": (lambda r, w=which, k=k: r[w][k]) for which in ("names", "names, named or not") for k in ("n found", "right", "of those there are")},
        **{f"{when}: {k}": (lambda r, w=when, k=k: r[w][k]) for when in ("before", "after") for k in ("asked with overheard names", "whole conversations")},
        "asked with its own names": lambda r: r["asked with its own names"], "recognises what is around": lambda r: r["recognises"],
    }
    summary = {k: [float(f([g(r) for r in rows])) for f in (np.mean, np.std)] for k, g in get.items()}
    for k, (m, s) in summary.items():
        print(f"{k:45s} {m:7.3f} ±{s:6.3f}")
    report: Dict[str, Any] = {"seeds": list(seeds), "summary": summary, "per_brain": rows}
    if args.scenes:
        report["written down"] = written_down_names(args.scenes)
        for k, v in report["written down"].items():
            print(f"real scenes, {k:32s} right {v['right']:.3f}, of those there are {v['of those there are']:.3f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
