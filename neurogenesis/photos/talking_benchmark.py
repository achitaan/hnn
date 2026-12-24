"""
Sentences about photos never seen before: do they fit, are they grammatical, are they its own?

Every brain learns words from the `lessons` photos (`PhotoWords`) and then sentences from the known-word
captions of the `talk` photos (`Talker`). On held-out photos these say something about each:

  own         the brain, looking
  blind       the same brain without sight: always the same sentence
  most_alike  the caption it heard with the photo that is most like this one to it, word for word
  person      one of the five people who described the photo

and each is compared with the captions of the other four people:

  cider         how much of the wording is shared, with rare wording counting more (CIDEr-D, 0 to 10)
  content       share of its words, little ones left out, that any of the four used
  content_luck  the same for the captions of another photo
  grammatical   link-grammar can parse it, by itself or after "this is", "there is" or "there are" (needs link-parser)
  own_words     share of sentences that no caption it heard was

    python3 -m neurogenesis.photos.talking_benchmark --final --out results/photo_sentences_final.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one process per core instead

import argparse
import json
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.photos.talking import most_alike
from neurogenesis.photos.tell import raise_brain, teach_to_talk
from neurogenesis.photos.words import PhotoWords
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.photo_world import load, load_lessons, words_of

LITTLE = frozenset(
    "a an the is are was were be been being of to in on at by with and or for from that this there it its his her their "
    "he she they them has have having as into near next front top up down out off over under while through around behind "
    "very some other each one two three four several many all who which".split())


def _pieces(words: Sequence[str]) -> Counter:
    return Counter(tuple(words[i:i + n]) for n in range(1, 5) for i in range(len(words) - n + 1))


class Closeness:
    """CIDEr-D (Vedantam et al. 2015) against the captions of a set of photos."""

    def __init__(self, captions: Sequence[Sequence[Sequence[str]]]):
        pieces = [[_pieces(c) for c in photo] for photo in captions]
        self.photos_with = Counter(p for photo in pieces for p in set().union(*photo))
        self.n = np.log(len(captions))
        self.people = [[(self._weigh(p), len(c)) for p, c in zip(photo, said)] for photo, said in zip(pieces, captions)]

    def _weigh(self, pieces: Counter) -> Tuple[List[Dict[tuple, float]], List[float]]:
        out: List[Dict[tuple, float]] = [{}, {}, {}, {}]
        for p, k in pieces.items():
            out[len(p) - 1][p] = k * (self.n - np.log(max(1, self.photos_with[p])))
        return out, [float(np.sqrt(sum(x * x for x in d.values()))) for d in out]

    def __call__(self, words: Sequence[str], photo: int) -> float:
        mine, size = self._weigh(_pieces(words))
        total = 0.0
        for (theirs, their_size), length in self.people[photo]:
            for n in range(4):
                if size[n] and their_size[n]:
                    shared = sum(min(x, theirs[n].get(p, 0.0)) * theirs[n].get(p, 0.0) for p, x in mine[n].items())
                    total += shared / (size[n] * their_size[n]) * np.exp(-(len(words) - length) ** 2 / 72)
        return float(10 * total / 4 / len(self.people[photo]))


def grammatical(sentences: Sequence[Sequence[str]]) -> Optional[List[bool]]:
    """link-grammar's verdicts, or None where it is not installed. Most captions are no whole sentence, so they may follow "this is"."""
    if shutil.which("link-parser") is None:
        return None

    def parsed(lines: Sequence[str]) -> List[bool]:
        told = "\n".join(["!graphics=0", "!null=0", "!limit=100", *lines]) + "\n"
        said = subprocess.run(["link-parser", "en"], input=told, capture_output=True, text=True, timeout=600).stdout
        out = [line.startswith("Found") for line in said.splitlines() if line.startswith(("Found", "No complete"))]
        if len(out) != len(lines):      # it lost count: ask one by one
            return [False] if len(lines) == 1 else [v for line in lines for v in parsed([line])]
        return out

    ok = np.zeros(len(sentences), dtype=bool)
    for before in ("", "this is ", "there is ", "there are "):
        for i in range(0, len(sentences), 50):
            ok[i:i + 50] |= parsed([before + (" ".join(s) or "nothing said") + "." for s in sentences[i:i + 50]])
    return [bool(o and s) for o, s in zip(ok, sentences)]


def score(said: Sequence[Sequence[str]], others: Sequence[Sequence[Sequence[str]]], close: Closeness, heard: set) -> Dict[str, float]:
    used = [{w for c in photo for w in c} for photo in others]
    content = [[w for w in s if w not in LITTLE] for s in said]
    share = lambda where: float(np.mean([w in u for c, u in zip(content, where) for w in c]))
    out = {
        "cider": float(np.mean([close(s, i) for i, s in enumerate(said)])), "content": share(used), "content_luck": share(used[1:] + used[:1]),
        "own_words": float(np.mean([tuple(s) not in heard for s in said])), "different": len({tuple(s) for s in said}) / len(said),
        "length": float(np.mean([len(s) for s in said])),
    }
    parses = grammatical(said)
    if parses is not None:
        out["grammatical"] = float(np.mean(parses))
        # Counting only sentences that are its own as well
        fresh = [p for p, s in zip(parses, said) if tuple(s) not in heard]
        out["grammatical_own"] = float(np.mean(fresh)) if fresh else 0.0
    return out


def run_seed(seed: int, final: bool, n_photos: int, n_test: int, brains: Optional[Path] = None) -> Dict[str, Any]:
    begun = time.time()
    words, eye = PhotoWords.load(brains / f"after{seed}.npz") if brains else raise_brain(seed, n_photos)
    test = load("final" if final else "dev").pick(range(n_test))
    talker, heard, fits = teach_to_talk(words, eye, seed)
    test_fits = words.fits(eye.look(test.pictures))
    people = [[words_of(c) for c in photo] for photo in test.captions]
    others = [photo[1:] for photo in people]
    close, known = Closeness(others), {s for _, s in heard}
    said = {
        "own": [talker.say(f) for f in test_fits], "blind": [talker.say(np.zeros(len(words.words)))] * len(test),
        "most_alike": [most_alike(f, fits, heard) for f in test_fits], "person": [photo[0] for photo in people],
    }
    return {
        "seed": seed, "captions_heard": len(heard), "cells": len(talker.cells), "dales_law": talker.net.verify_dales_law(),
        "scores": {who: score(s, others, close, known) for who, s in said.items()},
        "examples": [{who: " ".join(s[i]) for who, s in said.items()} for i in range(20)], "seconds": time.time() - begun,
    }


def summarise(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for who, scores in runs[0]["scores"].items():
        out[who] = {}
        for k in scores:
            v = [r["scores"][who][k] for r in runs]
            out[who][k] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--photos", type=int, default=60000, help="photos to learn words from")
    parser.add_argument("--brains", type=Path, help="brains that `photos.benchmark --keep` saved here, instead of raising them again")
    parser.add_argument("--test", type=int, default=1000, help="photos to talk about")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    runs: List[Dict[str, Any]] = []
    if not args.brains:
        load_lessons()       # before the workers start, so that they share it
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run_seed, s, args.final, args.photos, args.test, args.brains) for s in args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)]
        for job in as_completed(jobs):
            runs.append(job.result())
            runs.sort(key=lambda r: r["seed"])
            print(job.result()["seed"], f"{job.result()['seconds']:.0f} s", {k: round(v, 3) for k, v in job.result()["scores"]["own"].items()}, flush=True)
            if args.out:
                args.out.write_text(json.dumps({"summary": summarise(runs), "runs": runs}, indent=1))
    for who, row in summarise(runs).items():
        print(who, {k: f"{v['mean']:.3f}±{v['std']:.3f}" for k, v in row.items()})


if __name__ == "__main__":
    main()
