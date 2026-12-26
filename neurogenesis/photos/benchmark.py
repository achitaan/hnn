"""
Learning words from real photos: naming and caption matching on photos never seen before.

Every brain grows its own eye, then goes once through the lesson photos in its own order, hearing
the captions. It is never told which objects are in a photo. Then, on held-out photos:

  name        a thing (one of COCO's kinds) that is there, against nine that are not; each kind
              equally often, so that it does not help to know which things are common
  photo_has   a photo with that thing against one without it (0.5 is guessing)
  caption     the photo's own caption, against nine or 99 of other photos
  photo       the photo a caption belongs to, against nine or 99 others
  first_word  whether the word that fits most unusually well was used by any of five people about
              this photo; `first_word_luck` is how often it was used about other photos

    after        the deep eye: three sheets of cells, the last one tuned to what sets words apart
    one_sheet    the eye before it, which looks at the whole photo and then closer at its parts
    whole_only   that eye without looking closer
    first_eye    the receptors the brain had at first
    mismatched   the deep eye, with every photo's captions swapped for another photo's

All of them get the same lessons.

Seeds follow `fair_benchmark`. DEV_SEEDS are tested on COCO's `dev` half, FINAL_SEEDS on `final`.

    python3 -m neurogenesis.world.photo_world        # fetch the photos first
    python3 -m neurogenesis.photos.benchmark --final --out results/photos_final.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one process per core instead

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.photos.deep_eye import DeepEye
from neurogenesis.photos.eye import Eye, FirstEye
from neurogenesis.photos.words import PhotoWords, common_words, said_about
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.photo_world import Photos, Shown, load, load_lessons

CONDITIONS = ("after", "one_sheet", "whole_only", "first_eye", "mismatched")


def raise_eye(seed: int, condition: str, pictures: Shown, said: np.ndarray):
    if condition in ("after", "mismatched"):
        eye = DeepEye(seed)
        eye.grow_up(pictures, said)
        return eye
    eye = FirstEye() if condition == "first_eye" else Eye(seed, n_close=0 if condition == "whole_only" else 100)
    eye.grow_up(pictures[:3000])
    return eye


def ranks_above(right: float, others: np.ndarray, rng: np.random.Generator) -> bool:
    """Whether the right one wins; ties are drawn by lot."""
    best = others.max()
    if right != best:
        return bool(right > best)
    return bool(rng.random() < 1.0 / (1 + (others == best).sum()))


def measure(fit: np.ndarray, words: PhotoWords, test: Photos, seed: int) -> Tuple[Dict[str, float], Dict[str, Any]]:
    rng = np.random.default_rng([seed, 3])
    out: Dict[str, float] = {}
    kinds = [k for k, name in enumerate(test.kinds) if name in words.index and test.objects[:, k].sum() >= 5]
    there = test.objects[:, kinds]
    seen = fit[:, [words.index[test.kinds[k]] for k in kinds]]
    named: List[bool] = []
    by_kind: Dict[str, Dict[str, float]] = {}
    for j, k in enumerate(kinds):
        with_it, without = np.flatnonzero(there[:, j]), np.flatnonzero(~there[:, j])
        mine = []
        for i in rng.choice(with_it, 100):
            others = rng.choice(np.flatnonzero(~there[i]), 9, replace=False)
            mine.append(ranks_above(seen[i, j], seen[i, others], rng))
        named += mine
        by_kind[test.kinds[k]] = {"name": float(np.mean(mine)), "photo_has": _auc(seen[with_it, j], seen[without, j])}
    out["name_1_of_10"] = float(np.mean(named))
    out["photo_has_it"] = float(np.mean([v["photo_has"] for v in by_kind.values()]))

    heard = said_about([c[:1] for c in test.captions], words.words).astype(float)
    match = fit @ (heard / np.sqrt(np.maximum(heard.sum(1, keepdims=True), 1))).T   # photos by captions
    n = len(test)
    for m in (10, 100):
        caption, photo = [], []
        for i in range(n):
            others = rng.choice(n - 1, m - 1, replace=False)
            others += others >= i
            caption.append(ranks_above(match[i, i], match[i, others], rng))
            photo.append(ranks_above(match[i, i], match[others, i], rng))
        out[f"caption_1_of_{m}"], out[f"photo_1_of_{m}"] = float(np.mean(caption)), float(np.mean(photo))

    used = said_about(test.captions, words.words)
    first = fit.argmax(1)
    out["first_word"] = float(used[np.arange(n), first].mean())
    out["first_word_luck"] = float(used[:, first].mean())
    by_word = {w: _auc(fit[used[:, i], i], fit[~used[:, i], i]) for i, w in enumerate(words.words)
               if 20 <= used[:, i].sum() <= n - 20}
    return out, {"kinds": by_kind, "words": by_word}


def _auc(yes: np.ndarray, no: np.ndarray) -> float:
    no = np.sort(no)
    return float((np.searchsorted(no, yes, "left") + np.searchsorted(no, yes, "right")).mean() / (2 * len(no)))


def run_seed(seed: int, condition: str, final: bool, n_photos: int, halfway: Sequence[int] = (), keep: Optional[Path] = None) -> Dict[str, Any]:
    begun = time.time()
    lessons, test = load_lessons(), load("final" if final else "dev")
    order = np.random.default_rng([seed, 0]).permutation(len(lessons))[:n_photos]
    pictures, captions = Shown(lessons.pictures, order), [lessons.captions[i] for i in order]
    vocabulary = common_words(captions)
    if condition == "mismatched":
        captions = captions[1:] + captions[:1]
    said = said_about(captions, vocabulary)
    eye = raise_eye(seed, condition, pictures, said)
    looks = np.concatenate([eye.look(pictures[i:i + 1000]) for i in range(0, len(pictures), 1000)])
    test_looks = eye.look(test.pictures)
    words = PhotoWords(vocabulary, eye.n_cells, eye.n_active, seed)
    grown = time.time()
    curve, done = {}, 0
    for stop in [*halfway, len(looks)]:
        words.learn(looks, said, done, stop)
        done = stop
        words.settle(looks[:2000])
        scores, details = measure(words.fits(test_looks), words, test, seed)
        curve[stop] = scores
    if keep:
        words.save(keep / f"{condition}{seed}.npz", eye)
    return {"seed": seed, "condition": condition, "photos": len(looks), "words": len(words.words), "scores": scores,
            **({"on_the_way": curve} if halfway else {}), "details": details,
            "dales_law": words.net.verify_dales_law(), "seconds": {"eye": grown - begun, "all": time.time() - begun}}


def summarise(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for condition in dict.fromkeys(r["condition"] for r in runs):
        mine = [r["scores"] for r in runs if r["condition"] == condition]
        out[condition] = {"brains": len(mine), **{k: {"mean": float(np.mean([s[k] for s in mine])), "std": float(np.std([s[k] for s in mine], ddof=1)) if len(mine) > 1 else 0.0}
                                                  for k in mine[0]}}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--conditions", nargs="*", default=list(CONDITIONS), choices=CONDITIONS)
    parser.add_argument("--photos", type=int, default=60000)
    parser.add_argument("--halfway", type=int, nargs="*", default=[], help="also test after this many photos")
    parser.add_argument("--keep", type=Path, help="save every brain in this folder")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    runs: List[Dict[str, Any]] = []
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=True)
    load_lessons()       # before the workers start, so that they share it
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run_seed, s, c, args.final, args.photos, args.halfway, args.keep) for c in args.conditions for s in seeds]
        for job in as_completed(jobs):
            r = job.result()
            runs.append(r)
            print(r["condition"], r["seed"], {k: round(v, 3) for k, v in r["scores"].items()}, f"{r['seconds']['all']:.0f} s", flush=True)
            if args.out:
                runs.sort(key=lambda r: (CONDITIONS.index(r["condition"]), r["seed"]))
                args.out.write_text(json.dumps({"summary": summarise(runs), "runs": runs}, indent=1))
    for condition, row in summarise(runs).items():
        print(condition, row["brains"], {k: f"{v['mean']:.3f}±{v['std']:.3f}" for k, v in row.items() if k != "brains"})


if __name__ == "__main__":
    main()
