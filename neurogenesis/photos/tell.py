"""
Raise one brain on the lesson photos, or ask it which words fit a photo of your own.

    python3 -m neurogenesis.photos.tell --raise brain.npz        # about 10 min, needs the fetched photos
    python3 -m neurogenesis.photos.tell --brain brain.npz my_photo.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np

from neurogenesis.photos.eye import Eye
from neurogenesis.photos.words import PhotoWords, common_words, said_about
from neurogenesis.world.photo_world import load, shrink


def raise_brain(seed: int, n_photos: int):
    lessons = load("lessons")
    order = np.random.default_rng([seed, 0]).permutation(len(lessons))[:n_photos]
    eye = Eye(seed)
    eye.grow_up(lessons.pictures[np.sort(order[:3000])])
    looks = eye.look(lessons.pictures[order])
    captions = [lessons.captions[i] for i in order]
    words = PhotoWords(common_words(captions), eye.n_cells, eye.n_active, seed)
    words.learn(looks, said_about(captions, words))
    words.settle(looks[:500])
    return words, eye


def tell(words: PhotoWords, eye: Eye, pictures: np.ndarray, n: int = 8) -> List[List[str]]:
    """The words that fit each photo most unusually well, best first."""
    return [[words.words[i] for i in np.argsort(-fit, kind="stable")[:n]] for fit in words.fits(eye.look(pictures))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("photos", nargs="*", type=Path)
    parser.add_argument("--raise", dest="raise_to", type=Path, help="raise a brain and save it here")
    parser.add_argument("--brain", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lessons", type=int, default=20000)
    args = parser.parse_args()
    if args.raise_to:
        words, eye = raise_brain(args.seed, args.lessons)
        words.save(args.raise_to, eye)
    elif args.brain:
        words, eye = PhotoWords.load(args.brain)
    else:
        parser.error("give --raise or --brain")
    for path, said in zip(args.photos, tell(words, eye, np.stack([shrink(p.read_bytes()) for p in args.photos])) if args.photos else []):
        print(f"{path}: {' '.join(said)}")


if __name__ == "__main__":
    main()
