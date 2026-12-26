"""
Raise one brain on the lesson photos, or ask it which words fit a photo of your own and what it says about it.

    python3 -m neurogenesis.photos.tell --raise brain.npz        # about 10 min, needs the fetched photos
    python3 -m neurogenesis.photos.tell --talk brain.npz         # then teach it to talk about photos, about 10 min more
    python3 -m neurogenesis.photos.tell --brain brain.npz my_photo.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np

from neurogenesis.photos.deep_eye import DeepEye
from neurogenesis.photos.talking import Heard, Talker, known_captions
from neurogenesis.photos.words import AnyEye, PhotoWords, common_words, said_about
from neurogenesis.world.photo_world import Shown, load, load_lessons, shrink


def raise_brain(seed: int, n_photos: int) -> Tuple[PhotoWords, DeepEye]:
    lessons = load_lessons()
    order = np.random.default_rng([seed, 0]).permutation(len(lessons))[:n_photos]
    pictures, captions = Shown(lessons.pictures, order), [lessons.captions[i] for i in order]
    vocabulary = common_words(captions)
    said = said_about(captions, vocabulary)
    eye = DeepEye(seed)
    eye.grow_up(pictures, said)
    looks = eye.look(pictures)
    words = PhotoWords(vocabulary, eye.n_cells, eye.n_active, seed)
    words.learn(looks, said)
    words.settle(looks[:2000])
    return words, eye


def tell(words: PhotoWords, eye: AnyEye, pictures: np.ndarray, n: int = 8) -> List[List[str]]:
    """The words that fit each photo most unusually well, best first."""
    return [best_words(words, fit, n) for fit in words.fits(eye.look(pictures))]


def best_words(words: PhotoWords, fit: np.ndarray, n: int = 8) -> List[str]:
    return [words.words[i] for i in np.argsort(-fit, kind="stable")[:n]]


def talker_file(brain: Path) -> Path:
    return brain.with_name(brain.stem + ".talker.npz")


def teach_to_talk(words: PhotoWords, eye: AnyEye, seed: int) -> Tuple[Talker, List[Heard], np.ndarray]:
    """Also returns the captions it heard, and how well each word fitted each photo."""
    talk = load("talk")
    heard = known_captions(talk.captions, words.words)
    used = sorted({photo for photo, _ in heard})
    fits = np.zeros((len(talk), len(words.words)), dtype=np.float32)
    fits[used] = words.fits(eye.look(talk.pictures[used]))
    return Talker.raised_on(words.words, heard, fits, seed), heard, fits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("photos", nargs="*", type=Path)
    parser.add_argument("--raise", dest="raise_to", type=Path, help="raise a brain and save it here")
    parser.add_argument("--talk", type=Path, help="teach this saved brain to talk about photos")
    parser.add_argument("--brain", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lessons", type=int, default=60000)
    args = parser.parse_args()
    if args.raise_to:
        words, eye = raise_brain(args.seed, args.lessons)
        words.save(args.raise_to, eye)
    elif args.talk or args.brain:
        words, eye = PhotoWords.load(args.talk or args.brain)
    else:
        parser.error("give --raise, --talk or --brain")
    brain = args.raise_to or args.talk or args.brain
    if args.talk:
        teach_to_talk(words, eye, args.seed)[0].save(talker_file(brain))
    if not args.photos:
        return
    talker = Talker.load(talker_file(brain)) if talker_file(brain).exists() else None
    pictures = np.stack([shrink(p.read_bytes()) for p in args.photos])
    for path, fit in zip(args.photos, words.fits(eye.look(pictures))):
        print(f"{path}: {' '.join(best_words(words, fit))}")
        if talker is not None:
            print(f"  \"{' '.join(talker.say(fit))}\"")


if __name__ == "__main__":
    main()
