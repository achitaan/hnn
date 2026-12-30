"""
Real photos with sentences people wrote about them (MS COCO 2017).

Every photo comes with five captions by different people. Which objects are in it is known too,
from COCO's own markings, but that is only for marking tests: no lesson may use `objects`.

The photos are shrunk to 96x96 while they are fetched and are never part of the repository: they
belong to the people who took them (Flickr, various Creative Commons licences). The captions and
markings are by the COCO consortium (CC BY 4.0).

    python3 -m neurogenesis.world.photo_world --photos 20000    # 250 MB of captions, then the photos one by one
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SOURCE = "https://s3.amazonaws.com/images.cocodataset.org"
CAPTIONS = "annotations_trainval2017.zip"
HOME = Path.home() / ".cache" / "neurogenesis" / "photos"
SIDE = 96
SPLITS = ("lessons", "talk", "more", "fresh", "dev", "final")


def words_of(sentence: str) -> List[str]:
    return re.findall(r"[a-z]+", sentence.lower().replace("'s", " "))


@dataclass
class Photos:
    pictures: np.ndarray              # (n, SIDE, SIDE, 3), uint8
    captions: List[List[str]]
    objects: np.ndarray               # (n, kinds), whether each kind is there. Only for marking tests
    kinds: Tuple[str, ...]

    def __len__(self) -> int:
        return len(self.pictures)

    def pick(self, which: Sequence[int]) -> "Photos":
        which = np.asarray(which)
        return Photos(self.pictures[which], [self.captions[i] for i in which], self.objects[which], self.kinds)


def _check_split_ids(home: Path, planned: Optional[Dict[str, List[int]]] = None) -> None:
    """Check only the small ID arrays, including caches written by earlier versions."""
    seen = set()
    for name in SPLITS:
        file = home / f"{name}.npz"
        requested = (planned or {}).get(name)
        if file.exists():
            with np.load(file, allow_pickle=False) as data:
                if "ids" not in data.files:
                    raise ValueError(f"Cannot verify photo split {file} without image IDs")
                ids = set(data["ids"].tolist())
        else:
            ids = set(requested or ())
        # Failed downloads may leave a subset of the requested photos.
        if requested and not ids.issubset(requested):
            raise ValueError(f"Cached photo split {file} conflicts with the requested sizes or seed. "
                             "Use the original settings or prepare a separate cache with --home.")
        if not ids.isdisjoint(seen):
            raise ValueError(f"Photo splits overlap in {home}. Check {file.name} before training or scoring.")
        seen.update(ids)


def load(split: str, home: Path = HOME) -> Photos:
    """
    `lessons`, `talk` and `more` (all from COCO's training photos, `talk` for learning to speak about photos
    whose words were not learned from them, `more` for further lessons, `fresh` for the final test of talking about photos and for nothing else),
    `dev` or `final` (two halves of its validation photos; `final` has been used for five rounds of scoring).
    """
    file = home / f"{split}.npz"
    if not file.exists():
        raise FileNotFoundError(f"{file} is missing; run python3 -m neurogenesis.world.photo_world first")
    _check_split_ids(home)
    with np.load(file, allow_pickle=False) as d:
        captions = json.loads(str(d["captions"]))
        return Photos(d["pictures"], captions, d["objects"], tuple(str(k) for k in d["kinds"]))


class Shown:
    """Pictures in a certain order, copied only a slice at a time (all of them take gigabytes)."""

    def __init__(self, pictures: np.ndarray, order: np.ndarray):
        self.pictures, self.order = pictures, order

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, part: slice) -> np.ndarray:
        return self.pictures[self.order[part]]


@lru_cache(maxsize=1)
def load_lessons(home: Path = HOME) -> Photos:
    """All photos words are learned from. Kept, so that processes started afterwards share them."""
    a, b = load("lessons", home), load("more", home)
    return Photos(np.concatenate([a.pictures, b.pictures]), a.captions + b.captions, np.concatenate([a.objects, b.objects]), a.kinds)


def shrink(file: bytes) -> np.ndarray:
    """A photo file as the brain gets it: the whole photo squeezed into a small square."""
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(file)) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((SIDE, SIDE), Image.Resampling.BOX, reducing_gap=2.0))


def _fetch(url: str) -> Optional[np.ndarray]:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                raw = r.read()
            break
        except OSError:
            time.sleep(2 ** attempt)
    else:
        return None
    return shrink(raw)


def prepare(n_lessons: int, n_talk: int, n_more: int = 0, n_fresh: int = 0, home: Path = HOME, seed: int = 0, workers: int = 32) -> None:
    if min(n_lessons, n_talk, n_more, n_fresh) < 0:
        raise ValueError("Photo split sizes must be nonnegative")
    home.mkdir(parents=True, exist_ok=True)
    if not (home / CAPTIONS).exists():
        partial = home / (CAPTIONS + ".part")
        urllib.request.urlretrieve(f"{SOURCE}/annotations/{CAPTIONS}", partial)
        partial.rename(home / CAPTIONS)
    rng = np.random.default_rng(seed)
    with zipfile.ZipFile(home / CAPTIONS) as z, ProcessPoolExecutor(workers) as pool:
        for part in ("val2017", "train2017"):
            said: Dict[int, List[str]] = {}
            for a in json.loads(z.read(f"annotations/captions_{part}.json"))["annotations"]:
                said.setdefault(a["image_id"], []).append(a["caption"].strip())
            marked = json.loads(z.read(f"annotations/instances_{part}.json"))
            column = {c["id"]: i for i, c in enumerate(marked["categories"])}
            kinds = [c["name"] for c in marked["categories"]]
            order = [int(i) for i in rng.permutation(sorted(said))]
            if part == "train2017":
                talk, more = n_lessons + n_talk, n_lessons + n_talk + n_more
                splits = {"lessons": order[:n_lessons], "talk": order[n_lessons:talk], "more": order[talk:more], "fresh": order[more:more + n_fresh]}
            else:
                splits = {"dev": order[:2500], "final": order[2500:]}
            _check_split_ids(home, splits)
            for split, ids in splits.items():
                if not ids or (home / f"{split}.npz").exists():
                    continue
                row = {p: i for i, p in enumerate(ids)}
                objects = np.zeros((len(ids), len(kinds)), dtype=bool)
                for a in marked["annotations"]:
                    if a["image_id"] in row:
                        objects[row[a["image_id"]], column[a["category_id"]]] = True
                pictures = list(pool.map(_fetch, [f"{SOURCE}/{part}/{p:012d}.jpg" for p in ids], chunksize=16))
                got = [i for i, p in enumerate(pictures) if p is not None]
                np.savez(home / f"{split}.npz", pictures=np.stack([pictures[i] for i in got]), objects=objects[got],
                         captions=json.dumps([said[ids[i]] for i in got]), kinds=np.array(kinds), ids=np.array([ids[i] for i in got]))
                print(f"{split}: {len(got)} of {len(ids)} photos", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--photos", type=int, default=20000, help="photos for lessons")
    parser.add_argument("--talk", type=int, default=20000, help="more photos, for learning to speak about them")
    parser.add_argument("--more", type=int, default=40000, help="and more photos for lessons")
    parser.add_argument("--fresh", type=int, default=5000, help="and photos for the final test of talking about photos")
    parser.add_argument("--home", type=Path, default=HOME)
    args = parser.parse_args()
    prepare(args.photos, args.talk, args.more, args.fresh, args.home)
