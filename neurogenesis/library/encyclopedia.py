"""
A library to look things up in: an offline copy of Simple English Wikipedia, and a word search over it.

This is a tool, like the thermometer, and no part of the brain: ordinary search code (BM25), with nothing learned
in it. The brain hands it words and gets back passages, and is told how many passages hold a word. Which words to
search with, which passage and which words in it answer the question is up to the brain (`reading.py`).

The copy (Wikimedia's dump of 1 November 2023, CC BY-SA 4.0) is downloaded on first use to `~/.cache/neurogenesis`
and must not be committed. Building the index takes a few minutes, once.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

CACHE = Path.home() / ".cache" / "neurogenesis" / "library"
SOURCE = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.simple/train-00000-of-00001.parquet"
LONGEST = 90       # words in a passage, about
_WORD = re.compile(r"[A-Za-z0-9]+(?:'[a-z]+)?|[^\sA-Za-z0-9]")

# Words so common that a search for them finds everything
COMMON = frozenset("""a an the of in on at to for from by with about as into than and or but if then that this these those it its he she they them his her their
i you we my your our me us is are was were be been being am do does did done have has had can could will would shall should may might must not no so such there here
what which who whom whose when where why how many much very also just s t""".split())


def stem(word: str) -> str:
    """The word without its commonest endings, so that "planets" finds "planet"."""
    w = word.lower().split("'")[0]
    if len(w) <= 3 or w[0].isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith(("sses", "shes", "ches", "xes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    for ending in ("ing", "ed"):
        if w.endswith(ending) and len(w) - len(ending) >= 3 and re.search("[aeiouy]", w[:-len(ending)]):
            w = w[:-len(ending)]
            if w[-1] == w[-2] and w[-1] not in "lsz":
                w = w[:-1]
            break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


def words_in(text: str) -> List[str]:
    return _WORD.findall(text)


def keys(words: Iterable[str]) -> List[str]:
    """What a search goes by: stems of the words that are not too common."""
    return [stem(w) for w in words if w[0].isalnum() and w.lower() not in COMMON]


class Passage(NamedTuple):
    number: int
    title: str
    text: str


def _passages(article: Tuple[str, str]) -> List[Tuple[str, str]]:
    title, text = article
    out: List[Tuple[str, str]] = []
    held: List[str] = []
    n = 0
    text = re.split(r"\n(?:References|Other websites|Related pages|Notes|Sources|Further reading|More reading|Gallery)\s*\n", text)[0]
    for line in text.split("\n"):
        line = line.strip()
        if len(line.split()) < 4:
            continue
        for sentence in re.split(r"(?<=[a-z0-9\)\"][.!?]) +(?=[A-Z\"])", line):
            k = len(sentence.split())
            if held and n + k > LONGEST:
                out.append((title, " ".join(held)))
                held, n = [], 0
            held.append(" ".join(sentence.split()[:3 * LONGEST]))
            n += k
    if held:
        out.append((title, " ".join(held)))
    return out


def _count(articles: Sequence[Tuple[str, str]]) -> List[Tuple[str, str, Dict[str, int], int]]:
    out = []
    for article in articles:
        for title, text in _passages(article):
            found = keys(words_in(text))
            named = keys(words_in(title))
            out.append((title, text, dict(Counter(found + named)), len(found) + len(named)))
    return out


def build(folder: Path = CACHE, source: Optional[Path] = None, workers: int = 4) -> None:
    """Download the encyclopedia and make the index."""
    import pyarrow.parquet as parquet

    folder.mkdir(parents=True, exist_ok=True)
    raw = source or folder / "simple.parquet"
    if not raw.exists():
        urllib.request.urlretrieve(SOURCE, raw)
    table = parquet.read_table(raw, columns=["title", "text"])
    articles = list(zip(table["title"].to_pylist(), table["text"].to_pylist()))
    write([articles[i:i + 2000] for i in range(0, len(articles), 2000)], folder, workers)


def write(parts: Sequence[Sequence[Tuple[str, str]]], folder: Path, workers: int = 4) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    vocabulary: Dict[str, int] = {}
    where: List[np.ndarray] = []
    which: List[np.ndarray] = []
    times: List[np.ndarray] = []
    lengths: List[int] = []
    starts = [0]
    with open(folder / "passages.jsonl", "wb") as f, ProcessPoolExecutor(workers) as pool:
        for part in pool.map(_count, parts):
            for title, text, counts, n in part:
                f.write(json.dumps([title, text], ensure_ascii=False).encode() + b"\n")
                starts.append(f.tell())
                ids = np.fromiter((vocabulary.setdefault(k, len(vocabulary)) for k in counts), np.int32, len(counts))
                which.append(ids)
                where.append(np.full(len(ids), len(lengths), np.int32))
                times.append(np.fromiter(counts.values(), np.float32, len(counts)))
                lengths.append(n)
    w, p, c = np.concatenate(which), np.concatenate(where), np.concatenate(times)
    size = np.asarray(lengths, np.float32)
    held = np.bincount(w, minlength=len(vocabulary))
    rare = np.log(1 + (len(size) - held + 0.5) / (held + 0.5))
    worth = (rare[w] * c * 2.0 / (c + 1.0 * (0.4 + 0.6 * size[p] / size.mean()))).astype(np.float32)     # BM25, k1 = 1, b = 0.6
    order = np.argsort(w, kind="stable")
    np.save(folder / "where.npy", p[order])
    np.save(folder / "worth.npy", worth[order])
    np.save(folder / "from.npy", np.concatenate([[0], np.cumsum(held)]))
    np.save(folder / "starts.npy", np.asarray(starts))
    (folder / "vocabulary.json").write_text(json.dumps(list(vocabulary)))


class Encyclopedia:
    def __init__(self, folder: Path = CACHE):
        if not (folder / "vocabulary.json").exists():
            build(folder)
        self.folder = folder
        self.number = {w: i for i, w in enumerate(json.loads((folder / "vocabulary.json").read_text()))}
        self._where, self._worth = (np.load(folder / f"{n}.npy", mmap_mode="r") for n in ("where", "worth"))
        self._from, self._starts = np.load(folder / "from.npy"), np.load(folder / "starts.npy")
        self._text = open(folder / "passages.jsonl", "rb")
        self.searches = 0

    def __len__(self) -> int:
        return len(self._starts) - 1

    def __getitem__(self, number: int) -> Passage:
        self._text.seek(self._starts[number])
        return Passage(int(number), *json.loads(self._text.readline()))

    def _holding(self, key: str) -> np.ndarray:
        i = self.number.get(key)
        return self._where[self._from[i]:self._from[i + 1]] if i is not None else np.zeros(0, np.int32)

    def count(self, *words: str) -> int:
        """How many passages hold all these words."""
        found: Optional[np.ndarray] = None
        for key in {stem(w) for w in words}:
            here = self._holding(key)
            found = here if found is None else found[np.isin(found, here, assume_unique=True)]
        return 0 if found is None else len(found)

    def rarity(self, word: str) -> float:
        """How much a word narrows a search down: 0 if every passage held it, about 14 if one does or none."""
        return float(np.log(1 + len(self) / (len(self._holding(stem(word))) + 1.0)))

    def search(self, words: Sequence[str], n: int = 10, weights: Optional[Sequence[float]] = None) -> List[Tuple[int, float]]:
        """The numbers of the passages that fit the words best, with how well they fit."""
        self.searches += 1
        score = np.zeros(len(self), np.float32)
        weigh: Dict[str, float] = {}
        for i, w in enumerate(words):
            if w[0].isalnum() and w.lower() not in COMMON:
                weigh[stem(w)] = max(weigh.get(stem(w), 0.0), 1.0 if weights is None else weights[i])
        for key, much in weigh.items():
            i = self.number.get(key)
            if i is not None and much > 0:
                at = slice(self._from[i], self._from[i + 1])
                score[self._where[at]] += much * self._worth[at]
        n = min(n, len(score))
        best = np.argpartition(-score, n - 1)[:n]
        best = best[np.argsort(-score[best], kind="stable")]
        return [(int(i), float(score[i])) for i in best if score[i] > 0]
