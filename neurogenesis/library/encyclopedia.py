"""
A library to look things up in: an offline copy of Simple English Wikipedia, and a word search over it.

This is a tool, like the thermometer, and no part of the brain: ordinary search code (BM25), with nothing learned
in it. The brain hands it words and gets back passages, and is told how many passages hold a word. Which words to
search with, which passage and which words in it answer the question is up to the brain (`reading.py`).

The copy (Wikimedia's dump of 1 November 2023, CC BY-SA 4.0) is downloaded on first use to `~/.cache/neurogenesis`
and must not be committed. Building the index takes a few minutes, once.
"""

from __future__ import annotations

import io
import itertools
import json
import re
import urllib.request
import zipfile
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

CACHE = Path.home() / ".cache" / "neurogenesis" / "library"
MORE_BOOKS = [CACHE / "large", CACHE / "science", CACHE]      # in the order they are used
SOURCE = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.simple/train-00000-of-00001.parquet"
LARGE_SOURCE = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-{:05d}-of-{:05d}.parquet"
LARGE_FILES, LONG_ARTICLE, BEGINNING = 41, 3000, 6      # letters an article must have, passages that are kept of it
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


Row = Tuple[str, str, List[str]]       # title, text and search keys of a passage


def _article_rows(articles: Sequence[Tuple[str, str]]) -> List[Row]:
    return [(title, text, keys(words_in(text)) + keys(words_in(title))) for article in articles for title, text in _passages(article)]


def _beginning_rows(articles: Sequence[Tuple[str, str]]) -> List[Row]:
    return [row for article in articles for row in _article_rows([article])[:BEGINNING]]


def _sentence_rows(sentences: Sequence[str]) -> List[Row]:
    rows = [("", s.strip(), keys(words_in(s.strip()))) for s in sentences]
    return [r for r in rows if len(r[2]) >= 3]


def build(folder: Path = CACHE, workers: int = 3) -> None:
    """Download the encyclopedia and make the index."""
    import pyarrow.parquet as parquet

    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / "simple.parquet"
    if not raw.exists():
        urllib.request.urlretrieve(SOURCE, raw)
    table = parquet.read_table(raw, columns=["title", "text"])
    articles = list(zip(table["title"].to_pylist(), table["text"].to_pylist()))
    with ProcessPoolExecutor(workers) as pool:
        write(pool.map(_article_rows, [articles[i:i + 2000] for i in range(0, len(articles), 2000)]), folder)


def build_science(folder: Path = CACHE / "science", workers: int = 3) -> None:
    """
    The same for the ARC corpus, 14 million sentences about science from the web, which its makers gathered for these very
    school tests (without the questions). About 7 minutes, 3 GB on disk.
    """
    from neurogenesis.library.questions import arc_file

    def blocks(n: int = 12500) -> Iterator[List[str]]:
        with zipfile.ZipFile(arc_file()) as z, io.TextIOWrapper(z.open("ARC-V1-Feb2018-2/ARC_Corpus.txt"), encoding="utf8", errors="replace") as f:
            while block := list(itertools.islice(f, n)):
                yield block

    def rows() -> Iterator[List[Row]]:
        seen: Set[int] = set()        # many sentences are there several times
        lines = blocks()
        with ProcessPoolExecutor(workers) as pool:
            while some := list(itertools.islice(lines, 16)):
                for part in pool.map(_sentence_rows, some):
                    new = [r for r in part if not (hash(r[1]) in seen or seen.add(hash(r[1])))]
                    yield new

    write(rows(), folder)


def build_large(folder: Path = CACHE / "large", workers: int = 3) -> None:
    """
    The beginnings of the longer articles of the full English Wikipedia (CC BY-SA 4.0), up to `BEGINNING` passages each.
    Its 41 files (12 GB) are fetched one by one and thrown away again. About an hour, 14 GB on disk.
    """
    import pyarrow.parquet as parquet

    def rows() -> Iterator[List[Row]]:
        with ProcessPoolExecutor(workers) as pool:
            for n in range(LARGE_FILES):
                raw = folder / "part.parquet"
                urllib.request.urlretrieve(LARGE_SOURCE.format(n, LARGE_FILES), raw)
                chunks = ([(t, x[:BEGINNING * 1000]) for t, x in zip(b["title"].to_pylist(), b["text"].to_pylist()) if len(x) >= LONG_ARTICLE]
                          for b in parquet.ParquetFile(raw).iter_batches(4000, columns=["title", "text"]))
                while some := list(itertools.islice(chunks, 2 * workers)):
                    yield from pool.map(_beginning_rows, some)
                raw.unlink()

    folder.mkdir(parents=True, exist_ok=True)
    write(rows(), folder)


def write(parts: Iterable[Sequence[Row]], folder: Path) -> None:
    """The passages, and for every key which passages hold it and how much that says there (BM25, k1 = 1, b = 0.6)."""
    folder.mkdir(parents=True, exist_ok=True)
    vocabulary: Dict[str, int] = {}
    blocks: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []       # key, passage, times
    lengths, starts, n = array("H"), array("q", [0]), 0
    with open(folder / "passages.jsonl", "wb") as f:
        for part in parts:
            which: List[int] = []
            times: List[int] = []
            sizes: List[int] = []
            for title, text, held in part:
                f.write(json.dumps([title, text], ensure_ascii=False).encode() + b"\n")
                starts.append(f.tell())
                counts = Counter(held)
                which.extend(vocabulary.setdefault(k, len(vocabulary)) for k in counts)
                times.extend(min(c, 255) for c in counts.values())
                sizes.append(len(counts))
                lengths.append(min(len(held), 65535))
            blocks.append((np.array(which, np.int32), np.repeat(np.arange(n, n + len(sizes), dtype=np.int32), sizes), np.array(times, np.uint8)))
            n += len(sizes)
    size = np.array(lengths, np.float32)
    average = size.mean()
    held_by = np.zeros(len(vocabulary), np.int64)
    for which_, _, _ in blocks:
        held_by += np.bincount(which_, minlength=len(vocabulary))
    rare = np.log(1 + (n - held_by + 0.5) / (held_by + 0.5)).astype(np.float32)
    begin = np.concatenate([[0], np.cumsum(held_by)])
    free = begin[:-1].copy()
    where = np.lib.format.open_memmap(folder / "where.npy", "w+", np.int32, (int(begin[-1]),))
    worth = np.lib.format.open_memmap(folder / "worth.npy", "w+", np.float32, (int(begin[-1]),))
    for w, p, c in blocks:
        if not len(w):
            continue
        order = np.argsort(w, kind="stable")
        w, p, c = w[order], p[order], c[order].astype(np.float32)
        first = np.concatenate([[0], np.flatnonzero(np.diff(w)) + 1])
        many = np.diff(np.concatenate([first, [len(w)]]))
        to = np.repeat(free[w[first]] - first, many) + np.arange(len(w))
        where[to], worth[to] = p, rare[w] * c * 2.0 / (c + 0.4 + 0.6 * size[p] / average)
        free[w[first]] += many
    np.save(folder / "from.npy", begin)
    np.save(folder / "starts.npy", np.array(starts))
    (folder / "vocabulary.json").write_text(json.dumps(list(vocabulary)))


class Encyclopedia:
    def __init__(self, folder: Path = CACHE):
        if not (folder / "vocabulary.json").exists():
            {"science": build_science, "large": build_large}.get(folder.name, build)(folder)
        self.folder = folder
        self.number = {w: i for i, w in enumerate(json.loads((folder / "vocabulary.json").read_text()))}
        self._where, self._worth = (np.load(folder / f"{n}.npy", mmap_mode="r") for n in ("where", "worth"))
        self._from, self._starts = np.load(folder / "from.npy"), np.load(folder / "starts.npy")
        self._text = open(folder / "passages.jsonl", "rb")
        self._score = np.zeros(len(self), np.float32)      # all zero between searches
        self.searches = 0
        self._titles: Optional[Dict[str, int]] = None

    def __len__(self) -> int:
        return len(self._starts) - 1

    def __getitem__(self, number: int) -> Passage:
        self._text.seek(self._starts[number])
        return Passage(int(number), *json.loads(self._text.readline()))

    @property
    def titles(self) -> Dict[str, int]:
        """The first passage of the page with this title, in small letters."""
        if self._titles is None:
            kept = self.folder / "titles.json"
            if not kept.exists():
                first: Dict[str, int] = {}
                with open(self.folder / "passages.jsonl", "rb") as f:
                    for i, line in enumerate(f):
                        first.setdefault(json.loads(line)[0].lower(), i)
                kept.write_text(json.dumps(first))
            self._titles = json.loads(kept.read_text())
        return self._titles

    def _holding(self, key: str) -> np.ndarray:
        i = self.number.get(key)
        return self._where[self._from[i]:self._from[i + 1]] if i is not None else np.zeros(0, np.int32)

    def together(self, words: Sequence[str], others: Sequence[str]) -> np.ndarray:
        """How many passages hold both, for each of the words with each of the others."""
        out = np.zeros((len(words), len(others)), np.int64)
        held = np.zeros(len(self), bool)
        for i, w in enumerate(words):
            here = self._holding(stem(w))
            held[here] = True
            for j, o in enumerate(others):
                out[i, j] = np.count_nonzero(held[self._holding(stem(o))])
            held[here] = False
        return out

    def times(self, word: str) -> int:
        """How many passages hold it."""
        return len(self._holding(stem(word)))

    def rarity(self, word: str) -> float:
        """How much a word narrows a search down: 0 if every passage held it, about 14 if one does or none."""
        return float(np.log(1 + len(self) / (len(self._holding(stem(word))) + 1.0)))

    def _best(self, parts: Sequence[slice], n: int) -> List[Tuple[int, float]]:
        """The n best by the scores as they stand, which come from the words in `parts`."""
        score = self._score
        # The best n are at least as good as the n-th best of those that hold the word most telling here
        some = min(parts, key=lambda at: at.stop - at.start if at.stop - at.start >= n else len(self))
        first = score[self._where[some]]
        least = np.partition(first, len(first) - n)[len(first) - n] if len(first) >= n else np.finfo(np.float32).tiny
        could = np.flatnonzero(score >= least)
        best = could[np.argsort(-score[could], kind="stable")][:n]
        return [(int(i), float(score[i])) for i in best]

    def search_each(self, words: Sequence[str], more: Sequence[Sequence[str]], n: int, weight: float) -> List[List[Tuple[int, float]]]:
        """The same as a `search` for `words` with each of `more` added, whose words count `weight` times. All are stems."""
        number = lambda ks: list(dict.fromkeys(k for k in (self.number.get(stem(w)) for w in ks if w.lower() not in COMMON) if k is not None))
        shared, score, out = number(words), self._score, []
        parts = [slice(self._from[k], self._from[k + 1]) for k in shared]
        for at in parts:
            score[self._where[at]] += np.float32(1.0) * self._worth[at]
        for one in more:
            own = number(one)
            if set(own) & set(shared):
                out.append(None)             # such a word would have to be counted anew
                continue
            here = [slice(self._from[k], self._from[k + 1]) for k in own]
            before = [score[self._where[at]] for at in here]
            for at in here:
                score[self._where[at]] += weight * self._worth[at]
            self.searches += 1
            out.append(self._best(parts + here, n) if parts or here else [])
            for at, was in zip(here, before):
                score[self._where[at]] = was
        for at in parts:
            score[self._where[at]] = 0.0
        return [self.search([*words, *one], n, [1.0] * len(words) + [weight] * len(one)) if found is None else found for one, found in zip(more, out)]

    def search(self, words: Sequence[str], n: int = 10, weights: Optional[Sequence[float]] = None) -> List[Tuple[int, float]]:
        """The numbers of the passages that fit the words best, with how well they fit."""
        self.searches += 1
        weigh: Dict[int, float] = {}
        for i, w in enumerate(words):
            k = self.number.get(stem(w)) if w[0].isalnum() and w.lower() not in COMMON else None
            much = 1.0 if weights is None else weights[i]
            if k is not None and much > 0:
                weigh[k] = max(weigh.get(k, 0.0), much)
        if not weigh:
            return []
        score = self._score
        parts = [slice(self._from[k], self._from[k + 1]) for k in weigh]
        for at, much in zip(parts, weigh.values()):
            score[self._where[at]] += much * self._worth[at]
        found = self._best(parts, n)
        for at in parts:
            score[self._where[at]] = 0.0
        return found
