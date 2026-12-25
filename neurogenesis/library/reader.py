"""
Reading to find something out: `Reader` searches, weighs what it finds, and says how sure it is.

Learned, with spiking circuits, from practice questions whose answers it is told: which candidate fits (`Judge`, one for
questions in one's own words and one for answers to choose from), and whether an answer is good enough to be said
without "maybe" (`Sorter`). Written by hand: how the pages are searched and what is noticed on them (`reading.py`).
"""

from __future__ import annotations

import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.sorting import Sorter
from neurogenesis.library import questions
from neurogenesis.library.encyclopedia import CACHE, Encyclopedia, keys, words_in
from neurogenesis.library.judging import Judge
from neurogenesis.library.reading import compare_options, read_for, sentences, what_is_asked

SURE, DOUBTS = "sure", "doubts"
HEARD = 20          # cues met less often than this in all lessons get no neuron

Lesson = Tuple[List[np.ndarray], List[int]]       # the cues of each candidate, and which candidates are right


class Lessons(NamedTuple):
    cues: List[Hashable]
    lessons: List[Lesson]


class Answer(NamedTuple):
    text: str
    sure: bool
    title: str = ""
    line: str = ""


def _line_with(text: str, answer: str, asked: str) -> str:
    """The sentence of a passage that says it, best with words of the question."""
    want = set(keys(words_in(asked)))
    lines = [s for s in sentences(text) if answer.lower() in s.lower()] or sentences(text)[:1]
    return max(lines, key=lambda s: len(want & set(keys(words_in(s)))))


class Reader:
    LR, CHOICE_LR = (0.03, 0.003), (0.03, 0.003)
    DOUBT_LR = (0.10, 0.01)
    CHOICE_ROUNDS = 3
    WATCHED = 1500          # its last answers in practice, from which it learns when to doubt itself

    def __init__(self, shelves: Sequence[Encyclopedia], seed: int = 0, use_cpp: bool = True):
        self.shelves, self.seed = list(shelves), seed
        self.finds, self.chooses = Judge(seed + 51, use_cpp=use_cpp), Judge(seed + 52, use_cpp=use_cpp)
        self.doubt = Sorter((SURE, DOUBTS), seed + 53, n_cues=256, use_cpp=use_cpp)

    # -- Answering ------------------------------------------------------------------
    @staticmethod
    def _how_clear(weights: Sequence[float], sort: str) -> List[Hashable]:
        w = np.sort(np.asarray(weights))[::-1]
        ahead = w[0] - w[1] if len(w) > 1 else 2.0
        best, lead = int(np.clip(round(5 * w[0]), -5, 15)), int(np.clip(round(10 * ahead), 0, 10))
        return [("best", best), ("ahead", lead), ("best", best // 2, "ahead", lead // 2), (sort,), (sort, "best", best // 2), ("rivals", min(int((w > w[0] - 0.3).sum()), 8))]

    def answer(self, question: str) -> Optional[Answer]:
        """In its own words, from the encyclopedia. None if it finds nothing."""
        shelf = self.shelves[0]
        read = read_for(question, shelf)
        if not read.texts:
            return None
        weights = self.finds.weigh(read.cues)
        best = int(np.argmax(weights))
        page = shelf[read.pages[best]]
        sure = self.doubt.sort([self._how_clear(weights, what_is_asked(question).sort)])[0][0] == SURE
        return Answer(read.texts[best], sure, page.title, _line_with(page.text, read.texts[best], question))

    def choose(self, question: str, options: Sequence[str]) -> Tuple[int, Answer]:
        """One of the answers given."""
        cues, _, pages = compare_options(question, options, self.shelves)
        weights = self.chooses.weigh(cues)
        best = int(np.argmax(weights))
        shelf, number = pages[best]
        page = self.shelves[shelf][number] if number >= 0 else None
        ahead = np.sort(weights)[::-1]
        return best, Answer(options[best], bool(ahead[0] > ahead[1] + 0.3), page.title if page else "", _line_with(page.text, options[best], question) if page else "")

    # -- Practice --------------------------------------------------------------------
    def practise_finding(self, lessons: Lessons, sorts: Sequence[str], told: Callable[[float], None] = lambda done: None) -> float:
        """Go through the questions once, in an order of its own. Returns how many of the last ones it got right."""
        self.finds.know(lessons.cues)
        order = np.random.default_rng(self.seed + 280_000).permutation(len(lessons.lessons))
        useful = [int(i) for i in order if lessons.lessons[int(i)][1]]
        watched, right = [], []
        for n, (i, lr) in enumerate(zip(useful, np.geomspace(*self.LR, len(useful)))):
            right.append(self.finds.learn(*lessons.lessons[i], lr))
            told(n / len(useful))
        # Questions without the answer on any page count here too: it should doubt what it finds then
        for i in order[-self.WATCHED:]:
            candidates, good = lessons.lessons[int(i)]
            if candidates:
                weights = self.finds.weigh(candidates)
                watched.append((self._how_clear(weights, sorts[int(i)]), SURE if int(np.argmax(weights)) in good else DOUBTS))
        for (cues, kind), lr in zip(watched, np.geomspace(*self.DOUBT_LR, len(watched))):
            self.doubt.practise([cues], [kind], lr)
        return float(np.mean(right[-1000:]))

    def practise_choosing(self, lessons: Lessons) -> float:
        self.chooses.know(lessons.cues)
        rng = np.random.default_rng(self.seed + 281_000)
        order = [int(i) for _ in range(self.CHOICE_ROUNDS) for i in rng.permutation(len(lessons.lessons))]
        right = [self.chooses.learn(*lessons.lessons[i], lr) for i, lr in zip(order, np.geomspace(*self.CHOICE_LR, len(order)))]
        return float(np.mean(right[-1000:]))

    # -- Saving ----------------------------------------------------------------------
    @property
    def n_synapses(self) -> int:
        return sum(c.net.n_synapses for c in (self.finds, self.chooses, self.doubt))

    def save(self, path: Path | str) -> None:
        parts = {"finds": self.finds, "chooses": self.chooses, "doubt": self.doubt}
        np.savez_compressed(path, meta=json.dumps({"seed": self.seed, **{n: c.state() for n, c in parts.items()}}), **{n: c.net.syn_weight for n, c in parts.items()})

    @classmethod
    def load(cls, path: Path | str, shelves: Sequence[Encyclopedia], use_cpp: bool = True) -> "Reader":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            reader = cls(shelves, meta["seed"], use_cpp)
            for name in ("finds", "chooses", "doubt"):
                getattr(reader, name).restore(meta[name], data[name])
        return reader


# -- Lessons: read once for all brains, since what is on the pages is the same for each ---------------------------
_shelves: List[Encyclopedia] = []


def _open(folders: Sequence[Path]) -> None:
    _shelves[:] = [Encyclopedia(f) for f in folders]


def _read(q: Any) -> Tuple[List[List[Hashable]], List[int]]:
    read = read_for(q.question, _shelves[0])
    return read.cues, [i for i, t in enumerate(read.texts) if questions.is_right(t, q.answers)]


def _compare(q: Any) -> Tuple[List[List[Hashable]], List[int]]:
    return compare_options(q.question, q.options, _shelves)[0], [q.answer]


def lessons(kind: str, folders: Sequence[Path], workers: int = 3) -> Lessons:
    """What is noticed about every candidate for every practice question; `kind` is "general" or "science"."""
    kept = CACHE / f"lessons_{kind}_{len(folders)}.pkl"
    if not kept.exists():
        asked = getattr(questions, kind)("practice")
        number: Dict[Hashable, int] = {}
        out: List[Lesson] = []
        with ProcessPoolExecutor(workers, initializer=_open, initargs=(folders,)) as pool:
            for cues, right in pool.map(_read if kind == "general" else _compare, asked, chunksize=8):
                out.append(([np.array(sorted({number.setdefault(c, len(number)) for c in one}), np.int32) for one in cues], right))
        times = np.bincount(np.concatenate([ids for c, right in out if right for ids in c]), minlength=len(number))
        new = np.cumsum(times >= HEARD) - 1
        out = [([new[ids[times[ids] >= HEARD]].astype(np.int32) for ids in c], right) for c, right in out]
        kept.write_bytes(pickle.dumps(Lessons([c for c, n in zip(number, times) if n >= HEARD], out)))
    return pickle.loads(kept.read_bytes())
