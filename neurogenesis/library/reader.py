"""
Reading to find something out: `Reader` searches, weighs what it finds, and says how sure it is.

Learned, with spiking circuits, from practice questions whose answers it is told: which candidate fits (`Judge`, three of
them: at first sight, on looking its `FEW` best candidates up once more, and among answers to choose from), and whether an answer is good enough to be said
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
from neurogenesis.library.reading import compare_options, look_again, read_for, sentences, what_is_asked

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
    LR, CHOICE_LR = (0.03, 0.003), (0.02, 0.001)
    DOUBT_LR = (0.10, 0.01)
    CHOICE_ROUNDS = 5
    AGAIN_LR, AGAIN_ROUNDS = (0.02, 0.001), 5
    FEW = 10
    compare = staticmethod(compare_options)      # the same for every brain, so a benchmark may do it once for all
    WATCHED = 1500          # its last answers in practice, from which it learns when to doubt itself

    def __init__(self, shelves: Sequence[Encyclopedia], seed: int = 0, use_cpp: bool = True):
        self.shelves, self.seed = list(shelves), seed
        self.finds, self.chooses, self.again = (Judge(seed + n, use_cpp=use_cpp) for n in (51, 52, 54))
        self.doubt = Sorter((SURE, DOUBTS), seed + 53, n_cues=256, use_cpp=use_cpp)

    # -- Answering ------------------------------------------------------------------
    @staticmethod
    def _how_clear(weights: Sequence[float], sort: str) -> List[Hashable]:
        w = np.sort(np.asarray(weights))[::-1]
        ahead = w[0] - w[1] if len(w) > 1 else 2.0
        best, lead = int(np.clip(round(5 * w[0]), -5, 15)), int(np.clip(round(10 * ahead), 0, 10))
        return [("best", best), ("ahead", lead), ("best", best // 2, "ahead", lead // 2), (sort,), (sort, "best", best // 2), ("rivals", min(int((w > w[0] - 0.3).sum()), 8))]

    def shortlist(self, question: str) -> Tuple[List[str], List[List[Hashable]], List[float], List[int]]:
        """The few candidates that look best at first sight: texts, cues, how much speaks for each, and where they stand."""
        read = read_for(question, self.shelves[0])
        weights = self.finds.weigh(read.cues)
        few = [int(i) for i in np.argsort(-np.asarray(weights), kind="stable")[:self.FEW]]
        return [read.texts[i] for i in few], [read.cues[i] for i in few], [weights[i] for i in few], [read.pages[i] for i in few]

    def answer(self, question: str) -> Optional[Answer]:
        """In its own words. None if it finds nothing."""
        texts, cues, weights, at = self.shortlist(question)
        if not texts:
            return None
        cues, pages = look_again(question, texts, cues, weights, self.shelves)
        weights = self.again.weigh(cues)
        best = int(np.argmax(weights))
        shelf, number = pages[best]
        page = self.shelves[shelf][number] if number >= 0 else None
        if page is None or texts[best].lower() not in f"{page.title} {page.text}".lower():
            page = self.shelves[0][at[best]]
        sure = self.doubt.sort([self._how_clear(weights, what_is_asked(question).sort)])[0][0] == SURE
        return Answer(texts[best], sure, page.title, _line_with(page.text, texts[best], question))

    def choose(self, question: str, options: Sequence[str]) -> Tuple[int, Answer]:
        """One of the answers given."""
        cues, _, pages = self.compare(question, options, self.shelves)
        weights = self.chooses.weigh(cues)
        best = int(np.argmax(weights))
        shelf, number = pages[best]
        page = self.shelves[shelf][number] if number >= 0 else None
        ahead = np.sort(weights)[::-1]
        return best, Answer(options[best], bool(ahead[0] > ahead[1] + 0.3), page.title if page else "", _line_with(page.text, options[best], question) if page else "")

    # -- Practice --------------------------------------------------------------------
    def practise_finding(self, lessons: Lessons) -> float:
        """Go through the questions once, in an order of its own. Returns how many of the last ones it got right."""
        self.finds.know(lessons.cues)
        order = np.random.default_rng(self.seed + 280_000).permutation(len(lessons.lessons))
        useful = [lessons.lessons[int(i)] for i in order if lessons.lessons[int(i)][1]]
        right = [self.finds.learn(*lesson, lr) for lesson, lr in zip(useful, np.geomspace(*self.LR, len(useful)))]
        return float(np.mean(right[-1000:]))

    def practise_looking_again(self, lessons: Lessons, sorts: Sequence[str]) -> float:
        """The same with its best candidates, then learn when to doubt the answer. `sorts`: what each question asks for ("who")."""
        self.again.know(lessons.cues)
        rng = np.random.default_rng(self.seed + 282_000)
        last = rng.permutation(len(lessons.lessons))
        useful = [i for i, (_, good) in enumerate(lessons.lessons) if good]
        order = [int(i) for _ in range(self.AGAIN_ROUNDS) for i in rng.permutation(useful)]
        right = [self.again.learn(*lessons.lessons[i], lr) for i, lr in zip(order, np.geomspace(*self.AGAIN_LR, len(order)))]
        # Questions without the answer among the candidates count here too: it should doubt what it finds then
        watched = []
        for i in last[-self.WATCHED:]:
            candidates, good = lessons.lessons[int(i)]
            if candidates:
                weights = self.again.weigh(candidates)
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
        return sum(c.net.n_synapses for c in (self.finds, self.again, self.chooses, self.doubt))

    def save(self, path: Path | str) -> None:
        parts = {"finds": self.finds, "again": self.again, "chooses": self.chooses, "doubt": self.doubt}
        np.savez_compressed(path, meta=json.dumps({"seed": self.seed, **{n: c.state() for n, c in parts.items()}}), **{n: c.net.syn_weight for n, c in parts.items()})

    @classmethod
    def load(cls, path: Path | str, shelves: Sequence[Encyclopedia], use_cpp: bool = True) -> "Reader":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            reader = cls(shelves, meta["seed"], use_cpp)
            for name in ("finds", "again", "chooses", "doubt"):
                getattr(reader, name).restore(meta[name], data[name])
        return reader


# -- Lessons: read once for all brains, since what is on the pages is the same for each ---------------------------
AGAIN = 6000               # practice questions that are looked up twice
_shelves: List[Encyclopedia] = []
_first: List[Reader] = []


def shelf_names(folders: Sequence[Path]) -> str:
    return "-".join("simple" if f == CACHE else f.name for f in folders)


def _open(folders: Sequence[Path], first: Optional[Path] = None) -> None:
    _shelves[:] = [Encyclopedia(f) for f in folders]
    _first[:] = [Reader.load(first, _shelves)] if first else []


def _read(q: Any) -> Tuple[List[List[Hashable]], List[int]]:
    read = read_for(q.question, _shelves[0])
    return read.cues, [i for i, t in enumerate(read.texts) if questions.is_right(t, q.answers)]


def _read_again(q: Any) -> Tuple[List[List[Hashable]], List[int]]:
    texts, cues, weights, _ = _first[0].shortlist(q.question)
    if not texts:
        return [], []
    return look_again(q.question, texts, cues, weights, _shelves)[0], [i for i, t in enumerate(texts) if questions.is_right(t, q.answers)]


def _compare(q: Any) -> Tuple[List[List[Hashable]], List[int]]:
    return compare_options(q.question, q.options, _shelves)[0], [q.answer]


def lessons(kind: str, folders: Sequence[Path], workers: int = 3) -> Lessons:
    """
    What is noticed about every candidate for every practice question. `kind`: "general" (all candidates), "again" (the
    best of these for a brain with seed 0, looked up once more; every brain practises on that same selection) or "science".
    """
    kept = CACHE / f"lessons_{kind}_{shelf_names(folders)}.pkl"
    if not kept.exists():
        asked = questions.science("practice") if kind == "science" else questions.general("practice")
        first = None
        if kind == "again":
            asked, first = asked[:AGAIN], CACHE / f"first_look_{shelf_names(folders[:1])}.npz"
            reader = Reader([])
            reader.practise_finding(lessons("general", folders[:1], workers))
            reader.save(first)
        number: Dict[Hashable, int] = {}
        out: List[Lesson] = []
        with ProcessPoolExecutor(workers, initializer=_open, initargs=(folders, first)) as pool:
            for cues, right in pool.map({"general": _read, "again": _read_again, "science": _compare}[kind], asked, chunksize=8):
                out.append(([np.array(sorted({number.setdefault(c, len(number)) for c in one}), np.int32) for one in cues], right))
        times = np.bincount(np.concatenate([ids for c, right in out if right for ids in c]), minlength=len(number))
        new = np.cumsum(times >= HEARD) - 1
        out = [([new[ids[times[ids] >= HEARD]].astype(np.int32) for ids in c], right) for c, right in out]
        kept.write_bytes(pickle.dumps(Lessons([c for c, n in zip(number, times) if n >= HEARD], out)))
    return pickle.loads(kept.read_bytes())
