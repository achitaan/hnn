"""
Forming answers, one word after the other.

A spiking circuit (`Sorter`) chooses what comes next: a little word, or something that is on the
brain's mind, such as the thing in question or what it does. It goes by what kind of answer this
is, the last words it said and what it still has to say, and has learned that from the
answers of grown-ups (`talking_lessons.ANSWERS`).

Which form of a word fits ("pushes", "pushing", "pushed") it takes from all the sentences it has
heard: the word that it most often heard between such neighbours, among those that mean what it
wants to say. Phrases for places, such as "in front of", are kept as one piece, as they were heard.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from neurogenesis.conversation.sorting import Sorter
from neurogenesis.grounding.talking_lessons import ANSWERS

END = "<end>"
Message = Dict[str, List[str]]       # slot, such as "<q>": what is to be said there, in order


class Voice:
    LONGEST = 16

    def __init__(self, seed: int = 0):
        marks = sorted({w for forms in ANSWERS.values() for f in forms for w in f.split()} | {END})
        self.next = Sorter(marks, seed + 5)
        self.between: Dict[Tuple[str, str], Counter] = defaultdict(Counter)

    # -- Hearing ------------------------------------------------------------------

    def hear(self, words: Sequence[str], marks: Sequence[str]) -> None:
        """Remember which words were heard between which neighbours; `marks` are the words with content words as their kind."""
        framed = ["", *marks, END]
        for i, w in enumerate(words):
            if marks[i] != w:
                self.between[framed[i], framed[i + 2]][w] += 1

    def form(self, before: str, after: str, words: Sequence[str]) -> List[str]:
        """Which of these words it has heard between such neighbours at least now and then."""
        heard = self.between[before, after]
        return [w for w in words if heard[w] >= 2]

    # -- Learning to answer ----------------------------------------------------------

    @staticmethod
    def _cues(kind: str, said: Sequence[str], left: Dict[str, int]) -> list:
        a, b = (["", ""] + list(said))[-2:]
        still = tuple(sorted(s for s, n in left.items() if n))
        many = tuple(sorted(s for s, n in left.items() if n > 1))
        return [
            ("last", b), ("last two", a, b), ("kind", kind), ("kind, last", kind, b), ("last, still", b, still), ("kind, last, still", kind, b, still),
            ("last two, still", a, b, still), ("all", kind, still, many, *said), ("last, many", b, many), ("last, number", b, left.get("one", 0)),
        ]

    @staticmethod
    def _still(slots: Dict[str, int], said: Sequence[str]) -> Dict[str, int]:
        return {s: n - (list(said).count(s) if s != "one" else 0) for s, n in slots.items()}

    def learn(self, rounds: int = 25) -> int:
        """Practise the answers of the grown-ups. Returns how many words still come out wrong."""
        items, right = [], []
        for kind, forms in ANSWERS.items():
            for form in forms:
                marks = form.split()
                slots = {m: marks.count(m) for m in marks if m[0] == "<"}
                if kind == "count":
                    slots["one"] = int("is" in marks)
                for i, mark in enumerate([*marks, END]):
                    items.append(self._cues(kind, marks[:i], self._still(slots, marks[:i])))
                    right.append(mark)
        for k in range(rounds):
            self.next.practise(items, right, lr=0.2 / (1 + k / 4))
        return sum(said != mark for (said, _), mark in zip(self.next.sort(items), right))

    # -- Speaking ----------------------------------------------------------------------

    def say(self, kind: str, slots: Message, one: bool = False) -> str:
        count = {s: len(words) for s, words in slots.items()}
        if kind == "count":
            count["one"] = int(one)
        marks: List[str] = []
        out: List[str] = []
        while len(marks) < self.LONGEST:
            mark = self.next.sort([self._cues(kind, marks, self._still(count, marks))])[0][0]
            if mark is None or mark == END:
                break
            if mark in slots:
                left = slots[mark][marks.count(mark):]
                out += left[0].split() if left else []
            elif mark[0] != "<":
                out.append(mark)
            marks.append(mark)
        return " ".join(out)
