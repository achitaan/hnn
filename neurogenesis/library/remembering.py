"""
What it found out by reading stays with it: once looked up, it knows the answer without the library.

`Findings` keeps each answer under the words that were asked. The way there is spiking and grows with every finding:
one neuron per finding in a `WordStore`, which sprouts synapses only from the words of its question. A question later on
makes the finding fire that it has most in common with, also when it is asked in somewhat other words. The answer itself,
where it stood and on what day it was read are kept as text beside it, as in `Diary`.

Whether what comes to mind really answers what is asked now is learned (`Knowing`): "the capital of France" also brings
"the capital of Spain" to mind, and then it has to notice that it does not know.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Hashable, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.sorting import Sorter
from neurogenesis.language.word_store import WordStore
from neurogenesis.library.encyclopedia import keys, words_in
from neurogenesis.library.reading import what_is_asked

KNOWS, NEW_TO_IT = "knows", "new to it"


@dataclass(frozen=True)
class Finding:
    question: Tuple[str, ...]      # the words it goes by
    sort: str                      # "who", "which" ...
    answer: str
    title: str = ""                # of the page, or "" if somebody told it
    line: str = ""                 # what was read there
    day: int = 0
    sure: bool = True


def asked_words(question: str) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(keys(words_in(question))))


def _in_letters(word: str) -> str:
    """The store hears letters from a to z only; digits get letters of their own, after a "q"."""
    word = unicodedata.normalize("NFKD", word.lower())
    return "".join(c if "a" <= c <= "z" else f"q{chr(97 + int(c))}" if c in "0123456789" else "" for c in word) or "qx"


def _name(number: int) -> str:
    """A word of its own for each finding, unlike any other."""
    out = ""
    for _ in range(5):
        number, digit = divmod(number, 20)
        out += "bcdfghjklmnprstvwxyz"[digit]
    return f"zq{out}qz"


class Findings:
    def __init__(self, seed: int = 0, use_cpp: bool = True):
        self.store = WordStore(seed, n_words=512, use_cpp=use_cpp)
        self.kept: List[Finding] = []

    def __len__(self) -> int:
        return len(self.kept)

    def keep(self, finding: Finding) -> None:
        """What is found out about the same question later takes the place of what was known before."""
        if not finding.question:
            return
        same = next((i for i, f in enumerate(self.kept) if set(f.question) == set(finding.question) and f.sort == finding.sort), None)
        if same is not None:
            self.kept[same] = finding
            return
        self.kept.append(finding)
        self.store.learn([(_name(len(self.kept) - 1), [_in_letters(w) for w in finding.question])])

    def recall(self, question: str) -> Optional[Finding]:
        """The finding that this brings to mind, whether it is an answer or not."""
        words = [_in_letters(w) for w in asked_words(question)]
        if not words or not self.kept:
            return None
        name = self.store.name([words])[0]
        number = next((i for i in range(len(self.kept)) if _name(i) == name), None) if name else None
        return None if number is None else self.kept[number]

    def save(self, path: Path | str) -> None:
        path = Path(path)
        self.store.save(path.with_suffix(".findings.npz"))
        path.with_suffix(".findings.json").write_text(json.dumps([asdict(f) for f in self.kept]))

    @classmethod
    def load(cls, path: Path | str) -> "Findings":
        path, out = Path(path), cls()
        if path.with_suffix(".findings.json").exists():
            out.store = WordStore.load(path.with_suffix(".findings.npz"))
            out.kept = [Finding(**{**f, "question": tuple(f["question"])}) for f in json.loads(path.with_suffix(".findings.json").read_text())]
        return out


class Knowing:
    """Does what comes to mind answer this question, or is it only like one it had before?"""

    LR = (0.10, 0.01)
    OFTEN = 3        # words that came on top so often without making it another question ("do you know ...") say nothing

    def __init__(self, seed: int = 0, use_cpp: bool = True):
        self.seed = seed
        self.idle: Set[str] = set()
        self.sorter = Sorter((KNOWS, NEW_TO_IT), seed + 41, n_cues=128, use_cpp=use_cpp)

    def _cues(self, question: str, finding: Finding) -> List[Hashable]:
        then = set(finding.question)
        now = {w for w in asked_words(question) if w in then or w not in self.idle}
        both = len(now & then)
        extra, gone = len(now - then), len(then - now)
        sort = what_is_asked(question).sort
        return [
            ("of asked", round(10 * both / max(len(now), 1))), ("of kept", round(10 * both / max(len(then), 1))), ("extra", min(extra, 4)), ("gone", min(gone, 4)),
            ("extra, gone", min(extra, 3), min(gone, 3)), ("same sort", sort == finding.sort), ("words", min(len(now), 8)), ("extra of", min(extra, 3), min(len(now), 6)),
        ]

    def learn(self, lessons: Sequence[Tuple[str, Finding, bool]]) -> None:
        rng = np.random.default_rng(self.seed + 270_000)
        extra = Counter(w for question, finding, knows in lessons if knows for w in set(asked_words(question)) - set(finding.question))
        self.idle = {w for w, n in extra.items() if n >= self.OFTEN}
        order = rng.permutation(len(lessons))
        for i, lr in zip(order, np.geomspace(*self.LR, max(len(order), 1))):
            question, finding, knows = lessons[int(i)]
            self.sorter.practise([self._cues(question, finding)], [KNOWS if knows else NEW_TO_IT], lr)

    def knows(self, question: str, finding: Optional[Finding]) -> bool:
        return finding is not None and self.sorter.sort([self._cues(question, finding)])[0][0] == KNOWS


# -- Practice ---------------------------------------------------------------------------
_BEFORE = ("{}", "{}", "do you know {}", "tell me , {}", "i forgot , {}", "once more , {}", "can you say {}", "and {}")


def reworded(question: str, rng: np.random.Generator, drops: float = 0.2) -> str:
    """The same question as somebody asks it another day: with another beginning, and some of its words left out."""
    words = question.split()
    content = [i for i, w in enumerate(words) if keys(words_in(w))]
    gone = {i for i in content if rng.random() < drops} if len(content) > 2 else set()
    if len(content) - len(gone) < 2:
        gone = set()
    text = " ".join(w for i, w in enumerate(words) if i not in gone)
    return re.sub(r"\s+", " ", _BEFORE[int(rng.integers(len(_BEFORE)))].format(text)).strip()
