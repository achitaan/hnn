"""
Endings and other changes that words go through: one wug, two wugs; go, went; hot, hotter.

`WordForms` hears a word together with one of its forms and what the form means ("go", before,
"went"). It notes what is different about the form, which is a change such as "+ed" or "i>a"; no
change is known beforehand. A spiking circuit (`Sorter`) learns which change goes with which word:
cues for the meaning, the sound of the end of the word, and the word itself all reach every change
it has met, and the change with the most evidence wins. So one and the same circuit holds the rule
("+ed"), the families ("ring rang", "sing sang") and the exceptions ("went"), and they compete.

Given by hand: the kinds of cues, which letters are vowels, that a letter may be doubled
("stopped"), and how a change is read off a pair of words.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.sorting import Sorter

MEANINGS = ("many", "now", "before", "going on", "who does", "more", "most")
_VOWELS = frozenset("aeiou")
AGAIN = "="       # the last letter once more


class Example(NamedTuple):
    base: str
    meaning: str
    form: str


class Change(NamedTuple):
    """`old` becomes `new`, at the end of the word, or where `old` last occurs if `inside`."""
    old: str
    new: str
    inside: bool = False

    def __str__(self) -> str:
        return f"{self.old}>{self.new}" + ("~" if self.inside else "")


def is_vowel(word: str, i: int) -> bool:
    return word[i] in _VOWELS or (word[i] == "y" and i > 0 and word[i - 1] not in _VOWELS)


def apply(change: Change, word: str) -> Optional[str]:
    """The word after the change, or None if it has nothing that could change so."""
    old, new, inside = change
    if inside:
        at = word.rfind(old, 0, -1)
        return None if at < 0 else word[:at] + new + word[at + len(old):]
    if not word.endswith(old):
        return None
    if new.startswith(AGAIN):
        new = word[-1] + new[1:] if not is_vowel(word, len(word) - 1) else None
    return None if new is None else word[: len(word) - len(old)] + new


def difference(word: str, form: str) -> Change:
    """What turned `word` into `form`, said as briefly as possible."""
    a = 0
    while a < min(len(word), len(form)) and word[a] == form[a]:
        a += 1
    b = 0
    while b < min(len(word), len(form)) - a and word[-1 - b] == form[-1 - b]:
        b += 1
    if b and a < len(word) - b:
        change = Change(word[a:len(word) - b], form[a:len(form) - b], inside=True)
        if apply(change, word) == form:
            return change
    old, new = word[a:], form[a:]
    if not old and len(new) > 1 and new[0] == word[-1] and new[1] in _VOWELS:
        doubled = Change("", AGAIN + new[1:])
        if apply(doubled, word) == form:
            return doubled
    return Change(old, new)


def shape(word: str) -> str:
    return "".join("v" if is_vowel(word, i) else "c" for i in range(len(word)))


def cues_for(word: str, meaning: str, itself: int) -> List[Tuple[str, ...]]:
    """What there is to go by. A known word is held by several cells (`itself`), as one alone would never be heard over the rest."""
    s = shape(word)
    beats = sum(a == "v" and b != "v" for a, b in zip(s, s[1:] + "."))
    at = s.rstrip("c").rfind("c") + 1 if "v" in s else 0        # from the last vowel on
    onset = word[: s.find("v")] if "v" in s else word
    cues = [
        ("means", meaning), ("last", meaning, word[-1:]), ("last2", meaning, word[-2:]), ("last3", meaning, word[-3:]),
        ("end", meaning, s[-3:]), ("end_beats", meaning, s[-3:], str(min(beats, 2))), ("rhyme", meaning, word[at:], str(min(beats, 2))),
        ("onset_rhyme", meaning, onset[:1], word[at:]),
        # Whatever the form means, as "+s" comes to "wish" for one reason or another in the same way
        ("last", word[-1:]), ("last2", word[-2:]), ("end_beats", s[-3:], str(min(beats, 2))),
    ]
    return cues + [("word", meaning, word, str(i)) for i in range(itself)]


class WordForms:
    LR = 0.2
    STALE = 1.0         # how fast a word stops teaching about words like it: "got" is heard a thousand times but is one word
    ITSELF = 8          # cells for each word it knows
    USUAL = 3           # how many different words must change in some way before it is expected of others

    def __init__(self, seed: int = 0, use_cpp: bool = True, n_cues: int = 4096, n_changes: int = 128):
        self.sorter = Sorter([str(i) for i in range(n_changes)], seed, n_cues=n_cues, use_cpp=use_cpp)
        self.changes: Dict[Change, int] = {}
        self.heard: Dict[Tuple[str, str], int] = {}
        self.uses: Dict[Tuple[str, str], int] = {}      # how many different words were heard to change so, by (meaning, change)
        self.rng = np.random.default_rng(seed + 5)
        self._tried: Dict[str, Tuple[int, FrozenSet[str]]] = {}
        self._expected: Tuple[FrozenSet[Tuple[str, str]], Dict[str, Tuple[str, str]]] = (frozenset(), {})

    def _could(self, word: str) -> FrozenSet[str]:
        n, could = self._tried.get(word, (0, frozenset()))
        if n < len(self.changes):
            could |= {str(i) for c, i in list(self.changes.items())[n:] if apply(c, word)}
            self._tried[word] = (len(self.changes), could)
        return could

    def hear(self, examples: Sequence[Example], lr: Optional[float] = None) -> int:
        """Learn from words heard with their forms. Returns how many it would have got wrong or was unsure of."""
        right, learning = [], []
        for base, meaning, form in examples:
            change = difference(base, form)
            if change not in self.changes:
                if len(self.changes) >= len(self.sorter.kinds):
                    raise RuntimeError("no room for another kind of change")
                self.changes[change] = len(self.changes)
            right.append(str(self.changes[change]))
            if (base, meaning) not in self.heard:
                self.uses[meaning, right[-1]] = self.uses.get((meaning, right[-1]), 0) + 1
            times = self.heard[(base, meaning)] = self.heard.get((base, meaning), 0) + 1
            fresh = self.rng.random() < (1 / times) ** self.STALE
            learning.append([c for c in cues_for(base, meaning, self.ITSELF) if fresh or c[0] == "word"])
        self._expected = (frozenset(), {})
        return self.sorter.practise(
            [cues_for(e.base, e.meaning, self.ITSELF) for e in examples], right, self.LR if lr is None else lr,
            [self._could(e.base) | {r} for e, r in zip(examples, right)],
            learning,
        )

    def say(self, words: Sequence[Tuple[str, str]]) -> List[Optional[str]]:
        """The form of each (word, meaning)."""
        if not self.changes or not words:
            return [None] * len(words)
        names = {str(i): c for c, i in self.changes.items()}
        won = self.sorter.sort([cues_for(w, m, self.ITSELF) for w, m in words], [self._could(w) for w, _ in words])
        return [apply(names[k], w) if k is not None else None for (w, _), (k, _) in zip(words, won)]

    def recognise(self, form: str, words: Iterable[Tuple[str, str]]) -> Optional[Tuple[str, str]]:
        """
        Which of these (word, meaning) would sound like `form`? Found by thinking of how each would be said, or
        else could be: one understands "cactuses" even if one would not say it so oneself.
        """
        asked = frozenset(words)
        if asked != self._expected[0]:
            self._expected = (asked, {})
            order = sorted(asked)
            for x, said in zip(order, self.say(order)):
                if said is not None:
                    self._expected[1].setdefault(said, x)
            usual = [(m, c) for c, i in self.changes.items() for m in {m for _, m in order} if self.uses.get((m, str(i)), 0) >= self.USUAL]
            for x in order:
                for meaning, change in usual:
                    if meaning == x[1] and (could := apply(change, x[0])) is not None:
                        self._expected[1].setdefault(could, x)
        return self._expected[1].get(form)

    # -- Saving ---------------------------------------------------------------
    def state(self) -> Dict[str, Any]:
        return {**self.sorter.state(), "seed": self.sorter.seed, "changes": [list(c) for c in self.changes],
                "heard": [[*k, n] for k, n in self.heard.items()], "uses": [[*k, n] for k, n in self.uses.items()]}

    @classmethod
    def restore(cls, state: Dict[str, Any], weights: Any, use_cpp: bool = True) -> "WordForms":
        me = cls(state["seed"], use_cpp=use_cpp)
        me.sorter.restore(state, weights)
        me.changes = {Change(*c): i for i, c in enumerate(state["changes"])}
        me.heard = {(base, meaning): n for base, meaning, n in state["heard"]}
        me.uses = {(meaning, change): n for meaning, change, n in state["uses"]}
        return me
