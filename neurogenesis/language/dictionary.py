"""
A dictionary: 35,055 English words with their definitions, on paper and not in the brain.

The brain opens it at a word it does not know. A word costs no neurons and no lessons until it
comes up, unlike in `WordStore`, which has to learn every word first. What reading a page comes to is
computed here, not by spiking neurons. Made from WordNet 3.0 by `build_dictionary.py`.
"""

from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

DICTIONARY_FILE = Path(__file__).with_name("dictionary.json.gz")
_ENDINGS = (("ies", "y"), ("es", ""), ("s", ""), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"))
_LITTLE = frozenset(
    "a an the of or and to in on for with by from at as is are be been being was were that which who whom whose it its this these those "
    "his her their one ones you your i he she they them him not no any some such other others than then into onto up out over under about "
    "after before between so if when where while how what there do does did done has have had having can could may might must will would "
    "should used usually especially something someone somebody very more most much many each etc also but only made make making often "
    "relating extremely resembling characterized like full quality being state property manner act".split()
)
_DENIED = frozenset("not without free lacking lack devoid absence no never less rather".split())


class Sense(NamedTuple):
    kind: str                # n, v, a or r (adverb)
    same: Sequence[str]      # words for the same
    similar: Sequence[str]
    opposite: Sequence[str]
    broader: Sequence[str]
    text: str


class Dictionary:
    READ_ON = 0.5      # how much the pages of the words in a definition count, next to the definition itself
    SENSES = 2         # how many meanings of each word are tried against each other

    def __init__(self, path: Path | str = DICTIONARY_FILE):
        with gzip.open(path, "rt") as f:
            self.pages: Dict[str, List[Sense]] = {w: [Sense(*s) for s in senses] for w, senses in json.load(f)["words"].items()}
        self.opened: Set[str] = set()     # the pages that were read so far
        self._rare: Optional[Dict[str, float]] = None
        self._gists: Dict[Tuple[str, int], Dict[str, float]] = {}

    def __deepcopy__(self, memo: Any) -> "Dictionary":
        return self      # a brain can be copied; the book on the shelf stays the same one

    def entry(self, word: str) -> Optional[str]:
        """The word it is listed under: "chairs" is under "chair"."""
        if word in self.pages:
            return word
        return next((word[:-len(a)] + b for a, b in _ENDINGS if word.endswith(a) and word[:-len(a)] + b in self.pages), None)

    def look_up(self, word: str) -> List[Sense]:
        entry = self.entry(word)
        if entry is None:
            return []
        self.opened.add(entry)
        return self.pages[entry]

    # -- What a word means, in words that are known ----------------------------
    def quality(self, word: str, opposites: Mapping[str, Optional[str]]) -> Optional[str]:
        """
        Which of the known qualities (the keys of `opposites`) the word means, or None if its page
        leaves that open: the one that most of its meanings as a describing word point to. If there
        is none, the word it comes from is tried ("chilled": "chill").
        """
        found = self._pointed_to(self.look_up(word), "a", opposites)
        if found is not None:
            return found
        for a, b in _ENDINGS:
            stem = word[:-len(a)] + b
            if word.endswith(a) and len(word) - len(a) >= 3 and stem in self.pages:
                found = self._pointed_to(self.look_up(stem), "av", opposites)
                if found is not None:
                    return found
        return None

    @staticmethod
    def _pointed_to(senses: Sequence[Sense], kinds: str, opposites: Mapping[str, Optional[str]]) -> Optional[str]:
        votes: Counter = Counter()
        for sense in senses:
            if sense.kind not in kinds:
                continue
            here = {w for w in (*sense.same, *sense.similar) if w in opposites}
            here |= {str(opposites[w]) for w in sense.opposite if opposites.get(w)}
            for part in re.split("[,;]", sense.text):
                denied = False
                for w in re.findall("[a-z]+", part):
                    denied = denied or w in _DENIED     # "free of moisture" does not mean wet
                    if w in opposites and not denied:
                        here.add(w)
            votes.update(here)
        best = votes.most_common(2)
        return best[0][0] if best and (len(best) == 1 or best[0][1] > best[1][1]) else None

    # -- Which words go together ------------------------------------------------
    def fits(self, words: Sequence[str]) -> float:
        """
        How well the content words of a sentence go together, from 0 to 1: "you wear a shoe" fits
        better than "you wear an ear". Two words go together when their definitions, and the
        definitions of the words in those, share words that few others use.
        """
        content = [e for w in words if w not in _LITTLE and (e := self.entry(w)) is not None]
        pairs = [self._related(a, b) for a, b in combinations(content, 2)]
        return math.fsum(pairs) / len(pairs) if pairs else 0.0

    def _related(self, a: str, b: str) -> float:
        def overlap(x: Dict[str, float], y: Dict[str, float]) -> float:
            return math.fsum(v * y[w] for w, v in x.items() if w in y)
        gists = [[self._gist(w, i) for i in range(min(self.SENSES, len(self.pages[w])))] for w in (a, b)]
        return max(overlap(x, y) for x in gists[0] for y in gists[1])

    def _gist(self, word: str, sense: int) -> Dict[str, float]:
        """The words that say what this one means, each weighted by how rare it is, at length 1."""
        if (word, sense) not in self._gists:
            if self._rare is None:
                used = Counter(w for senses in self.pages.values() for w in {w for s in senses[:3] for w in self._said(s)})
                self._rare = {w: math.log(len(self.pages) / (1 + n)) for w, n in used.items()}
            self.opened.add(word)
            said = self._said(self.pages[word][sense])
            weight = {word: 1.0, **{w: 1.0 for w in said if w != word}}
            for w in said:
                if w in self.pages:
                    self.opened.add(w)
                    for w2 in self._said(self.pages[w][0]):
                        weight[w2] = max(weight.get(w2, 0.0), self.READ_ON)
            most = math.log(len(self.pages))
            weight = {w: x * self._rare.get(w, most) for w, x in weight.items()}
            size = math.sqrt(math.fsum(x * x for x in weight.values()))
            # A small dictionary can give every word in a definition zero weight.
            self._gists[word, sense] = {w: x / size for w, x in weight.items()} if size else {}
        return self._gists[word, sense]

    def _said(self, sense: Sense) -> Set[str]:
        text = {e for w in re.findall("[a-z]+", sense.text) if w not in _LITTLE and (e := self.entry(w)) is not None}
        return text | {*sense.same, *sense.similar, *sense.broader, *sense.opposite}
