"""
Finding out from use alone that "went" belongs to "go".

Nobody tells a child so. What there is to go by: "went" stands where "walked" stands ("he _ to
school"), what follows it is what follows "go" ("_ to", "_ home", "_ outside"), "goed" is hardly ever
heard, and forms mostly begin like their word. `find_past` looks for that in plain sentences:

  1. The regular endings, known already, give the first pairs ("walk walked"), and those show what
     usually stands around a word for doing something and around one for having done it.
  2. Every other word that is used like "walked" is matched with the word it shares most company
     with, among those whose "-ed" form is missing. Each has to be the other's best match.

The company a word keeps is counted (what a Hebbian synapse per neighbour would hold) and compared by
computation, not by spiking neurons. Nothing here looks at the list of real forms.
"""

from __future__ import annotations

import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Sequence, Tuple

import numpy as np

from neurogenesis.word_forms.word_forms import Example, is_vowel

# Speech to American children (AO-CHILDES, from CHILDES), about 5 million words from the youngest to the
# oldest listeners. For research only, so it is downloaded and not kept in this repository.
SPEECH = "https://raw.githubusercontent.com/phueb/BabyBERTa/master/data/corpora/aochildes.txt"

NEIGHBOURS = 600                       # how many of the commonest words are noticed as company
AROUND = (-2, -1, 1, 2)
KIND_WEIGHTS = (0.5, 1.5, 1.0, 0.3)    # what stands before tells most about the kind of word ...
SAME_WEIGHTS = (0.0, 0.15, 1.0, 0.5)   # ... and what follows most about which word it is
BEGINS_ALIKE = 3.0
RATIO = 0.5                            # how much an unusual share of "went" to "go" counts against a pair
SURE = 6.5                             # below this a match is not believed
OFTEN = 20                             # how often a word must be heard to be thought about


class Match(NamedTuple):
    base: str
    form: str
    strength: float


def download_speech(folder: Path) -> List[List[str]]:
    path = Path(folder) / "aochildes.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SPEECH, path)
    return [line.split() for line in path.read_text(encoding="utf-8").splitlines()]


def with_ending(word: str, ending: str) -> List[str]:
    out = {word + ending}
    if not is_vowel(word, len(word) - 1) and word[-1] not in "wx":
        out.add(word + word[-1] + ending)
    if word.endswith("e"):
        out.add(word[:-1] + ending)
    if word.endswith("y") and ending != "ing":
        out.add(word[:-1] + "i" + ending)
    return sorted(out)


class Company:
    """Which words stand around each word."""

    def __init__(self, sentences: Iterable[Sequence[str]], at_least: int = 10):
        sentences = list(sentences)
        self.heard = Counter(w for s in sentences for w in s)
        self.words = [w for w, n in self.heard.items() if n >= at_least and w.isalpha()]
        self.index = {w: i for i, w in enumerate(self.words)}
        near = {w: i for i, (w, _) in enumerate(self.heard.most_common(NEIGHBOURS))}
        counts = np.zeros((len(self.words), len(AROUND), NEIGHBOURS + 2), dtype=np.float32)
        for s in sentences:
            ids = [near.get(w, NEIGHBOURS) for w in s]
            for i, w in enumerate(s):
                j = self.index.get(w)
                if j is not None:
                    for side, step in enumerate(AROUND):
                        k = i + step
                        counts[j, side, ids[k] if 0 <= k < len(s) else NEIGHBOURS + 1] += 1
        usual = counts.sum(0)
        self.of = np.sqrt(counts / counts.sum(-1, keepdims=True)) - np.sqrt(usual / usual.sum(-1, keepdims=True))
        self.of /= np.maximum(np.linalg.norm(self.of, axis=-1, keepdims=True), 1e-9)

    def usual(self, words: Sequence[str]) -> np.ndarray:
        """The company that words of one kind keep on average."""
        weight = np.sqrt([self.heard[w] for w in words])[:, None, None]
        mean = (self.of[[self.index[w] for w in words]] * weight).sum(0)
        return mean / np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-9)


def find_past(company: Company) -> Tuple[List[Tuple[str, str]], List[Match]]:
    """The regular pairs and the exceptions it believes in, surest first."""
    index, heard = company.index, company.heard
    has: Dict[str, Dict[str, List[str]]] = {
        w: {e: [f for f in with_ending(w, e) if f in index and f != w] for e in ("s", "ing", "ed")} for w in company.words if len(w) > 1
    }
    doing = [w for w in has if len(w) > 2 and has[w]["ing"] and has[w]["ed"]]
    things = [w for w in has if len(w) > 2 and has[w]["s"] and not has[w]["ing"] and not has[w]["ed"]]
    kinds = {
        "do": doing, "did": [f for w in doing for f in has[w]["ed"]], "doing": [f for w in doing for f in has[w]["ing"]],
        "does": [f for w in doing for f in has[w]["s"]], "thing": things, "things": [f for w in things for f in has[w]["s"]],
    }
    usual = np.stack([company.usual(ws) for ws in kinds.values()])
    fits = np.einsum("wsn,ksn,s->wk", company.of, usual, np.array(KIND_WEIGHTS))
    names = list(kinds)

    def used_as(word: str, kind: str) -> bool:
        return names[int(fits[index[word]].argmax())] == kind

    regular = [
        (w, f) for w in has for f in has[w]["ed"] if heard[w] >= OFTEN and used_as(w, "do") and used_as(f, "did")
    ]
    ratios = np.log([heard[f] / heard[w] for w, f in regular])
    known = {f for w in has for f in has[w]["ed"]}
    forms = [w for w in has if heard[w] >= OFTEN and used_as(w, "did") and w not in known and not any(has[w].values())]
    bases = [w for w in has if heard[w] >= OFTEN and used_as(w, "do") and has[w]["ing"]
             and 20 * sum(heard[f] for f in has[w]["ed"]) <= heard[w]]
    if not forms or not bases or not regular:
        return regular, []
    alike = np.einsum(
        "fsn,bsn,s->fb", company.of[[index[f] for f in forms]], company.of[[index[b] for b in bases]], np.array(SAME_WEIGHTS), optimize=True,
    )
    strength = sum((alike - alike.mean(axis, keepdims=True)) / alike.std(axis, keepdims=True) for axis in (0, 1))
    strength += BEGINS_ALIKE * np.array([[f[0] == b[0] for b in bases] for f in forms])
    ratio = np.log([heard[f] for f in forms])[:, None] - np.log([heard[b] for b in bases])[None]
    strength -= RATIO * ((ratio - ratios.mean()) / max(ratios.std(), 0.3)) ** 2
    found = []
    for i, form in enumerate(forms):
        j = int(strength[i].argmax())
        if int(strength[:, j].argmax()) == i and strength[i, j] > SURE:
            found.append(Match(bases[j], form, float(strength[i, j])))
    return regular, sorted(found, key=lambda m: -m.strength)


def as_lessons(company: Company, regular: Sequence[Tuple[str, str]], found: Sequence[Match]) -> List[Tuple[Example, int]]:
    """What it worked out, as words to practise, as often as each form is heard."""
    pairs = [*regular, *((m.base, m.form) for m in found)]
    return [(Example(b, "before", f), company.heard[f]) for b, f in pairs]
