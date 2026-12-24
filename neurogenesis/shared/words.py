"""
One meaning for each word about how things feel, whichever way it was learned.

A word like that always sets something apart: a hot thing from what is usual, the hotter of two
things from the other, a thing that was heated from what it was before. `Meanings` keeps one row
of links per word, from the word to the sensations, and learns it from all three:

  said about one thing      how it differs from what is usual
  said about one of two     how it differs from the other
  said when it changed      how it differs from before
  recalled                  things it remembers are compared in pairs; a word that was said of only
                            one of them goes with what sets the two apart

The rule is the same each time and local: a link moves towards how clearly its sensation differed.
So what a word means can be asked in another setting than the one it was heard in. That a word said
of the greater of two is also right for what is greater than usual is not learned; it is built in,
by keeping one row for both.

Learned as well is how far a word can be trusted next to others. "more" by itself is about number,
but in "more sweet" it goes with number no better than chance, so there it stops counting.

Words for what is done to things ("heat") are kept apart, by all that they change.
"""

from __future__ import annotations

import json
from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.shared.experience import N_FELT, Moment

N_QUALITIES = N_FELT + 1      # all sensations, and how many there are


def _sharp(links: np.ndarray, power: float) -> np.ndarray:
    """Mostly the strongest links, at length 1."""
    row = np.sign(links) * np.abs(links) ** power
    return row / max(float(np.linalg.norm(row)), 1e-12)


def _whole(felt: np.ndarray) -> np.ndarray:
    """All qualities; what was not sensed is NaN."""
    return np.append(np.asarray(felt, dtype=float), np.full(N_QUALITIES - len(felt), np.nan))


class Meanings:
    """Fulfils `shared.interfaces.WordMeanings`."""

    UNDERSTOOD = 0.4      # link strength from which a word means something
    MIN_RATE = 0.02       # links never settle completely
    TRUST_RATE = 0.1      # nor does trust
    SURE = 2.5            # link strength times the root of how often it was heard, beyond what chance would bring
    SETTLED = 10          # heard so often without meaning anything, a word is taken for a little one
    SHARP = 5.0           # how much the strongest links count when words are compared
    ALIKE = 0.45          # from here on two words mean the same
    ALIKE_DEEDS = 0.8
    PAIRS = 6000          # pairs of remembered things that are compared

    def __init__(self) -> None:
        self.links: Dict[str, np.ndarray] = {}
        self.times_heard: Dict[str, float] = {}
        self.compares: Dict[str, int] = {}                     # times it was all that told two things apart
        self.trust: Dict[str, Tuple[float, int]] = {}          # next to other words: how well it went with what was sensed
        self.deeds: Dict[str, np.ndarray] = {}                 # what changes, and how much whichever way
        self.times_done: Dict[str, int] = {}
        self.usual_change = np.full(N_QUALITIES, 0.25)
        self.usual = np.full(N_QUALITIES, 0.5)                 # over all things met, and how far things are from it
        self.spread = np.full(N_QUALITIES, 0.25)
        self.met = 0

    def __len__(self) -> int:
        return len(self.links)

    # -- Learning --------------------------------------------------------------------
    def hear(self, words: Sequence[str], before: Moment, after: Optional[Moment] = None, *, doing: bool = False) -> None:
        """
        Words said about a thing (`before` alone), about `after` as against `before` (another thing, or
        the same one earlier), or, with `doing`, about what is being done to it.
        """
        if after is None:
            self.hear_of(words, before.felt)
        elif doing:
            self._hear_deed(words, before.felt, after.felt)
        else:
            self.hear_of(words, after.felt, before.felt)

    def hear_of(self, words: Sequence[str], this: np.ndarray, other: Optional[np.ndarray] = None) -> None:
        """Words said about `this`, with or without another thing to compare it with. Both may be 24 or 25 numbers."""
        this = _whole(this)
        if other is None:
            self.meet(this)
            seen = np.tanh(2.0 * (this - self.usual) / self.spread)
        else:
            differs = this - _whole(other)
            sensed = np.isfinite(differs)
            self.usual_change[sensed] += 0.02 * (np.abs(differs) - self.usual_change)[sensed]
            seen = np.tanh(2.0 * differs / self.usual_change)
        words = list(dict.fromkeys(w for w in words if w.isalnum()))
        understood = [w for w in words if self.sure(w)]
        unsettled = [w for w in words if w not in understood and self.times_heard.get(w, 0) < self.SETTLED]
        trusted = {w: self._trusted(w, {*understood, *unsettled}) for w in words}
        if len(understood) > 1:
            for w in understood:
                k = self.about(w)[0]
                if np.isfinite(seen[k]):
                    mean, n = self.trust.get(w, (0.0, 0))
                    agrees = float(np.sign(self.links[w][k]) * seen[k])
                    self.trust[w] = mean + max(1.0 / (n + 1), self.TRUST_RATE) * (agrees - mean), n + 1
        for w in words:
            self.times_heard[w] = self.times_heard.get(w, 0) + 1
            old = self.links.get(w, np.zeros(N_QUALITIES))
            rate = max(1.0 / self.times_heard[w], self.MIN_RATE)
            if w in understood and w in self.compares:      # "more" does not change where another word explains what is sensed
                rate *= 0.0 if set(understood) - {w} else trusted[w]
            self.links[w] = np.where(np.isfinite(seen), old + rate * (seen - old), old)
            if other is not None and not set(understood) - {w}:
                self.compares[w] = self.compares.get(w, 0) + 1

    def meet(self, felt: np.ndarray) -> None:
        """Get to know what is usual."""
        felt = _whole(felt)
        sensed = np.isfinite(felt)
        self.met += 1
        rate = max(1.0 / self.met, 0.002)
        self.usual[sensed] += rate * (felt - self.usual)[sensed]
        if self.met > 1:
            self.spread[sensed] += rate * (np.maximum(np.abs(felt - self.usual), 0.02) - self.spread)[sensed]

    def recall(self, memories: Iterable[Tuple[Sequence[str], np.ndarray]], seed: int = 0) -> None:
        """
        Go over remembered things and what was said of them, two at a time. A word said of only one of
        the two learns from what sets them apart, and the fewer such words there are, the more.
        """
        memories = list(memories)
        rng = np.random.default_rng(seed + 98_000)
        for i in rng.permutation(len(memories)):
            self.meet(memories[int(i)][1])
        if len(memories) < 2:
            return
        felt = np.array([_whole(f) for _, f in memories])
        a, b = rng.integers(len(memories), size=(2, self.PAIRS))
        differs = felt[a] - felt[b]
        usual = np.maximum(np.abs(np.where(np.isfinite(differs), differs, 0.0)).mean(axis=0), 0.02)
        seen = np.nan_to_num(np.tanh(2.0 * differs / usual))
        words = sorted({w for said, _ in memories for w in said})
        said = np.array([[w in m[0] for w in words] for m in memories])
        only = said[a] & ~said[b]
        share = only / np.maximum(only.sum(axis=1), 1)[:, None]
        heard, total = said.sum(axis=0), share.sum(axis=0)
        for w, times, row, weight in zip(words, heard, share.T @ seen, total):
            if weight == 0:
                continue
            old, before = self.links.get(w, np.zeros(N_QUALITIES)), self.times_heard.get(w, 0)
            self.links[w] = old + times / (before + times) * (row / weight - old)
            self.times_heard[w] = int(before + times)

    def told(self, word: str, means: str) -> None:
        """Take over all that `means` is linked to. It can still change with what is heard later."""
        if means in self.links and word != means:
            self.links[word] = self.links[means].copy()
            self.times_heard[word] = min(self.times_heard[means], 20)
            self.trust.pop(word, None)
            self.compares.pop(word, None)
            if means in self.compares:
                self.compares[word] = 1

    def _hear_deed(self, words: Sequence[str], before: np.ndarray, after: np.ndarray) -> None:
        row = self._change(before, after)
        for w in dict.fromkeys(w for w in words if w.isalnum()):
            n = self.times_done[w] = self.times_done.get(w, 0) + 1
            old = self.deeds.get(w, np.zeros(2 * N_FELT))
            self.deeds[w] = old + max(1.0 / n, self.MIN_RATE) * (row - old)

    def _change(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        change = np.nan_to_num(np.tanh(2.0 * (_whole(after) - _whole(before)) / self.usual_change))[:N_FELT]
        return np.concatenate([change, np.abs(change)])

    # -- Asking ----------------------------------------------------------------------
    def strength(self, word: str) -> float:
        return float(np.abs(self.links[word]).max()) if word in self.links else 0.0

    def sure(self, word: str) -> bool:
        """Whether it has a meaning that is not just what it happened to be heard with so far."""
        strength = self.strength(word)
        return strength >= self.UNDERSTOOD and strength * np.sqrt(min(self.times_heard[word], 1 / self.MIN_RATE)) >= self.SURE

    def about(self, word: str) -> Tuple[int, int]:
        """The sensation a word is most about, and which way."""
        quality = int(np.argmax(np.abs(self.links[word])))
        return quality, int(np.sign(self.links[word][quality]))

    def comparing(self) -> List[str]:
        """Words that by themselves tell two things apart, such as "hotter"."""
        return [w for w in self.links if self.compares.get(w) and self.strength(w) >= self.UNDERSTOOD]

    def _trusted(self, word: str, company: Collection[str]) -> float:
        if word not in self.trust or not set(company) - {word}:
            return 1.0
        return float(np.clip(self.trust[word][0], 0.0, 1.0))

    def leans(self, word: str) -> bool:
        """Whether it has turned out not to count next to other words, as "more" does not in "more sweet"."""
        return word in self.trust and self._trusted(word, {""}) < self.UNDERSTOOD

    def decides(self, words: Sequence[str], unknown: Collection[str] = ()) -> Optional[str]:
        """The word that tells what a sentence is about. `unknown` are words in it that may matter, but were never explained."""
        understood = [w for w in dict.fromkeys(words) if self.strength(w) >= self.UNDERSTOOD]
        counts = {w: self.strength(w) * self._trusted(w, {*understood, *unknown}) for w in understood}
        word = max(counts, key=counts.get, default=None)
        # One that compares by itself, as "more" does, may be out of place next to others; a word for a quality is not
        return word if word is not None and (word not in self.compares or counts[word] >= self.UNDERSTOOD) else None

    def like(self, word: str, among: Collection[str]) -> Optional[str]:
        """The word `among` those it knows that means the same, if there is one."""
        if not self.sure(word):
            return None
        own = _sharp(self.links[word], self.SHARP)
        alike = {w: float(own @ _sharp(self.links[w], self.SHARP)) for w in among if self.strength(w) >= self.UNDERSTOOD}
        best = max(alike, key=alike.get, default=None)
        return best if best is not None and alike[best] >= self.ALIKE else None

    def has_own(self, word: str) -> bool:
        """Whether it stands for a sensation, and not only for telling two things apart."""
        return self.sure(word) and self.about(word)[0] < N_FELT and not self.compares.get(word)

    def deed_like(self, word: str, among: Collection[str]) -> Optional[str]:
        """The same for words for what is done to things."""
        if word not in self.deeds:
            return None
        own = _sharp(self.deeds[word], 1.0)
        alike = {w: float(own @ _sharp(self.deeds[w], 1.0)) for w in among if w in self.deeds}
        best = max(alike, key=alike.get, default=None)
        return best if best is not None and alike[best] >= self.ALIKE_DEEDS else None

    def fits(self, word: str, before: Moment, after: Optional[Moment] = None) -> float:
        """Above zero if the word is right for this thing, or for what sets `after` apart from `before`."""
        if after is not None and self.strength(word) < self.UNDERSTOOD and word in self.deeds:
            return float(_sharp(self.deeds[word], 1.0) @ _sharp(self._change(before.felt, after.felt), 1.0)) - self.ALIKE_DEEDS
        return self.fits_felt(word, before.felt) if after is None else self.fits_felt(word, after.felt, before.felt)

    def fits_felt(self, word: str, this: np.ndarray, other: Optional[np.ndarray] = None) -> float:
        if self.strength(word) < self.UNDERSTOOD:
            return 0.0
        apart, by = (self.usual, self.spread) if other is None else (_whole(other), self.usual_change)
        seen = np.nan_to_num(np.tanh(2.0 * (_whole(this) - apart) / by))
        return float(_sharp(self.links[word], self.SHARP) @ seen)

    # -- Keeping ---------------------------------------------------------------------
    def state(self) -> Dict[str, Any]:
        """Everything as arrays, to be saved with whatever else there is."""
        return {
            "meanings_links": np.array(list(self.links.values())).reshape(-1, N_QUALITIES),
            "meanings_deeds": np.array(list(self.deeds.values())).reshape(-1, 2 * N_FELT),
            "meanings_usual": np.stack([self.usual_change, self.usual, self.spread]),
            "meanings_json": json.dumps({
                "words": list(self.links), "times_heard": self.times_heard, "compares": self.compares, "trust": self.trust,
                "deeds": list(self.deeds), "times_done": self.times_done, "met": self.met,
            }),
        }

    @classmethod
    def restore(cls, data: Mapping[str, Any]) -> "Meanings":
        """What `state` gave; an empty store if the file is older than this."""
        out = cls()
        if "meanings_json" not in data:
            return out
        meta = json.loads(str(data["meanings_json"]))
        out.links = {w: row.copy() for w, row in zip(meta["words"], data["meanings_links"])}
        out.deeds = {w: row.copy() for w, row in zip(meta["deeds"], data["meanings_deeds"])}
        out.usual_change, out.usual, out.spread = (row.copy() for row in data["meanings_usual"])
        out.times_heard, out.compares, out.times_done, out.met = (meta[k] for k in ("times_heard", "compares", "times_done", "met"))
        out.trust = {w: (float(mean), int(n)) for w, (mean, n) in meta["trust"].items()}
        return out
