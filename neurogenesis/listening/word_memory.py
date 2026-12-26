"""
Words that were found help to find more words, and to hear them in unclear recordings.

`WordMemory` starts from the words that a `WordFinder` cut out of clear speech. It counts how often each was
found and which came after which. Then the words compete for every utterance: the row of words wins that is
most familiar as a whole. A stretch that is no known word yet may win too, if it begins and ends like the
words known so far. Every word holds a vowel (babies refuse a lone consonant as a word: Norris et al. 1997).

`WordHearer` listens to recordings with those words in mind. At every moment each known word is matched with
what a `RunningEar` hears, and at the end the best row of words is kept. What fits no word is heard as single
sounds.

Nothing here is told where a word ends, and nothing uses gradients: it is counting, and choosing the best
row of words. In clear speech spiking neurons choose (`WordRace`). Looking up how familiar a word is, and all
that `WordHearer` does, are computed.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.listening.running_ear import CENTRE, STEP, RunningEar
from neurogenesis.listening.word_race import Contest, WordRace

VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
Word = Tuple[str, ...]
START, END, EDGE = ("<",), (">",), "#"   # of an utterance, and of a word
LONGEST = 14                             # sounds in a word
OPEN = 4                                 # words before that are kept in mind at each place


def words_between(utterance: Sequence[str], breaks: Sequence[bool]) -> List[Word]:
    if len(breaks) != max(len(utterance) - 1, 0):
        raise ValueError("expected one boundary decision between adjacent sounds")
    if len(utterance) == 0:
        return []
    at = [0] + [i for i, b in enumerate(breaks, 1) if b] + [len(utterance)]
    return [tuple(utterance[a:b]) for a, b in zip(at, at[1:])]


class WordMemory:
    NEW = (1000.0, 30.0)     # readiness for a new word: at first, and for every kind of word known
    NEIGHBOURS = 1000.0      # how much must be heard after a word before its followers count for much
    LIKE_WORDS = 50.0        # the same for sounds after a sound inside words
    CLOSING = 0.25           # chance, before anything is heard, that a word ends after a sound

    TOGETHER = 20            # utterances that compete before anything is learned from them, with spikes

    def __init__(self, vowels: Optional[frozenset] = VOWELS, spikes: bool = True):
        """`vowels`: sounds of which every word needs one. None when it is not known which sounds are vowels.
        `spikes`: spiking neurons (`WordRace`) find the most familiar row of words. The computed
        alternative keeps the best OPEN predecessors per boundary and learns after each utterance."""
        self.vowels = vowels
        self.race = WordRace(LONGEST) if spikes else None
        self.words: Counter = Counter()
        self.after: Counter = Counter()        # (word, next word)
        self.before_any: Counter = Counter()   # word, whatever comes next
        self.total = self.kinds = 0
        self.sounds: Counter = Counter()
        self.common: Dict[Optional[str], float] = {None: 1.0}   # share of each sound; None: one never heard
        self._inside: Counter = Counter()      # (sound, next sound) in words, every known word counted once
        self._inside_any: Counter = Counter()

    def _count(self, row: Sequence[Word], by: int) -> None:
        if not row:
            return
        for w in row:
            had = self.words[w]
            self.words[w] = had + by
            if had == 0 or had + by == 0:      # a new word, or one that is given up
                self.kinds += by
                spelled = (EDGE,) + w + (EDGE,)
                for a, b in zip(spelled, spelled[1:]):
                    self._inside[a, b] += by
                    self._inside_any[a] += by
        self.total += by * len(row)
        row = [START, *row, END]
        for a, b in zip(row, row[1:]):
            self.after[a, b] += by
            self.before_any[a] += by

    def _next_sound(self, a: str, b: str) -> float:
        if b == EDGE:
            plain = self.CLOSING
        else:
            plain = (1.0 if a == EDGE else 1.0 - self.CLOSING) * self.common.get(b, self.common[None])
        return (self._inside[a, b] + self.LIKE_WORDS * plain) / (self._inside_any[a] + self.LIKE_WORDS)

    def cut(self, utterance: Sequence[str]) -> List[Word]:
        """The most familiar row of words for these sounds."""
        u, n = tuple(utterance), len(utterance)
        new = self.NEW[0] + self.NEW[1] * self.kinds
        opens, closes = [self._next_sound(EDGE, x) for x in u], [self._next_sound(x, EDGE) for x in u]
        goes_on = [1.0] + [self._next_sound(a, b) for a, b in zip(u, u[1:])]
        best: List[Dict[Word, tuple]] = [{} for _ in range(n + 1)]   # by the last word: how good, where it began, the word before
        best[0][START] = (0.0, None, None)
        for i in range(n):
            rows = sorted(best[i].items(), key=lambda x: -x[1][0])[:OPEN]
            if not rows:
                continue
            like, vowel = opens[i], self.vowels is None
            for j in range(i + 1, min(n, i + LONGEST) + 1):
                if j > i + 1:
                    like *= goes_on[j - 1]
                vowel = vowel or u[j - 1] in self.vowels
                if not vowel and not (i == 0 and j == n):
                    continue
                w = u[i:j]
                alone = (self.words.get(w, 0) + new * like * closes[j - 1]) / (self.total + new)
                for before, (good, _, _) in rows:
                    x = good + math.log((self.after.get((before, w), 0) + self.NEIGHBOURS * alone) / (self.before_any.get(before, 0) + self.NEIGHBOURS))
                    if w not in best[j] or best[j][w][0] < x:
                        best[j][w] = (x, i, before)
        if not best[n]:
            return [u]
        last = max(best[n], key=lambda w: best[n][w][0] + math.log(self._stops(w)))
        row, j = [], n
        while j > 0:
            _, i, before = best[j][last]
            row.append(last)
            j, last = i, before
        return row[::-1]

    def _contest(self, utterance: Sequence[str]) -> Optional[Contest]:
        """Candidate words and transition costs, or None when no sequence can cover the sounds."""
        u, n = tuple(utterance), len(utterance)
        new = self.NEW[0] + self.NEW[1] * self.kinds
        opens, closes = [self._next_sound(EDGE, x) for x in u], [self._next_sound(x, EDGE) for x in u]
        goes_on = [1.0] + [self._next_sound(a, b) for a, b in zip(u, u[1:])]
        starting: List[list] = [[] for _ in range(n)]
        ending: List[list] = [[] for _ in range(n + 1)]
        ending[0].append((-1, START, self.before_any.get(START, 0) + self.NEIGHBOURS))
        for i in range(n):
            if not ending[i]:
                continue   # no sequence of eligible words reaches this point
            like, vowel = opens[i], self.vowels is None
            for j in range(i + 1, min(n, i + LONGEST) + 1):
                if j > i + 1:
                    like *= goes_on[j - 1]
                vowel = vowel or u[j - 1] in self.vowels
                if vowel or (i == 0 and j == n):
                    w = u[i:j]
                    starting[i].append((j, w, (self.words.get(w, 0) + new * like * closes[j - 1]) / (self.total + new) * self.NEIGHBOURS))
                    ending[j].append((i, w, self.before_any.get(w, 0) + self.NEIGHBOURS))
        if not ending[n]:
            return None
        rows, after = [], self.after
        for i in range(n):
            for h, before, heard in ending[i]:
                # a word that was never heard here before is as likely as it is anywhere
                rows += [(h, i, j, heard / (after.get((before, w), 0) + alone)) for j, w, alone in starting[i]]
        rows += [(h, n, n + 1, 1.0 / self._stops(w)) for h, w, _ in ending[n]]
        h, i, j, against = zip(*rows)
        return Contest(n, np.array(h), np.array(i), np.array(j), np.maximum(np.log(against), 0.0))

    def cut_all(self, utterances: Sequence[Sequence[str]]) -> List[List[Word]]:
        """Like `cut`, for several utterances."""
        if self.race is None:
            return [self.cut(u) for u in utterances]
        # As in cut(), leave the utterance whole if the length and vowel
        # constraints admit no complete path. Empty utterances contain no word.
        out = [[] if len(u) == 0 else [tuple(u)] for u in utterances]
        indices, contests = [], []
        for i, u in enumerate(utterances):
            if len(u) > 1 and (contest := self._contest(u)) is not None:
                indices.append(i)
                contests.append(contest)
        for i, ends in zip(indices, self.race.run(contests), strict=True):
            out[i] = [tuple(utterances[i][a:b]) for a, b in zip([0] + ends, ends)]
        return out

    def _stops(self, w: Word) -> float:
        return (self.after.get((w, END), 0) + 0.2 * self.NEIGHBOURS) / (self.before_any.get(w, 0) + self.NEIGHBOURS)

    def listen(self, utterances: Sequence[Sequence[str]], breaks: Optional[Sequence[Sequence[bool]]] = None) -> List[List[Word]]:
        """Hear utterances one after the other, cut each, and remember its words. `breaks`, as a `WordFinder`
        put them, are where to start from: every utterance is then cut anew with the others in mind."""
        first = None
        if breaks is not None:
            first = [words_between(u, b) for u, b in zip(utterances, breaks, strict=True)]
        for u in utterances:
            self.sounds.update(u)
        every = sum(self.sounds.values()) + 40
        self.common = {None: 1 / every, **{x: (n + 1) / every for x, n in self.sounds.items()}}
        if first is not None:
            for row in first:
                self._count(row, 1)
        out: List[List[Word]] = []
        step = 1 if self.race is None else self.TOGETHER
        for i in range(0, len(utterances), step):
            for row in first[i:i + step] if first is not None else ():
                self._count(row, -1)
            out += self.cut_all(utterances[i:i + step])
            for row in out[i:]:
                self._count(row, 1)
        return out

    def breaks(self, utterances: Sequence[Sequence[str]]) -> List[List[bool]]:
        """Whether a word ends after each sound but the last."""
        return [[k == len(w) - 1 for w in row for k in range(len(w))][:-1] for row in self.cut_all(utterances)]


class Place(NamedTuple):
    start: float            # seconds
    end: float
    word: Optional[Word]    # None: sounds that fit no known word. An empty word is silence.


class WordHearer:
    """Listens to recordings for the words of a `WordMemory`."""
    TRUST = 0.45            # in a single moment of what is heard
    FAMILIAR = 2.0          # weight of how familiar a row of words is
    NEIGHBOURS = 300.0      # as in `WordMemory`; less, since these words were heard far more often
    UNKNOWN = (20.0, 12.0)  # price of sounds that fit no word: to begin, and for every sound
    PAUSE = 3.0             # price of silence between words
    FIRST = (1.0, 2.0)      # weight of familiarity, and price of a word, while the words that may end at each moment are gathered
    KEPT = 20               # words that may end at each moment
    SKIP = -6.0             # leaving out the last third of a sound

    def __init__(self, ear: RunningEar, memory: WordMemory, words: int = 20000, heard: int = 4):
        """The `words` most familiar ones that were `heard` that often."""
        self.ear = ear
        number = {s: i for i, s in enumerate(ear.sounds)}
        known = [(w, n) for w, n in memory.words.most_common(words) if n >= heard and all(x in number for x in w)]
        if not known:
            raise ValueError("no sufficiently frequent word uses only sounds known to the ear")
        self.words = [w for w, _ in known]
        # words that begin alike are heard together as long as they are alike
        place: Dict[Word, int] = {}
        for long in range(1, max(map(len, self.words)) + 1):
            for w in self.words:
                if len(w) >= long and w[:long] not in place:
                    place[w[:long]] = len(place)
        self.sound = np.array([number[w[-1]] for w in place])
        self.came = np.array([place[w[:-1]] if len(w) > 1 else -1 for w in place])
        self.last = np.array([place[w] for w in self.words])
        self._familiar(memory, np.array([n for _, n in known], dtype=float))
        each = np.arange(3 * len(ear.sounds))
        self.stay = ear.follows[each, each]
        self.go = np.where(each % 3 < 2, ear.follows[each, np.minimum(each + 1, each[-1])], np.log(1 - np.exp(self.stay) + 1e-6))

    def _familiar(self, memory: WordMemory, times: np.ndarray) -> None:
        n, b = len(self.words), self.NEIGHBOURS
        index = {w: i for i, w in enumerate(self.words)}
        index[START] = n   # also stands for what comes after a pause or after unknown sounds
        share = times / times.sum()
        pairs = sorted((index[v] * (n + 1) + index[w], c) for (v, w), c in memory.after.items() if c > 0 and v in index and w in index and w != START)
        self.pairs = np.array([p for p, _ in pairs], dtype=np.int64)
        followed = np.zeros(n + 1)
        stops = np.zeros(n + 1)
        for (v, w), c in memory.after.items():
            if v in index:
                followed[index[v]] += c
                if w == END:
                    stops[index[v]] += c
        first, second = np.divmod(self.pairs, n + 1)
        self.pair_log = np.log((np.array([c for _, c in pairs]) + b * share[second]) / (followed[first] + b))
        self.alone, self.other = np.log(share), np.log(b / (followed + b))
        self.stops = np.log((stops + 0.1 * b) / (followed + b))

    def _after(self, before: np.ndarray, word: np.ndarray) -> np.ndarray:
        """How expected these words are after those before them (logarithm of the chance)."""
        if not len(self.pairs):   # every known word followed one outside the vocabulary
            return self.other[before] + self.alone[word]
        key = before * (len(self.words) + 1) + word
        at = np.minimum(np.searchsorted(self.pairs, key), len(self.pairs) - 1)
        return np.where(self.pairs[at] == key, self.pair_log[at], self.other[before] + self.alone[word])

    def _may_end(self, fits: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each moment, the likeliest words to end there, where each began, and how well each fits what is heard.
        Words are numbered; -1 are unknown sounds, -2 is silence, and -9 nothing."""
        nothing = -1e30
        n, sounds = len(self.sound), len(self.ear.sounds)
        parts = 3 * self.sound[:, None] + np.arange(3)          # of the ear's sounds, for each place in the words
        stay, go = self.stay[parts], self.go[parts]
        top, below = self.came < 0, np.maximum(self.came, 0)
        good, began = np.full((n, 3), nothing), np.zeros((n, 3), dtype=np.int64)
        price = self.FIRST[0] * self.alone - self.FIRST[1]
        # sounds on their own, the last being silence
        own = 3 * np.arange(sounds)[:, None] + np.arange(3)
        s_stay, s_go = self.stay[own], self.go[own]
        s_good, s_began = np.full((sounds, 3), nothing), np.zeros((sounds, 3), dtype=np.int64)
        enter = np.full(sounds, self.UNKNOWN[0])
        enter[-1] = self.PAUSE
        named = np.r_[np.arange(len(self.words)), np.full(sounds - 1, -1), -2]
        k = min(self.KEPT, len(named))
        word, start = np.full((len(fits) + 1, k), -9), np.zeros((len(fits) + 1, k), dtype=np.int64)
        fit = np.full((len(fits) + 1, k), nothing)
        came = np.zeros(len(fits) + 1)    # how good the best way is that has a word ending at each moment
        here = 0.0
        for t, f in enumerate(fits):
            onward, skipped = good[below, 2] + go[below, 2], good[below, 1] + self.SKIP
            by_skip = skipped > onward
            new = np.where(top, here, np.where(by_skip, skipped, onward))
            new_began = np.where(top, t, np.where(by_skip, began[below, 1], began[below, 2]))
            good, began = _step(good, began, stay, go, new, new_began, f[parts])
            # after one unknown sound another may follow
            ended = s_good[:-1, 2] + s_go[:-1, 2]
            j = int(ended.argmax())
            new, new_began = here - enter, np.full(sounds, t)
            more = ended[j] - self.UNKNOWN[1] > new
            more[-1] = False
            new[more], new_began[more] = ended[j] - self.UNKNOWN[1], s_began[j, 2]
            s_good, s_began = _step(s_good, s_began, s_stay, s_go, new, new_began, f[own])
            all_good = np.r_[good[self.last, 2] + go[self.last, 2] + price, s_good[:, 2] + s_go[:, 2]]
            all_began = np.r_[began[self.last, 2], s_began[:, 2]]
            best = np.argpartition(-all_good, k - 1)[:k]
            best = best[all_good[best] > nothing / 2]
            m, a = len(best), all_began[best]
            word[t + 1, :m], start[t + 1, :m] = named[best], a
            fit[t + 1, :m] = all_good[best] - came[a] - np.where(named[best] >= 0, price[np.maximum(named[best], 0)], 0.0)
            here = float(all_good[best].max()) if m else nothing
            came[t + 1] = here
        return word, start, fit

    def hear(self, heard: np.ndarray) -> List[Place]:
        """What was said in a recording (`used_to`)."""
        if len(heard) < 3:
            return []  # too short to finish the three parts of even one sound
        word, start, fit = self._may_end(self.TRUST * self.ear.fits(heard))
        n = len(self.words)
        good, came = np.full(word.shape, -1e30), np.full(word.shape, -1)
        for t in range(1, len(word)):
            m = int((word[t] != -9).sum())
            if not m:
                continue
            w, s = word[t, :m], start[t, :m]
            known, w_ = w >= 0, np.maximum(w, 0)
            first = fit[t, :m] + np.where(known, self.FAMILIAR * self._after(np.full(m, n), w_), 0.0)
            v = word[s]                                                   # the words that may have come before
            step = np.where(known[:, None], self.FAMILIAR * self._after(np.where(v >= 0, v, n), np.broadcast_to(w_[:, None], v.shape)), 0.0)
            step += np.where((w == -2)[:, None] & (v >= 0), self.FAMILIAR * self.stops[np.maximum(v, 0)], 0.0)
            ways = good[s] + step
            best = ways.argmax(axis=1)
            begins = s == 0
            good[t, :m] = np.where(begins, first, fit[t, :m] + ways[np.arange(m), best])
            came[t, :m] = np.where(begins, -1, best)
        out, t = [], len(word) - 1
        k = int(good[t].argmax())
        when = lambda moment: CENTRE + (moment - 0.5) * STEP
        while t > 0:
            w, s = int(word[t, k]), int(start[t, k])
            out.append(Place(when(s), when(t), () if w == -2 else None if w == -1 else self.words[w]))
            t, k = s, int(came[t, k])
        return out[::-1]


def _step(good, began, stay, go, new, new_began, fit):
    """One moment later: each third of a sound goes on, or the next one begins."""
    enter = np.column_stack([new, good[:, :2] + go[:, :2]])
    enter_began = np.column_stack([new_began, began[:, :2]])
    on = good + stay
    longer = on >= enter
    return np.where(longer, on, enter) + fit, np.where(longer, began, enter_began)
