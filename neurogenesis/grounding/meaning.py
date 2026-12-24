"""
Learning what words mean from what is sensed while they are heard.

Every word has synapses from the cells of three senses (`senses.py`): for things, for where they
are and for what happens. A synapse grows when its cell fires more often with the word than
without it, up to the logarithm of that ratio, which a synapse can find from its own two ends
divided among cells that usually fire together (Nessler et al. 2013, "Bayesian computation emerges in generic cortical microcircuits through
spike-timing-dependent plasticity"). A word that is heard with anything and everything, such as
"the", keeps weak synapses and so means nothing. Nobody says which word goes with what, or
whether a word is a noun, a verb or a preposition.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.grounding.senses import SENSES, Cells


class Meanings:
    """The synapses from one sense to all words."""
    CAUTION = 2.0          # experiences of what is common anyway that a new word starts from

    DOUBT = 1.0            # spreads by which a cell must differ from its usual rate to keep a synapse
    TESTED = 3             # times that a word must have been checked before its own record counts;
    HOPE, HOPE_FIT = 2.5, 0.7      # until then it is taken to be fairly clear, and things to fit it less than its memory

    OF_WORDS = ("heard", "together", "fits", "other", "wary", "mended")      # what is kept for each word

    def __init__(self, share: np.ndarray, room: int = 64):
        n_cells, self.share = len(share), share
        self.heard = np.zeros(room)
        self.together = np.zeros((room, n_cells))     # how often each cell fired with the word
        self.all = 1.0
        self.common = np.full(n_cells, 0.5)           # how often each cell fires anyway
        # How strongly a word answers when it is said of what is sensed, and otherwise: count, mean, squares
        self.fits, self.other = np.zeros((room, 3)), np.zeros((room, 3))
        self.wary = np.zeros(room)                    # how much more evidence than usual the word needs, after it was used wrongly
        self.mended = np.zeros((room, n_cells))       # how synapses changed when the word was mixed up with another one

    def grow(self, room: int) -> None:
        for name in self.OF_WORDS:
            old = getattr(self, name)
            new = np.zeros((room, *old.shape[1:]))
            new[: len(old)] = old
            setattr(self, name, new)

    def learn(self, ids: np.ndarray, fired: np.ndarray) -> None:
        self.all += 1.0
        self.common += (fired - self.common) / self.all
        self.heard[ids] += 1.0
        self.together[ids] += fired

    def synapses(self, ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Strengths from ON and OFF cells; negative ones are made positive by a shift that all cells share."""
        base = np.clip(self.common, 0.01, 0.99)
        p = (self.together[ids] + self.CAUTION * base) / (self.heard[ids, None] + self.CAUTION)
        # Differences that chance alone could have made leave no synapse
        chance = self.DOUBT * np.sqrt(base * (1 - base) / (self.heard[ids, None] + self.CAUTION))
        p = base + np.sign(p - base) * np.maximum(np.abs(p - base) - chance, 0.0)
        p = np.clip(p, 0.003, 0.997)
        mended = self.mended[ids]
        return (self.share * np.log(p / base) + mended * (1 - self.common),
                self.share * np.log((1 - p) / (1 - base)) - mended * self.common)

    def evidence(self, ids: np.ndarray, fired: np.ndarray) -> np.ndarray:
        """(words, things): how much better each thing fits each word than anything else would."""
        on, off = self.synapses(ids)
        return (on - off) @ np.atleast_2d(fired).T.astype(np.float64) + off.sum(axis=1)[:, None]

    @staticmethod
    def _count(stats: np.ndarray, ids: np.ndarray, value: np.ndarray) -> None:
        stats[ids, 0] += 1
        delta = value - stats[ids, 1]
        stats[ids, 1] += delta / stats[ids, 0]
        stats[ids, 2] += delta * (value - stats[ids, 1])

    def compare(self, ids: np.ndarray, said_of: np.ndarray, others: np.ndarray) -> None:
        """
        Notice how the words answer to what they are said of, and to what fits them least of a few
        other things: many things are hard, so any single one could well be hard too.
        """
        self._count(self.fits, ids, self.evidence(ids, said_of)[:, 0])
        self._count(self.other, ids, self.evidence(ids, others).min(axis=1))

    def correct(self, word: int, too_eager: bool, step: float) -> None:
        """Somebody disagreed: the word was used of something that it does not fit, or was not used where it does."""
        self.wary[word] += step if too_eager else -step

    def mix_up(self, said: int, rivals: np.ndarray, fired: np.ndarray, step: float, margin: float = 1.0) -> Optional[int]:
        """
        Somebody said the word `said` where one of its `rivals` came to mind as strongly, or nearly so:
        the cells that fire now, and those that are silent, get stronger synapses to the one and weaker
        ones to the other. Each synapse needs only its own cell, how often that fires, and which of the two words
        it is on. Returns the other word, if there was one.
        """
        fit = self.evidence(np.r_[said, rivals], fired)[:, 0]
        worst = int(np.argmax(fit[1:]))
        if fit[0] - fit[1 + worst] >= margin:
            return None
        change = step * self.share * (fired - self.common)
        self.mended[said] += change
        self.mended[rivals[worst]] -= change
        return int(rivals[worst])

    def clarity(self, ids: np.ndarray) -> np.ndarray:
        """How clearly the words tell what they are said of from everything else, in spreads."""
        n, m, s = self.fits[ids].T
        k, o, q = self.other[ids].T
        spread = np.sqrt((s + q) / np.maximum(n + k - 2, 1)) + 1e-6
        known = np.where(np.minimum(n, k) >= self.TESTED, (m - o) / spread, self.HOPE)
        return np.where(self.heard[ids] > 0, known, 0.0)

    def landmarks(self, ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The evidence to expect for what each word is said of, and for anything else."""
        on, off = self.synapses(ids)
        typical = self.together[ids] / np.maximum(self.heard[ids, None], 1.0)
        fits = self.HOPE_FIT * (on * typical + off * (1 - typical)).sum(axis=1)
        other = (on * self.common + off * (1 - self.common)).sum(axis=1)
        tested = np.minimum(self.fits[ids, 0], self.other[ids, 0]) >= self.TESTED
        fits, other = np.where(tested, self.fits[ids, 1], fits), np.where(tested, self.other[ids, 1], other)
        return np.maximum(fits, other + 1e-3), other

    def answer(self, ids: np.ndarray, fired: np.ndarray) -> np.ndarray:
        """1 for what the word is usually said of, 0 for anything else."""
        fits, other = self.landmarks(ids)
        return (self.evidence(ids, fired) - other[:, None]) / (fits - other)[:, None]


class Lexicon:
    """All words heard so far, with what each of them means to each sense."""
    CLEAR = 1.9            # clarity below which a word means nothing to a sense

    def __init__(self, cells: Dict[str, Cells]):
        self.cells = cells
        self.ids: Dict[str, int] = {}
        self.senses: Dict[str, Meanings] = {s: Meanings(cells[s].share) for s in SENSES}

    def __len__(self) -> int:
        return len(self.ids)

    def hear(self, words: List[str]) -> np.ndarray:
        """The neurons for these words; new words get new ones."""
        for w in words:
            if w not in self.ids:
                self.ids[w] = len(self.ids)
        room = len(self.senses[SENSES[0]].heard)
        if len(self.ids) > room:
            for m in self.senses.values():
                m.grow(2 * room)
        return np.array([self.ids[w] for w in dict.fromkeys(words)])

    def clarity(self, word: str) -> Dict[str, float]:
        i = self.ids.get(word)
        if i is None:
            return {s: 0.0 for s in SENSES}
        return {s: float(m.clarity(np.array([i]))[0]) for s, m in self.senses.items()}

    def kind(self, word: str) -> Optional[str]:
        """The sense that a word is about, or None for a little word."""
        clarity = self.clarity(word)
        best = max(clarity, key=clarity.get)
        return best if clarity[best] >= self.CLEAR else None
