"""
Weighing a sentence against what there is to see, with spiking neurons.

`WordCells`: for every heard word a few cells with rising thresholds, driven through the word's
synapses by the cells of one sense. The likelier it is that the word can be said of a thing or
film, the more of them fire: from none for "surely not" to all for "surely". A clear word is soon
sure; a vague one never is. `Choice`: one neuron per thing or film (in each way it can be thought of) adds up what the
word cells of all heard words send it. All are then pushed towards their threshold at the same
slow pace; the one with the most support fires first and silences the rest.

The strengths of the synapses are what `meaning.py` has learned, set for the words at hand
before each sentence; spikes are handed from one network to the next.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork, SimulationResult
from neurogenesis.grounding.meaning import Meanings

# Each cell of a word fires if the word is at least this likely to fit (as a logarithm), and adds the step from the cell below it
LEVELS = np.array([-4.0, -3.4, -2.8, -2.3, -1.8, -1.4, -1.05, -0.75, -0.5, -0.3, -0.17, -0.08, -0.03])
STEPS = np.diff(LEVELS, prepend=-4.6).astype(np.float32)
CLEAREST = 3.0           # no word is taken to be clearer than this


def _check(result: SimulationResult) -> SimulationResult:
    if not result.is_strictly_sequential():
        raise AssertionError("simultaneous spikes")
    return result


class WordCells:
    WORDS = 10              # words about the same sense that can be held in mind at once

    def __init__(self, n_cells: int, seed: int = 0):
        self.n = n_cells
        self.net = net = EventDrivenSpikingNetwork(seed)
        slow = dict(tau_m=1e6, tau_ref=1e4, theta_adapt_inc=0.0, heterogeneity=0.0)
        size = self.WORDS * len(LEVELS)
        net.add_population("sense", "SENSES", 2 * n_cells, is_input=True, tau_m=5.0, theta_base=1.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("word", "WERNICKE", size, **slow)
        net.add_projection("sense->word", "sense", "word", w_max=20.0, delay_range=(1.0, 1.2),
                           weights_matrix=np.ones((2 * n_cells, size), np.float32))
        net.compile()
        self._group, self._words = net.groups["sense->word"].slice, net.populations["word"].slice

    def listen(self, meanings: Meanings, ids: np.ndarray) -> None:
        """Hold these words in mind."""
        if len(ids) > self.WORDS:
            raise ValueError("too many words at once")
        on, off = meanings.synapses(ids)
        shift = np.minimum(on, off)
        fits, other = meanings.landmarks(ids)
        weights = np.zeros((2 * self.n, self.WORDS, len(LEVELS)), np.float32)
        weights[: self.n, : len(ids)] = (on - shift).T[..., None]
        weights[self.n:, : len(ids)] = (off - shift).T[..., None]
        self.net.syn_weight[self._group] = weights.ravel()
        clear = np.clip(meanings.clarity(ids), 1e-3, CLEAREST)[:, None]
        # The likelihood that a word fits rises with the evidence, the more steeply the clearer the word
        halfway = 0.5 + meanings.wary[ids, None] + (LEVELS - np.log1p(-np.exp(LEVELS))) / clear ** 2
        needed = np.full((self.WORDS, len(LEVELS)), 1e6, np.float32)
        needed[: len(ids)] = np.maximum(
            other[:, None] + halfway * (fits - other)[:, None] - shift.sum(axis=1)[:, None], 1e-3)
        self.net.theta_base[self._words] = needed.ravel()

    def answer(self, fired: np.ndarray) -> np.ndarray:
        """(WORDS, LEVELS): which cells of the words held in mind fire for what is sensed."""
        cells = np.r_[np.flatnonzero(fired), self.n + np.flatnonzero(~fired)].astype(np.int32)
        times = 0.5 + 0.002 * np.arange(len(cells))
        result = _check(self.net.run(times, cells, np.full(len(cells), 1.5, np.float32), t_max=20.0))
        return result.spike_counts[self._words].reshape(self.WORDS, -1) > 0


class Choice:
    MOST, WORDS = 48, 2 * WordCells.WORDS      # choices, and words that count, at once
    THRESHOLD, PUSH, PUSH_MS = 40.0, 0.02, 0.05

    def __init__(self, seed: int = 0):
        self.net = net = EventDrivenSpikingNetwork(seed)
        n = self.MOST * self.WORDS * len(LEVELS)
        slow = dict(tau_ref=1e4, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("word", "WERNICKE", n, is_input=True, tau_m=5.0, theta_base=1.0, **slow)
        net.add_population("choice", "PFC", self.MOST, tau_m=1e6, theta_base=self.THRESHOLD, **slow)
        net.add_population("silence", "PFC", 1, is_inhibitory=True, tau_m=5.0, theta_base=0.5, **slow)
        own = np.repeat(np.eye(self.MOST, dtype=np.float32), self.WORDS * len(LEVELS), axis=0)
        own *= np.tile(STEPS, self.MOST * self.WORDS)[:, None]
        net.add_projection("word->choice", "word", "choice", w_max=2.0, delay_range=(1.0, 1.2), weights_matrix=own)
        net.add_projection("choice->silence", "choice", "silence", w_init_range=(1.0, 1.0), w_max=1.0, delay_range=(0.005, 0.01))
        net.add_projection("silence->choice", "silence", "choice", w_init_range=(-90.0, -90.0), w_min=-90.0, w_max=0.0, delay_range=(0.005, 0.01))
        net.compile()
        self._first = net.populations["choice"].start_idx

    def choose(self, votes: Sequence[np.ndarray], n: int) -> int:
        """`votes` holds for each word which of its cells fire for each of the `n` choices: (n, LEVELS)."""
        if n > self.MOST or len(votes) > self.WORDS:
            raise ValueError("too much to choose from at once")
        active = np.zeros((self.MOST, self.WORDS, len(LEVELS)), bool)
        for w, cells in enumerate(votes):
            active[:n, w] = cells
        ids = np.flatnonzero(active)
        most = len(votes) * float(STEPS.sum()) + 0.5
        steps = np.arange(int(1.05 * most / self.PUSH) + 5)
        times, cells, currents = [0.5 + 0.002 * np.arange(len(ids))], [ids], [np.full(len(ids), 1.5)]
        for k in range(n):
            push = np.full(len(steps), self.PUSH)
            push[0] += self.THRESHOLD - most
            times.append(20.0 + steps * self.PUSH_MS + 0.001 * k)
            cells.append(np.full(len(steps), self._first + k))
            currents.append(push)
        t, c, i = (np.concatenate(x) for x in (times, cells, currents))
        order = np.argsort(t, kind="stable")
        result = _check(self.net.run(
            t[order], c[order].astype(np.int32), i[order].astype(np.float32), t_max=float(t.max()) + 5.0,
        ))
        won = result.spike_neurons[(result.spike_neurons >= self._first) & (result.spike_neurons < self._first + n)]
        return int(won[0]) - self._first if len(won) else 0
