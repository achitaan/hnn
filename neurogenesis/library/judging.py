"""
Weighing several candidates against each other: which answer fits best what was read?

`Judge` is a spiking circuit like `Sorter`, with two neurons that add up what the cues of a candidate say: one for
"fits", one for "does not". The candidates come one after the other. For each, both neurons are pushed towards their
threshold at the same pace, and how much earlier "fits" fires than "does not" is how much speaks for the candidate.
The cues themselves are shared by all candidates, so what is learned from one question holds for every other.

It learns only from its mistakes, and locally: when a wrong candidate comes out ahead, or the right one is ahead only
narrowly, the cues of the right one are tied more to "fits" and those of the wrong one more to "does not".
"""

from __future__ import annotations

from typing import Hashable, List, Sequence, Tuple, Union

import numpy as np

from neurogenesis.conversation.sorting import Cues, Sorter

FITS, NOT = "fits", "not"


class Judge(Sorter):
    PUSH, PUSH_MS = 0.05, 0.04
    REACH = 4.0        # how far from undecided it can tell apart, in cues of full strength
    SILENCE = 0.0      # both may fire: what counts is which is first, and by how much
    LEAD = 1.0         # by which the right candidate should be ahead of every other
    LAPSES = 0.1

    def __init__(self, seed: int, n_cues: int = 2048, use_cpp: bool = True):
        super().__init__((FITS, NOT), seed, n_cues, use_cpp)

    def know(self, cues: Sequence[Hashable]) -> None:
        """Grow a neuron for each of these, in this order. Lessons may then give a cue by its number instead."""
        self.cues = {c: i for i, c in enumerate(cues)}
        self.growths, self.net = [len(cues) + 1], self._build(len(cues) + 1)

    def _neurons(self, cues: Union[Cues, np.ndarray], learning: bool) -> np.ndarray:
        return cues if isinstance(cues, np.ndarray) else super()._neurons(cues, learning)

    def weigh(self, candidates: Sequence[Cues]) -> List[float]:
        """How much speaks for each candidate, in cues of full strength; below 0 more speaks against it."""
        if not candidates:
            return []
        kind0 = self.net.populations["KIND"].start_idx
        present = [self._neurons(cues, learning=False) for cues in candidates]
        most = max(len(ids) for ids in present) + 1
        # Cues that say nothing yet speak as much for as against. Only what differs from that has to be pushed through slowly
        steps = np.arange(int(np.ceil(2 * self.REACH / self.PUSH)))
        times = (5.0 + steps * self.PUSH_MS)[:, None] + 0.001 * np.arange(2)
        to = np.broadcast_to(kind0 + np.arange(2), times.shape).ravel()
        theta = max(self.THETA, most)
        events = []
        for i, ids in enumerate(present):
            t0 = i * self.GAP_MS
            push = np.full(times.shape, self.PUSH)
            push[0] = theta - self.START * len(ids) - self.REACH
            events.append((t0 + 1.0 + 0.003 * np.arange(len(ids)), ids, np.full(len(ids), 1.85)))
            events.append((t0 + times.ravel(), to, push.ravel()))
        kinds = self.net.populations["KIND"].slice
        self.net.theta_base[kinds] = theta
        sim = self._run(events, len(candidates))
        self.net.theta_base[kinds] = self.THETA
        fired = np.full((len(candidates), 2), len(steps) * self.PUSH_MS)
        for t, nid in zip(sim.spike_times[::-1], sim.spike_neurons[::-1]):       # so that the first spike of each is what stays
            if kind0 <= nid < kind0 + 2:
                i = int(t // self.GAP_MS)
                fired[i, int(nid) - kind0] = t - i * self.GAP_MS - 5.0
        return [float(x) for x in (fired[:, 1] - fired[:, 0]) * self.PUSH / self.PUSH_MS]

    def learn(self, candidates: Sequence[Cues], right: Sequence[int], lr: float) -> bool:
        """Choose, be told which were right, and learn if that was wrong or narrow. Returns whether it chose right."""
        heard = [ids[self.rng.random(len(ids)) >= self.LAPSES] for ids in (self._neurons(cues, learning=True) for cues in candidates)]
        weight = np.array(self.weigh(heard))
        good = np.zeros(len(candidates), bool)
        good[list(right)] = True
        if good.all() or not good.any():
            return bool(good.any())
        best, rival = (int(np.flatnonzero(m)[np.argmax(weight[m])]) for m in (good, ~good))
        if weight[best] < weight[rival] + self.LEAD:
            self._teach([(heard[best], FITS, NOT), (heard[rival], NOT, FITS)], lr)
        return bool(weight[best] > weight[rival])

    def _teach(self, lessons: Sequence[Tuple[Union[Cues, np.ndarray], str, str]], lr: float) -> None:
        """Fire the kind it should have been just after the cues, and the other just before them."""
        kind0 = self.net.populations["KIND"].start_idx
        events = []
        for j, (cues, right, wrong) in enumerate(lessons):
            t0 = j * self.GAP_MS
            ids = self._neurons(cues, learning=False)
            events.append((t0 + 3.0 + 0.003 * np.arange(len(ids)), ids, np.full(len(ids), 1.85)))
            for t, kind in ((6.0, right), (1.0, wrong)):
                events.append((np.array([t0 + t]), np.array([kind0 + self.kinds.index(kind)]), np.array([3 * self.THETA])))
        self._run(events, len(lessons), enable_learning=True, group_lr=self._learns * np.float32(lr), group_tx_gain=self._silent,
                  a_plus=0.5 / (self.STRONGEST - self.START), a_minus=0.5 / self.START, ltd_inactive=0.0)
