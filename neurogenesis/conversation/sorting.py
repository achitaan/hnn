"""
A spiking circuit that sorts what it hears into a few kinds, from any number of small cues.

Every cue (a word, two words in a row, the word before, ...) has a neuron of its own, and each of
them reaches every kind. The cues that are present fire once; the kinds add up what arrives, and
are then all pushed towards their threshold at the same slow pace, so the one with the most
evidence fires first and silences the rest. Cues that were never heard before have no neuron and
say nothing, which is why a sentence with a few unknown words in it can still be understood.

Learning is local and driven by mistakes: when the wrong kind wins, or the right one wins only
narrowly, the right kind fires just after the cues (their synapses strengthen) and the wrong
one just before them (theirs weaken).
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork

Cues = Sequence[Hashable]


class Sorter:
    GAP_MS = 3000.0      # between decisions, long enough for everything to calm down
    THETA = 40.0
    PUSH = 0.25          # evidence, in synapses of full strength, by which all kinds are pushed at a time
    PUSH_MS = 0.1
    MARGIN = 1.5         # lead below which the right kind still learns
    START, STRONGEST = 0.5, 1.0   # synapses from cues
    SILENCE = -80.0      # how hard the first kind to fire holds back the rest
    ROOMY = False        # see `sort`; off for circuits that learned without it
    LAPSES = 0.3         # share of cues that fail to get through in practice, so that none is relied on alone

    def __init__(self, kinds: Sequence[str], seed: int, n_cues: int = 512, use_cpp: bool = True):
        self.kinds = tuple(kinds)
        self.seed = seed
        self.backend = "cpp" if use_cpp else "python"
        self.cues: Dict[Hashable, int] = {}
        self.growths: List[int] = [n_cues]
        self.net = self._build(n_cues)
        self.rng = np.random.default_rng(seed)

    def _build(self, n_cues: int) -> EventDrivenSpikingNetwork:
        net = EventDrivenSpikingNetwork(seed=self.seed)
        n = len(self.kinds)
        net.add_population("CUE", "SORTING", n_cues, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("KIND", "SORTING", n, tau_m=400.0, tau_theta=20.0, tau_ref=3.0, theta_base=self.THETA, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("KIND_INH", "SORTING", 1, is_inhibitory=True, tau_m=10.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.7, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_projection("CUE->KIND", "CUE", "KIND", connectivity=1.0, w_init_range=(self.START, self.START), w_min=0.0, w_max=self.STRONGEST, delay_range=(1.0, 1.25))
        net.add_projection("KIND->INH", "KIND", "KIND_INH", connectivity=1.0, w_init_range=(0.9, 0.9), w_min=0.0, w_max=1.0, delay_range=(0.02, 0.03))
        net.add_projection("INH->KIND", "KIND_INH", "KIND", connectivity=1.0, w_init_range=(self.SILENCE, self.SILENCE), w_min=self.SILENCE, w_max=0.0, delay_range=(0.02, 0.03))
        net.compile()
        self._silent = net.build_group_array({}, default=0.0).copy()
        self._learns = net.build_group_array({"CUE->KIND": 1.0}, default=0.0).copy()
        return net

    def grow(self, n_cues: int) -> None:
        grown = self._build(n_cues)
        grown.inherit(self.net)
        self.net = grown
        self.growths.append(n_cues)

    def _neurons(self, cues: Cues, learning: bool) -> np.ndarray:
        if learning:
            for c in cues:
                if c not in self.cues:
                    if len(self.cues) >= self.growths[-1]:
                        self.grow(2 * self.growths[-1])
                    self.cues[c] = len(self.cues)
        return np.array(sorted({self.cues[c] for c in cues if c in self.cues}), dtype=np.int32)

    def _run(self, events: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], n: int, **kw):
        t, neurons, currents = (np.concatenate(part) for part in zip(*events))
        order = np.argsort(t, kind="stable")
        sim = self.net.run(
            ext_times=t[order].astype(np.float64), ext_neurons=neurons[order].astype(np.int32),
            ext_currents=currents[order].astype(np.float32), t_max=n * self.GAP_MS, max_spikes=20000 + 200 * n,
            backend=self.backend, **kw,
        )
        if sim.simultaneous_count:
            raise AssertionError("simultaneous spikes while sorting")
        return sim

    def _evidence(self, items: Sequence[Cues], present: Sequence[np.ndarray]) -> Tuple[float, float]:
        """The least evidence worth pushing for, and more than there can be."""
        return 0.0, max(len(cues) for cues in items) + 1

    def sort(
        self, items: Sequence[Cues], allowed: Optional[Sequence[Optional[FrozenSet[str]]]] = None,
        right: Optional[Sequence[str]] = None, margin: Optional[float] = None,
    ) -> List[Tuple[Optional[str], float]]:
        """
        The kind of each item, and how early it won (1 is at once, 0 only with no evidence at all), which
        can be compared between items. Only `allowed` kinds are pushed. `right` holds the right answers back by the margin, for practice.
        """
        margin = self.MARGIN if margin is None else margin
        if not items:
            return []
        kind0 = self.net.populations["KIND"].start_idx
        present = [self._neurons(cues, learning=False) for cues in items]
        least, most = self._evidence(items, present)
        steps = np.arange(int(np.ceil((1.1 * most - least + margin) / self.PUSH)))
        # More than about 40 cues could make a kind fire before any push, even one that is not allowed; if `ROOMY`, it then takes more to fire
        theta = max(self.THETA, most) if self.ROOMY else self.THETA
        events = []
        for i, ids in enumerate(present):
            t0 = i * self.GAP_MS
            events.append((t0 + 1.0 + 0.003 * np.arange(len(ids)), ids, np.full(len(ids), 1.85)))
            may = None if allowed is None else allowed[i]
            ks = np.array([k for k, kind in enumerate(self.kinds) if may is None or kind in may], dtype=np.int64)
            push = np.full((len(steps), len(ks)), self.PUSH)
            push[0] += theta - most   # that far they can all be pushed at once
            if right is not None:
                push[0, ks == self.kinds.index(right[i])] -= margin
            times = (t0 + 5.0 + steps * self.PUSH_MS)[:, None] + 0.001 * ks
            events.append((times.ravel(), np.broadcast_to(kind0 + ks, times.shape).ravel(), push.ravel()))
        kinds = self.net.populations["KIND"].slice
        self.net.theta_base[kinds] = theta
        sim = self._run(events, len(items))
        self.net.theta_base[kinds] = self.THETA
        out: List[Tuple[Optional[str], float]] = [(None, 0.0)] * len(items)
        for t, nid in zip(sim.spike_times, sim.spike_neurons):
            i = int(t // self.GAP_MS)
            if kind0 <= nid < kind0 + len(self.kinds) and out[i][0] is None:
                waited = (t - i * self.GAP_MS - 5.0) / (len(steps) * self.PUSH_MS)
                out[i] = (self.kinds[int(nid) - kind0], float(np.clip(1.0 - waited, 0.0, 1.0)))
        return out

    def practise(
        self, items: Sequence[Cues], right: Sequence[str], lr: float,
        allowed: Optional[Sequence[Optional[FrozenSet[str]]]] = None, learning: Optional[Sequence[Cues]] = None,
    ) -> int:
        """
        Answer, be told the right kinds, and learn from what was wrong or uncertain. Returns the mistakes.
        Only the `learning` cues of each item change, if given, though all of them count for the answer.
        """
        for cues in items:
            self._neurons(cues, learning=True)
        items = [[c for c, lost in zip(cues, self.rng.random(len(cues)) < self.LAPSES) if not lost] for cues in items]
        said = [k for k, _ in self.sort(items, allowed, right)]
        wrong = [i for i, (a, b) in enumerate(zip(said, right)) if a != b]
        if wrong:
            kind0 = self.net.populations["KIND"].start_idx
            events = []
            for j, i in enumerate(wrong):
                t0 = j * self.GAP_MS
                ids = self._neurons(items[i] if learning is None else [c for c in items[i] if c in learning[i]], learning=False)
                events.append((t0 + 3.0 + 0.003 * np.arange(len(ids)), ids, np.full(len(ids), 1.85)))
                forced = [(6.0, right[i])] + ([(1.0, said[i])] if said[i] is not None else [])
                for t, kind in forced:
                    events.append((np.array([t0 + t]), np.array([kind0 + self.kinds.index(kind)]), np.array([3 * self.THETA])))
            self._run(
                events, len(wrong), enable_learning=True, group_lr=self._learns * np.float32(lr),
                group_tx_gain=self._silent, a_plus=0.5 / (self.STRONGEST - self.START), a_minus=0.5 / self.START, ltd_inactive=0.0,   # as fast up as down at first
            )
        return len(wrong)

    # -- Saving ---------------------------------------------------------------
    def state(self) -> Dict[str, object]:
        return {"growths": self.growths, "cues": [list(c) if isinstance(c, tuple) else c for c in self.cues]}

    def restore(self, state: Dict[str, object], weights: np.ndarray) -> None:
        first, *later = state["growths"]
        self.growths, self.net = [first], self._build(first)
        for n in later:
            self.grow(n)
        self.net.syn_weight[:] = weights
        self.cues = {tuple(c) if isinstance(c, list) else c: i for i, c in enumerate(state["cues"])}
