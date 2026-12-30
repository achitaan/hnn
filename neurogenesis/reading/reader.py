"""
A spiking circuit that reads and guesses the next word.

Every earlier word is a cue: the word just read, the one before it, the one before that, those
two as a pair, and words from further back in the story (its gist). Each cue has a neuron of its
own that reaches every word neuron. The cues fire once, the word neurons add up what arrives,
and a row of pacemaker neurons then pushes them all towards threshold together, in ever smaller
steps, so the word with the most evidence fires first. That first spike is the guess. While
reading, the first few words to fire silence the rest; they are what the brain expected.

Learning is local and has no backpropagation. After every word that is read, the neuron of that
word fires just after the cues, which strengthens their synapses onto it (spike-timing-dependent
potentiation). The words that were expected but did not come fire just before the cues, which
weakens theirs. Nothing else changes, and nothing is counted.

How strong a synapse can get depends on the kind of cue (`STRONGEST`): the word just read
counts for more than one from three words back. Those limits are set by hand.

The same idea as `conversation.sorting.Sorter`, with shared pacemakers in place of one push per
kind, so that it stays fast with a thousand words.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork

NEAR = 3          # how many of the last words are cues by their place
GIST_SPAN = 40    # how far back the gist reaches
GIST_WORDS = 4    # how many gist words are cues, the rarest ones
# The strongest a synapse from each kind of cue can become
STRONGEST: Dict[str, float] = {"ALWAYS": 0.3, "NEAR1": 1.0, "NEAR2": 0.3, "NEAR3": 0.2, "GIST": 0.2, "PAIR": 1.5}

Pair = Tuple[int, int]


class Reader:
    THETA = 40.0
    TAU_MS = 400.0
    # At 7.5 time constants, the previous inhibition can still change a close
    # guess. At 30, the residual is below the precision of the next input.
    GAP_MS = 30 * TAU_MS
    MOST = 4.0        # with more evidence than this a word fires at the first push
    LEAST = 0.02      # with less evidence than this a word is not expected at all
    FINER = 0.9       # each push brings words with this share of the evidence of the last one to threshold
    PUSH_MS = 0.1
    EXPECTED = 5      # how many words may fire while reading before the rest are silenced
    WEAKENING = 0.3   # how much an expected word that did not come loses, against what the right one gains

    def __init__(
        self, n_words: int, seed: int, rarity: Optional[np.ndarray] = None, pairs: Sequence[Pair] = (),
        gist: bool = True, use_cpp: bool = True,
    ):
        self.n_words, self.seed, self.gist = n_words, seed, gist
        self.backend = "cpp" if use_cpp else "python"
        self.rarity = np.arange(n_words) if rarity is None else rarity   # higher is rarer
        self.pairs = {tuple(p): j for j, p in enumerate(pairs)}
        self.rng = np.random.default_rng(seed)
        n = n_words
        levels = self.MOST * self.FINER ** np.arange(int(np.ceil(np.log(self.LEAST / self.MOST) / np.log(self.FINER))) + 1)
        self.steps = len(levels)
        pushes = np.r_[self.THETA - self.MOST, -np.diff(levels), levels[-1] + 0.01]   # the last one fires whatever is left
        pushes[1:] += self.THETA * (1.0 - np.exp(-self.PUSH_MS / self.TAU_MS))   # what leaks away between two pushes
        net = EventDrivenSpikingNetwork(seed=seed)
        cue = dict(is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        sizes = {"ALWAYS": 1, "NEAR1": n, "NEAR2": n, "NEAR3": n, "GIST": n, "PAIR": max(1, len(self.pairs))}
        for name, size in sizes.items():
            net.add_population(name, "READING", size, **cue)
        net.add_population("PACE", "READING", len(pushes), **cue)
        net.add_population("WORD", "READING", n, tau_m=self.TAU_MS, tau_theta=20.0, tau_ref=3.0, theta_base=self.THETA, theta_adapt_inc=0.0, heterogeneity=0.0)
        inh = dict(is_inhibitory=True, tau_theta=10.0, tau_ref=1.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("FIRST_INH", "READING", 1, tau_m=10.0, theta_base=0.7, **inh)
        net.add_population("FEW_INH", "READING", 1, tau_m=200.0, theta_base=0.9 * self.EXPECTED - 0.45, **inh)
        for name in sizes:
            net.add_projection(f"{name}->WORD", name, "WORD", connectivity=1.0, w_init_range=(0.0, 0.0), w_min=0.0, w_max=STRONGEST[name], delay_range=(1.0, 1.25))
        paced = np.repeat(pushes[:, None], n, axis=1).astype(np.float32)
        paced[:, :2] = 0.0   # the unknown word and the sentence start are never guessed
        # the spread of these delays decides between words with equal evidence
        net.add_projection("PACE->WORD", "PACE", "WORD", weights_matrix=paced, w_min=0.0, w_max=self.THETA, delay_range=(1.0, 1.0 + 0.9 * self.PUSH_MS))
        for name in ("FIRST_INH", "FEW_INH"):
            net.add_projection(f"WORD->{name}", "WORD", name, connectivity=1.0, w_init_range=(0.9, 0.9), w_min=0.0, w_max=1.0, delay_range=(0.004, 0.005))
            net.add_projection(f"{name}->WORD", name, "WORD", connectivity=1.0, w_init_range=(-80.0, -80.0), w_min=-80.0, w_max=0.0, delay_range=(0.004, 0.005))
        net.compile()
        self.net = net
        self.start = {name: net.populations[name].start_idx for name in list(sizes) + ["PACE", "WORD"]}
        self.word0 = self.start["WORD"]
        self._silent = net.build_group_array({}, default=0.0).copy()
        self._learns = net.build_group_array({f"{name}->WORD": 1.0 for name in sizes}, default=0.0).copy()
        self._first = net.build_group_array({"WORD->FEW_INH": 0.0}, default=1.0).copy()
        self._few = net.build_group_array({"WORD->FIRST_INH": 0.0}, default=1.0).copy()
        self._all = net.build_group_array({"WORD->FIRST_INH": 0.0, "WORD->FEW_INH": 0.0}, default=1.0).copy()

    # -- What is a cue --------------------------------------------------------
    def cues(self, story: Sequence[int], i: int) -> np.ndarray:
        """Cue neurons for guessing word i of a story from the words before it."""
        ids = [self.start["ALWAYS"]]
        for k in range(1, NEAR + 1):
            if i - k >= 0:
                ids.append(self.start[f"NEAR{k}"] + story[i - k])
        if i >= 2 and (story[i - 2], story[i - 1]) in self.pairs:
            ids.append(self.start["PAIR"] + self.pairs[(story[i - 2], story[i - 1])])
        if self.gist:
            back = {w for w in story[max(0, i - GIST_SPAN): max(0, i - NEAR)] if w > 1}
            ids.extend(self.start["GIST"] + w for w in sorted(back, key=lambda w: (-self.rarity[w], w))[:GIST_WORDS])
        return np.array(ids, dtype=np.int32)

    # -- Running the circuit --------------------------------------------------
    def _run(self, events, n_items: int, max_spikes: int, **kw):
        t, neurons, currents = (np.concatenate(part) for part in zip(*events))
        order = np.argsort(t, kind="stable")
        sim = self.net.run(
            ext_times=t[order].astype(np.float64), ext_neurons=neurons[order].astype(np.int32),
            ext_currents=currents[order].astype(np.float32), t_max=n_items * self.GAP_MS, max_spikes=max_spikes,
            backend=self.backend, **kw,
        )
        if not sim.is_strictly_sequential():
            raise AssertionError("simultaneous spikes while reading")
        if sim.total_spikes >= max_spikes:
            raise RuntimeError("spike limit reached while reading")
        return sim

    def _fired(self, items: Sequence[np.ndarray], everything: bool, gains: np.ndarray) -> List[List[int]]:
        """The words that fire for each set of cues, in order. With `everything`, the last push fires all that are left."""
        if not len(items):
            return []
        steps = self.steps + (1 if everything else 0)
        pace_t = 5.0 + np.arange(steps) * self.PUSH_MS
        pace_n = self.start["PACE"] + np.arange(steps)
        events = []
        for i, ids in enumerate(items):
            t0 = i * self.GAP_MS
            events.append((t0 + 1.0 + 0.003 * np.arange(len(ids)), ids, np.full(len(ids), 1.85)))
            events.append((t0 + pace_t, pace_n, np.full(steps, 1.85)))
        # Several words can fire before the inhibitory signal arrives.
        limit = sum(len(ids) for ids in items) + len(items) * (steps + self.n_words + 2)
        sim = self._run(events, len(items), max_spikes=limit, group_tx_gain=gains)
        words = (sim.spike_neurons >= self.word0) & (sim.spike_neurons < self.word0 + self.n_words)
        out: List[List[int]] = [[] for _ in items]
        for t, nid in zip(sim.spike_times[words], sim.spike_neurons[words]):
            out[int(t // self.GAP_MS)].append(int(nid) - self.word0)
        return out

    def guess(self, items: Sequence[np.ndarray]) -> np.ndarray:
        """The word whose neuron fires first for each set of cues, silencing the rest (-1 if none does)."""
        return np.array([f[0] if f else -1 for f in self._fired(items, False, self._first)], dtype=np.int64)

    def expect(self, items: Sequence[np.ndarray]) -> List[List[int]]:
        """The few words that fire before the rest are silenced, as while reading."""
        return self._fired(items, False, self._few)

    def order(self, items: Sequence[np.ndarray]) -> np.ndarray:
        """
        With the silencing switched off every word neuron fires in turn. Returns, for each set of
        cues, the place at which each word fired (0 is first), for judging more than the first guess.
        """
        place = np.full((len(items), self.n_words), self.n_words - 1, dtype=np.int32)
        for i, fired in enumerate(self._fired(items, True, self._all)):
            first = list(dict.fromkeys(fired))
            if len(first) != self.n_words - 2:
                raise RuntimeError("incomplete word ranking")
            place[i, first] = np.arange(len(first))
        return place

    def learn(self, items: Sequence[np.ndarray], right: Sequence[int], expected: Sequence[Sequence[int]], lr: float) -> None:
        """The words that were expected and did not come fire before the cues, the word that came fires after them."""
        events = []
        for n, (ids, r, fired) in enumerate(zip(items, right, expected, strict=True)):
            t0 = n * self.GAP_MS
            wrong = np.array([w for w in dict.fromkeys(fired) if w != r], dtype=np.int64)
            events.append((t0 + 1.0 + 0.003 * np.arange(len(wrong)), self.word0 + wrong, np.full(len(wrong), 3 * self.THETA)))
            events.append((t0 + 3.0 + 0.003 * np.arange(len(ids)), ids, np.full(len(ids), 1.85)))
            events.append((np.array([t0 + 6.0]), np.array([self.word0 + r]), np.array([3 * self.THETA])))
        if events:
            # Replay has silent transmission and one forced spike per event.
            limit = sum(len(times) for times, _, _ in events) + 1
            self._run(
                events, len(items), max_spikes=limit, enable_learning=True, group_lr=self._learns * np.float32(lr),
                group_tx_gain=self._silent, a_plus=1.0, a_minus=self.WEAKENING, ltd_inactive=0.0,
            )

    def read(self, stories: Sequence[Sequence[int]], lr: float, batch: int = 64) -> float:
        """Read the stories once, guessing each word before seeing it. Returns the share guessed right."""
        where = [(s, i) for s in range(len(stories)) for i in range(1, len(stories[s])) if stories[s][i] > 1]
        hits = 0
        for b in range(0, len(where), batch):
            part = where[b: b + batch]
            items = [self.cues(stories[s], i) for s, i in part]
            right = [stories[s][i] for s, i in part]
            expected = self.expect(items)
            hits += sum(1 for f, r in zip(expected, right) if f and f[0] == r)
            self.learn(items, right, expected, lr)
        return hits / max(1, len(where))

    def weights(self) -> Dict[str, np.ndarray]:
        return {name: self.net.get_group_weights_matrix(f"{name}->WORD") for name in STRONGEST}


def frequent_pairs(stories: Sequence[Sequence[int]], at_least: int = 3) -> List[Pair]:
    """Pairs of neighbouring words that occur often enough in the stories to get a cue neuron of their own."""
    counts: Dict[Pair, int] = {}
    for story in stories:
        for a, b in zip(story, story[1:]):
            counts[(a, b)] = counts.get((a, b), 0) + 1
    return sorted(p for p, c in counts.items() if c >= at_least)
