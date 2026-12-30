"""
Kinds of words, found without being told: words that are heard in the same company end up in
the same kind (Redington, Chater and Finch 1998 showed that this alone recovers much of noun,
verb, determiner, ... in child-directed speech).

A word is presented as the company it keeps: the words most typically heard just before it and
just after it, each a cue neuron that fires once. Kind neurons add up what arrives and are pushed
slowly towards their threshold, so the best-matching kind fires first and silences the rest.
The winner then learns as kind neurons do in the cortex: synapses from cues that just fired
strengthen, all its other incoming synapses weaken (competitive learning). Kinds that win too
often are pushed a little less (a slow threshold rise, as homeostasis does), so that none takes over.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Hashable, List, Optional, Sequence

import numpy as np

from neurogenesis.conversation.sorting import Sorter

START, END = "<s>", "</s>"


def company(sentences: Sequence[Sequence[str]], vocab: Sequence[str], n_context: int = 300, n_cues: int = 24) -> Dict[str, List[str]]:
    """For each word, the neighbours most typical of it (left and right), by how much more often they come with it than by chance."""
    freq = Counter(w for s in sentences for w in s)
    context = {w for w, _ in freq.most_common(n_context)} | {START, END}
    known = set(vocab)
    pairs: Counter = Counter()
    for s in sentences:
        padded = (START,) + tuple(s) + (END,)
        for i in range(1, len(padded) - 1):
            w = padded[i]
            if w not in known:
                continue
            if padded[i - 1] in context:
                pairs[w, "L:" + padded[i - 1]] += 1
            if padded[i + 1] in context:
                pairs[w, "R:" + padded[i + 1]] += 1
    side: Counter = Counter()
    for (w, c), n in pairs.items():
        side[c] += n
    total = sum(side.values())
    by_word: Dict[str, List[tuple]] = {w: [] for w in vocab}
    for (w, c), n in pairs.items():
        if n >= 2:
            pmi = np.log(n * total / (freq[w] * 2 * side[c]))   # 2: a word has a left and a right
            if pmi > 0:
                by_word[w].append((n * pmi, c))
    return {w: [c for _, c in sorted(cs, reverse=True)[:n_cues]] + sound(w) for w, cs in by_word.items()}


def sound(word: str) -> List[str]:
    """How a word ends: its last one, two and three letters."""
    return [f"E{n}:{word[-n:]}" for n in (1, 2, 3) if len(word) > n]


class WordKinds:
    LR = (0.2, 0.02)
    EPOCHS = 6
    FAIRNESS = 2.0      # how much less a kind is pushed for winning twice its share
    BATCH = 400

    def __init__(self, n_kinds: int, seed: int, use_cpp: bool = True):
        self.n_kinds = n_kinds
        self.sorter = Sorter([f"K{k}" for k in range(n_kinds)], seed=seed, n_cues=4096, use_cpp=use_cpp)
        self.rng = np.random.default_rng(seed)
        self.kind_of: Dict[str, int] = {}
        # start from different random weights, so that kinds differ before they learn
        g = self.sorter.net.groups["CUE->KIND"]
        self.sorter.net.syn_weight[g.slice] = self.rng.uniform(0.3, 0.7, g.slice.stop - g.slice.start)

    def _choose(self, items: Sequence[Sequence[Hashable]], bias: Optional[np.ndarray] = None) -> List[Optional[int]]:
        s = self.sorter
        kind0 = s.net.populations["KIND"].start_idx
        most = max(len(c) for c in items) + 1
        steps = np.arange(int(np.ceil((1.1 * most + 2 * self.FAIRNESS) / s.PUSH)))
        events = []
        for i, cues in enumerate(items):
            t0 = i * s.GAP_MS
            ids = s._neurons(cues, learning=False)
            events.append((t0 + 1.0 + 0.003 * np.arange(len(ids)), ids, np.full(len(ids), 1.85)))
            for k in range(self.n_kinds):
                push = np.full(len(steps), s.PUSH)
                push[0] += s.THETA - most - (0.0 if bias is None else bias[k])
                events.append((t0 + 5.0 + steps * s.PUSH_MS + 0.001 * k, np.full(len(steps), kind0 + k), push))
        sim = s._run(events, len(items))
        out: List[Optional[int]] = [None] * len(items)
        for t, nid in zip(sim.spike_times, sim.spike_neurons):
            i = int(t // s.GAP_MS)
            if kind0 <= nid < kind0 + self.n_kinds and out[i] is None:
                out[i] = int(nid) - kind0
        return out

    def _learn(self, items: Sequence[Sequence[Hashable]], winners: Sequence[int], lr: float) -> None:
        s = self.sorter
        kind0 = s.net.populations["KIND"].start_idx
        events = []
        for j, (cues, k) in enumerate(zip(items, winners)):
            t0 = j * s.GAP_MS
            ids = s._neurons(cues, learning=False)
            events.append((t0 + 3.0 + 0.003 * np.arange(len(ids)), ids, np.full(len(ids), 1.85)))
            events.append((np.array([t0 + 6.0]), np.array([kind0 + k]), np.array([3 * s.THETA])))
        s._run(events, len(items), enable_learning=True, group_lr=s._learns * np.float32(lr),
               group_tx_gain=s._silent, a_plus=1.0, a_minus=0.0, ltd_inactive=0.15)

    def learn(self, profiles: Dict[str, List[str]], weight: Dict[str, float]) -> None:
        """Present every word as the company it keeps, more often the more often it is heard; then each word joins the kind it fires."""
        words = [w for w, cues in profiles.items() if cues]
        for w in words:
            self.sorter._neurons(profiles[w], learning=True)
        p = np.array([weight[w] for w in words], dtype=float)
        p /= p.sum()
        n = self.EPOCHS * len(words)
        order = self.rng.choice(len(words), size=n, p=p)
        wins = np.ones(self.n_kinds)
        for start, lr in zip(range(0, n, self.BATCH), np.geomspace(*self.LR, int(np.ceil(n / self.BATCH)))):
            batch = [profiles[words[i]] for i in order[start:start + self.BATCH]]
            bias = self.FAIRNESS * np.log2(np.maximum(wins / wins.mean(), 1e-3))
            winners = self._choose(batch, np.clip(bias, -2 * self.FAIRNESS, 2 * self.FAIRNESS))
            got = [(c, k) for c, k in zip(batch, winners) if k is not None]
            for _, k in got:
                wins[k] += 1
            wins *= 0.995
            if got:
                self._learn([c for c, _ in got], [k for _, k in got], float(lr))
        chosen = []
        for start in range(0, len(words), self.BATCH):
            chosen += self._choose([profiles[w] for w in words[start:start + self.BATCH]])
        self.kind_of = {w: k for w, k in zip(words, chosen) if k is not None}

    def guess(self, words: Sequence[str]) -> Dict[str, int]:
        """The kind of words never heard before, from how they end alone."""
        words = [w for w in dict.fromkeys(words) if w not in self.kind_of]
        chosen = self._choose([sound(w) or ["?"] for w in words]) if words else []
        return {w: k for w, k in zip(words, chosen) if k is not None}

    def state(self) -> Dict[str, object]:
        return {"n_kinds": self.n_kinds, "seed": self.sorter.seed, "sorter": self.sorter.state()}

    @classmethod
    def restore(cls, state: Dict[str, object], weights: np.ndarray, use_cpp: bool = True) -> "WordKinds":
        out = cls(int(state["n_kinds"]), seed=int(state["seed"]), use_cpp=use_cpp)
        out.sorter.restore(state["sorter"], weights)
        return out

    def members(self) -> Dict[int, List[str]]:
        out: Dict[int, List[str]] = {}
        for w, k in self.kind_of.items():
            out.setdefault(k, []).append(w)
        return out
