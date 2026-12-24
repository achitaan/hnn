"""
Kinds of words, found by listening to how words are used. Nobody says what a noun is.

Words that turn up in the same places ("a ... is", "want to ... it") are used alike. For every
word it hears often, the brain remembers some of the uses: which common word came just before and
which just after. It then thinks back to one word after another (`_settle`): the neighbours it
remembers fire, a hundred kind neurons add up what reaches them, the one with the most evidence
fires first and silences the rest, and its synapses from exactly those neighbours strengthen while
its others weaken. Kinds that win rarely become easier to excite, so that all of them find use.

Later, whenever a word is heard whose kind is known, that kind learns the places it turns up in
(`_notice_places`). That is what places a new word after hearing it once or a few times.

Both use the plasticity of the engine as it is: a synapse that is active before its kind fires moves
towards full strength, an inactive one towards nothing, `forget` times as fast. It settles at
p / (p + forget (1 - p)), where p is how often that neighbour is there when this kind is. For
small `forget` this grows roughly with the logarithm of p, and so adds up like evidence should.

The memory of uses is a plain store, like the brain's other episodes. Kinds have numbers, not
names; what a kind means can only be told from words whose meaning is known in another way.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork

Utterance = Sequence[str]
Spikes = Tuple[np.ndarray, np.ndarray]     # when, and which neurons


class WordKinds:
    GAP_MS = 3000.0       # between thoughts, long enough for everything to calm down
    THETA = 100.0
    PUSH_MS = 0.1         # slow enough for the first kind to silence others, except a few that are almost as good
    PUSH = 0.25
    STRENGTH = {"USED": 1.0, "PLACE": 5.0}     # of a full synapse: one or two uses are little evidence and must count for more
    REMEMBERED = 100      # uses remembered of each word
    TYPICAL = 40          # neighbours that come to mind when thinking back to a word, the most usual first
    NIGHTS = 10           # how often it thinks back to every word
    LR = (0.3, 0.05)      # from the first night to the last
    FORGET = 0.2
    EASE = (0.3, 0.1)     # how much harder to excite a kind gets by winning once
    FEW = 20              # of the uses it remembers of a word it rarely heard, how many it goes by
    AT_ONCE = 32          # words between two adjustments of how easily kinds are excited
    PLACE_LR = (0.1, 0.02)
    PLACE_FORGET = 0.01

    def __init__(self, seed: int, n_kinds: int = 100, n_neighbours: int = 500, use_cpp: bool = True):
        self.seed, self.n_kinds, self.n_neighbours = seed, n_kinds, n_neighbours
        self.backend = "cpp" if use_cpp else "python"
        self.rng = np.random.default_rng(seed)
        self.neighbours: Dict[Optional[str], int] = {}      # the commonest words, and silence
        self.uses: Dict[str, np.ndarray] = {}               # for each word, rows of (before, after); -1 for other words
        self.kind_of: Dict[str, int] = {}
        self._guessed: Set[str] = set()                     # words whose kind rests on a few uses only
        self._near: Dict[str, np.ndarray] = {}
        self.ease = np.zeros(n_kinds)                       # how much harder than usual each kind is to excite while settling
        self.net = self._build()

    def _build(self) -> EventDrivenSpikingNetwork:
        net = EventDrivenSpikingNetwork(seed=self.seed)
        calm = dict(tau_ref=2.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        for name in ("BEFORE", "AFTER"):
            net.add_population(name, "LANGUAGE", self.n_neighbours, is_input=True, tau_m=12.0, theta_base=1.0, tau_trace_pre=300.0, **calm)
        net.add_population("KIND", "LANGUAGE", self.n_kinds, tau_m=400.0, theta_base=self.THETA, **calm)
        net.add_population("KIND_INH", "LANGUAGE", 1, is_inhibitory=True, tau_m=10.0, theta_base=0.7, **calm)
        for (use, full), start in zip(self.STRENGTH.items(), (0.05, 0.0)):
            for name in ("BEFORE", "AFTER"):
                net.add_projection(f"{name}->{use}", name, "KIND", w_init_range=(0.0, start), w_min=0.0, w_max=full, delay_range=(1.0, 1.25))
        net.add_projection("KIND->INH", "KIND", "KIND_INH", w_init_range=(0.9, 0.9), w_min=0.0, w_max=1.0, delay_range=(0.02, 0.03))
        net.add_projection("INH->KIND", "KIND_INH", "KIND", w_init_range=(-400.0, -400.0), w_min=-400.0, w_max=0.0, delay_range=(0.02, 0.03))
        net.compile()
        # Which of the two sets of synapses gets through, and which learns
        self._through = {use: net.build_group_array({f"{side}->{other}": 0.0 for side in ("BEFORE", "AFTER")}, default=1.0).copy()
                         for use, other in (("USED", "PLACE"), ("PLACE", "USED"))}
        self._unopposed = self._through["PLACE"].copy()     # so that every kind gets to fire, not only the first
        self._unopposed[net.groups["INH->KIND"].group_id] = 0.0
        self._learns = {use: net.build_group_array({f"{side}->{use}": 1.0 for side in ("BEFORE", "AFTER")}, default=0.0).copy()
                        for use in ("USED", "PLACE")}
        return net

    # -- Hearing ---------------------------------------------------------------
    def listen(self, utterances: Sequence[Utterance], often: int = 30, places_from: int = 500_000, unfamiliar: FrozenSet[str] = frozenset()) -> None:
        """
        Hear people talk, and find kinds for all words heard at least `often` times. The places of
        the kinds are learned from the first `places_from` words. Words in `unfamiliar` are taken for
        noises, to find out later how the brain deals with words that are new to it.
        """
        counts = Counter(w for u in utterances for w in u)
        familiar = [w for w, _ in counts.most_common() if w not in unfamiliar]
        self.neighbours = {w: i for i, w in enumerate([None, *familiar[:self.n_neighbours - 1]])}
        words = {w: i for i, w in enumerate(counts)}
        heard = np.fromiter((words[w] for u in utterances for w in u), dtype=np.int64)
        uses = np.concatenate([self.around(u) for u in utterances])
        order = self.rng.permutation(len(heard))
        order = order[np.argsort(heard[order], kind="stable")]
        ends = np.cumsum(np.bincount(heard, minlength=len(words)))
        for w in familiar:
            i = words[w]
            start = ends[i - 1] if i else 0
            self.uses[w] = uses[order[start:min(ends[i], start + self.REMEMBERED)]]
        frequent = [w for w in familiar if counts[w] >= often]
        minds = [self._comes_to_mind(self.uses[w]) for w in frequent]
        self._settle(minds)
        kinds = [k for i in range(0, len(minds), self.AT_ONCE) for k in self._decide(minds[i:i + self.AT_ONCE], "USED")]
        self.kind_of = {w: k for w, k in zip(frequent, kinds) if k is not None}
        known = np.array([self.kind_of.get(w, -1) for w in words])[heard[:places_from]]
        self._notice_places(uses[:places_from][known >= 0], known[known >= 0])

    def around(self, utterance: Utterance) -> np.ndarray:
        """For every word, which neighbours come before and after: 0 is silence, -1 a word that is not a common one."""
        ids = [0, *(self.neighbours.get(w, -1) for w in utterance), 0]
        return np.array([ids[:-2], ids[2:]], dtype=np.int32).T

    def _comes_to_mind(self, uses: np.ndarray) -> Spikes:
        """The usual neighbours of a word, all at once."""
        seen = np.concatenate([uses[uses[:, side] >= 0, side] + side * self.n_neighbours for side in (0, 1)])
        ids, times = np.unique(seen, return_counts=True)
        ids = ids[np.argsort(-times, kind="stable")][:self.TYPICAL]
        return 0.003 * np.arange(len(ids)), ids

    def _replayed(self, uses: np.ndarray) -> Spikes:
        """A few uses of a word, one after another."""
        i, side = np.nonzero(uses >= 0)
        return 5.0 * i + 0.003 * side, uses[i, side] + side * self.n_neighbours

    # -- Thinking ---------------------------------------------------------------
    def _run(self, events: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], n: int, max_spikes: int, through: np.ndarray, **kw):
        t, neurons, currents = (np.concatenate(part) for part in zip(*events))
        order = np.argsort(t, kind="stable")
        sim = self.net.run(
            ext_times=t[order].astype(np.float64), ext_neurons=neurons[order].astype(np.int32), ext_currents=currents[order].astype(np.float32),
            t_max=n * self.GAP_MS, max_spikes=max_spikes, backend=self.backend, group_tx_gain=through, **kw,
        )
        if len(sim.spike_times) >= max_spikes:
            raise AssertionError("too many kinds fired at once")
        if sim.simultaneous_count:
            raise AssertionError("simultaneous spikes while thinking of words")
        return sim

    def _decide(self, items: Sequence[Spikes], use: str, **kw) -> List[Optional[int]]:
        """The kind that fires first when these neurons fire, for each item."""
        first = self._first_spikes(items, use, self._through[use], **kw)
        return [int(np.nanargmin(t)) if not np.isnan(t).all() else None for t in first]

    def _first_spikes(self, items: Sequence[Spikes], use: str, through: np.ndarray, **kw) -> np.ndarray:
        """When each kind first fires after an item, in pushes. All kinds are pushed at the same slow pace."""
        kind = self.net.populations["KIND"]
        theta = self.THETA + (self.ease if use == "USED" else np.zeros(self.n_kinds))
        self.net.theta_base[kind.slice] = theta
        events = []
        for i, (when, ids) in enumerate(items):
            if not len(ids):
                continue
            t0 = i * self.GAP_MS
            events.append((t0 + 1.0 + when, ids, np.full(len(ids), 1.85)))
            most = len(ids) * self.STRENGTH[use]        # more evidence than this there cannot be
            first = float(theta.min()) - most           # that far all can be pushed at once
            steps = np.arange(int(np.ceil((1.2 * most + float(np.ptp(theta)) + 5.0) / self.PUSH)))
            t = t0 + 5.0 + when[-1] + steps[:, None] * self.PUSH_MS + 0.0007 * np.arange(self.n_kinds)
            amount = np.full(t.shape, self.PUSH)
            amount[0] += first
            events.append((t.ravel(), np.tile(np.arange(kind.start_idx, kind.end_idx), len(steps)), amount.ravel()))
        out = np.full((len(items), self.n_kinds), np.nan)
        if events:
            sim = self._run(events, len(items), sum(len(ids) for _, ids in items) + (self.n_kinds + 5) * len(items) + 100, through, **kw)
            for t, nid in zip(sim.spike_times, sim.spike_neurons):
                i, k = int(t // self.GAP_MS), nid - kind.start_idx
                if 0 <= k < self.n_kinds and np.isnan(out[i, k]):
                    out[i, k] = (t - i * self.GAP_MS - 5.0 - items[i][0][-1]) / self.PUSH_MS
        return out

    def _settle(self, minds: Sequence[Spikes]) -> None:
        """Think back to every word many times; whichever kind wins learns, and becomes harder to excite."""
        rounds = np.concatenate([self.rng.permutation(len(minds)) for _ in range(self.NIGHTS)])
        batches = np.array_split(rounds, int(np.ceil(len(rounds) / self.AT_ONCE)))
        for batch, lr, ease in zip(batches, np.geomspace(*self.LR, len(batches)), np.geomspace(*self.EASE, len(batches))):
            won = self._decide(
                [minds[i] for i in batch], "USED", enable_learning=True, group_lr=self._learns["USED"] * np.float32(lr),
                a_plus=1.0, a_minus=0.0, ltd_inactive=self.FORGET,
            )
            wins = np.bincount([k for k in won if k is not None], minlength=self.n_kinds)
            self.ease += ease * (wins - wins.mean())

    def _notice_places(self, uses: np.ndarray, kinds: np.ndarray, at_once: int = 1000) -> None:
        first = self.net.populations["KIND"].start_idx
        self.net.theta_base[self.net.populations["KIND"].slice] = self.THETA
        n = int(np.ceil(len(kinds) / at_once))
        for lr, use, kind in zip(np.geomspace(*self.PLACE_LR, n), np.array_split(uses, n), np.array_split(kinds, n)):
            t0 = np.arange(len(kind)) * self.GAP_MS
            events = [(t0 + 6.0, first + kind, np.full(len(kind), 3 * self.THETA))]
            for side in (0, 1):
                there = use[:, side] >= 0
                events.append((t0[there] + 1.0 + 0.003 * side, use[there, side] + side * self.n_neighbours, np.full(int(there.sum()), 1.85)))
            self._run(events, len(kind), 5 * len(kind) + 100, self._through["PLACE"], enable_learning=True, group_lr=self._learns["PLACE"] * np.float32(lr),
                      a_plus=1.0, a_minus=0.0, ltd_inactive=self.PLACE_FORGET)

    # -- Asking --------------------------------------------------------------------
    def kind(self, word: str) -> Optional[int]:
        """The kind of a word; for one it rarely heard, what it seems to be from the uses it remembers."""
        if word not in self.kind_of and len(self.uses.get(word, ())):
            guess = self.guess([self.uses[word][-self.FEW:]])[0]
            if guess is None:
                return None
            self.kind_of[word] = guess
            self._guessed.add(word)
        return self.kind_of.get(word)

    def most_alike(self, word: str, others: Iterable[str], at_least: float = 0.0) -> Optional[str]:
        """
        Of `others`, the word of the same kind whose remembered neighbours are most like those of `word`.
        None if they are less alike than `at_least`; 1 is used in exactly the same places.
        """
        kind = self.kind(word)
        same = sorted(w for w in others if w != word and self.kind(w) == kind) if kind is not None else []
        if not same:
            return None
        mine = self._neighbourhood(word)
        alike, best = max((float(mine @ self._neighbourhood(w)), w) for w in same)
        return best if alike >= at_least else None

    def _neighbourhood(self, word: str) -> np.ndarray:
        """How often each neighbour was there, square root, unit length."""
        if word not in self._near:
            uses, n = self.uses[word], self.n_neighbours
            times = np.bincount((uses + [0, n])[uses >= 0], minlength=2 * n) ** 0.5
            self._near[word] = times / max(float(np.linalg.norm(times)), 1e-9)
        return self._near[word]

    def guess(self, uses: Sequence[np.ndarray]) -> List[Optional[int]]:
        """What kind each of several words seems to be, from a few uses of each (rows of `around`)."""
        minds = [self._replayed(u) for u in uses]
        return [k for i in range(0, len(minds), self.AT_ONCE) for k in self._decide(minds[i:i + self.AT_ONCE], "PLACE")]

    def at_home(self, utterances: Sequence[Utterance]) -> List[float]:
        """
        How well the words of each utterance sit where they are, on average: how much sooner their own
        kind fires in that place than the usual kind does. Words of no known kind say nothing.
        """
        words = [(n, k, use) for n, u in enumerate(utterances) for k, use in zip(map(self.kind, u), self.around(u)) if k is not None]
        sums = np.zeros(len(utterances))
        for i in range(0, len(words), self.AT_ONCE):
            some = words[i:i + self.AT_ONCE]
            fired = self._first_spikes([self._replayed(use[None]) for _, _, use in some], "PLACE", self._unopposed)
            for (n, k, _), t in zip(some, fired):
                if not np.isnan(t).all():
                    sums[n] += np.nanmean(t) - t[k]
        return [float(x) / max(len(u), 1) * self.PUSH for x, u in zip(sums, utterances)]

    def hear(self, utterance: Utterance) -> None:
        """Remember how the words were used just now, those it does not know well."""
        for w, use in zip(utterance, self.around(utterance)):
            if w not in self.kind_of or w in self._guessed:
                self.uses[w] = np.vstack([self.uses.get(w, np.empty((0, 2), dtype=np.int32)), use])[-self.REMEMBERED:]
                self._near.pop(w, None)
                if w in self._guessed:
                    self._guessed.discard(w)
                    del self.kind_of[w]

    # -- Saving ----------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        words = list(self.uses)
        np.savez_compressed(
            Path(path), weights=self.net.syn_weight, ease=self.ease, uses=np.concatenate(list(self.uses.values())).astype(np.int16),
            meta_json=json.dumps({
                "seed": self.seed, "n_kinds": self.n_kinds, "n_neighbours": self.n_neighbours, "neighbours": list(self.neighbours),
                "words": words, "n_uses": [len(self.uses[w]) for w in words],
                "kinds": [self.kind_of.get(w, -1) for w in words], "guessed": sorted(self._guessed),
            }),
        )

    @classmethod
    def load(cls, path: str | Path, use_cpp: bool = True) -> "WordKinds":
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        out = cls(meta["seed"], meta["n_kinds"], meta["n_neighbours"], use_cpp)
        out.net.syn_weight[:] = data["weights"]
        out.ease = data["ease"]
        out.neighbours = {w: i for i, w in enumerate(meta["neighbours"])}
        out.uses = dict(zip(meta["words"], np.split(data["uses"].astype(np.int32), np.cumsum(meta["n_uses"])[:-1])))
        out.kind_of = {w: k for w, k in zip(meta["words"], meta["kinds"]) if k >= 0}
        out._guessed = set(meta["guessed"])
        return out
