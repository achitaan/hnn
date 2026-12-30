"""
Finding words in speech that comes without spaces, from statistics alone.

Nobody says where a word ends. What a listener does get is silence: whatever comes just before a
pause ends a word, and whatever comes just after one begins a word. `WordFinder` hears each
utterance as an unbroken run of sounds and decides after every sound whether a word ends there.
Two neurons race: BREAK (a word ends) and FLOW (it goes on). What drives them:

- the one to three sounds just heard, and the one to three that follow. Each such run has a
  neuron with a synapse to both, and the one belonging to whichever neuron fired grows;
- how expected the next sound was. A pair of sounds heard often drives FLOW, and sounds that are
  common anywhere drive BREAK, so a surprising transition speaks for a break (Saffran et al. 1996).

A real pause makes BREAK fire. Everywhere else the race itself decides, and the brain learns from
its own decision as if it were true, so a few words learned from pauses lead to many more.

All synapses follow one local rule (`_strengthen`): each use adds a fixed amount of transmitter,
and strength is its logarithm, so a synapse gains less the stronger it is. Adding up strengths then
weighs the evidence properly (compare Nessler et al. 2013). No synapse is ever told an answer.

An unsure ear need not decide: a sound can be given as {sound: weight}. The listener then hears the
utterance `hearings` times, each time with sounds drawn by their weights, and all hearings drive the race
together, each with its share of the strength. Runs that only a mistake produced are heard less often.

Not done by neurons: finding which run of sounds has a neuron already is a table lookup (as in
`conversation.sorting`), and the head start of BREAK, which matters a lot. It can be set by hand, or by
`settle`, which raises brains with different ones and keeps the brain whose words describe what it
heard most briefly (Rissanen 1978; Brent and Cartwright 1996). That is computed, without being told
where any word ends. It works for speech to babies, not for long sentences read aloud.
"""

from __future__ import annotations

from collections import Counter
from itertools import chain
from typing import Dict, Hashable, List, Mapping, Sequence, Tuple, Union

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork

Utterance = Sequence[Union[Hashable, Mapping[Hashable, float]]]
Place = Tuple[List[List[int]], List[List[int]]]   # neurons that fire before the race, and after it, one list per hearing


class WordFinder:
    GAP_MS = 3000.0       # between decisions, long enough for everything to calm down
    THETA = 100.0         # more than all the evidence there can be
    PUSH = 0.05           # evidence by which both neurons are pushed at a time
    PUSH_MS = 0.02
    LONGEST = 3           # sounds in a run
    BATCH = 10            # utterances heard before synapses change
    PAUSES_ONLY = 500     # utterances at first in which only pauses teach
    NEWBORN = 200.0       # transmitter a new run neuron takes over from the shorter run it extends
    USE = {"run": 100.0, "pair": 10.0, "sound": 1.0, "any": 1.0}   # transmitter gained per use
    PAIR_OFFSET = 2.3     # makes a pair that was never heard as surprising as 0.1 hearings

    def __init__(
        self, seed: int = 0, head_start: float = 2.0, use_cpp: bool = True, n_cues: int = 4096,
        runs: bool = True, expectation: bool = True, own_breaks: bool = True,
        hearings: int = 1, trust_in_expectation: int = 1,
    ):
        """`runs`, `expectation` and `own_breaks` switch off one source of evidence, to measure what it adds.
        `trust_in_expectation` is how often its neurons fire at each place.
        `hearings` and `head_start` can be changed later: clear speech needs only one hearing."""
        self.seed, self.head_start = seed, head_start
        self.runs, self.expectation, self.own_breaks = runs, expectation, own_breaks
        self.hearings, self.trust_in_expectation = hearings, trust_in_expectation
        self.rng = np.random.default_rng(seed)
        self.backend = "cpp" if use_cpp else "python"
        self.cues: Dict[Hashable, int] = {}
        self.use = np.zeros(n_cues)
        self.growths: List[int] = [n_cues]
        self.heard = 0
        self.spikes = 0
        self.net = self._build(n_cues)

    # -- Anatomy ---------------------------------------------------------------
    def _build(self, n_cues: int) -> EventDrivenSpikingNetwork:
        net = EventDrivenSpikingNetwork(seed=self.seed)
        same = dict(theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("CUE", "HEARING", n_cues, is_input=True, tau_m=12.0, tau_ref=0.5, theta_base=1.0, **same)
        net.add_population("KIND", "HEARING", 2, tau_m=400.0, tau_theta=20.0, tau_ref=3.0, theta_base=self.THETA, **same)
        net.add_population("KIND_INH", "HEARING", 1, is_inhibitory=True, tau_m=10.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.7, **same)
        net.add_projection("CUE->KIND", "CUE", "KIND", w_init_range=(0.0, 0.0), w_min=0.0, w_max=25.0, delay_range=(1.0, 1.25))
        net.add_projection("KIND->INH", "KIND", "KIND_INH", w_init_range=(0.9, 0.9), w_min=0.0, w_max=1.0, delay_range=(0.15, 0.16))
        net.add_projection("INH->KIND", "KIND_INH", "KIND", w_init_range=(-200.0, -200.0), w_min=-200.0, w_max=0.0, delay_range=(0.15, 0.16))
        net.compile()
        self._cue0 = net.populations["CUE"].start_idx
        self._kind0 = net.populations["KIND"].start_idx
        group = net.groups["CUE->KIND"]
        # synapses run cue by cue: first to BREAK, then to FLOW
        self._syn = slice(group.start_syn, group.start_syn + group.count)
        return net

    def _strengths(self) -> np.ndarray:
        """Strength of each cue's synapses onto BREAK (column 0) and FLOW (column 1)."""
        return self.net.syn_weight[self._syn].reshape(-1, 2)

    def _new_neuron(self, cue: Hashable, kind: str) -> int:
        if len(self.cues) >= self.growths[-1]:
            grown = self._build(2 * self.growths[-1])
            grown.inherit(self.net)
            self.net = grown
            self.use = np.pad(self.use, (0, self.growths[-1]))
            self.growths.append(2 * self.growths[-1])
        self.use[len(self.cues)] = self.USE[kind]
        self.cues[cue] = len(self.cues)
        return len(self.cues) - 1

    # -- Hearing ---------------------------------------------------------------
    def _hear(self, u: Utterance, rng: np.random.Generator) -> List[Utterance]:
        """The utterance as heard each time."""
        if not any(isinstance(x, Mapping) for x in u):
            return [u] * self.hearings
        columns = []
        for x in u:
            if isinstance(x, Mapping):
                each, weights = list(x), np.asarray(list(x.values()), dtype=float)
                if not len(each) or not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.any(weights > 0):
                    raise ValueError("sound weights must be finite, non-negative and have a positive sum")
                upto = np.cumsum(weights)
                draws = (rng.permutation(self.hearings) + rng.random(self.hearings)) / self.hearings   # evenly spread
                columns.append([each[min(int(k), len(each) - 1)] for k in np.searchsorted(upto, draws * upto[-1], side="right")])
            else:
                columns.append([x] * self.hearings)
        return list(zip(*columns))

    def _runs_at(self, s: Utterance, i: int, learning: bool) -> Tuple[List[int], List[int]]:
        """Neurons of the runs before and after place i: the longest known on each side, and the shorter ones."""
        longest, shorter = [], []
        for side in ("before", "after"):
            chain: List[int] = []
            for k in range(1, self.LONGEST + 1):
                if (i - k < 0) if side == "before" else (i + k > len(s)):
                    break
                cue = (side, tuple(s[i - k:i] if side == "before" else s[i:i + k]))
                n = self.cues.get(cue)
                if n is None:
                    if not learning:
                        break
                    n = self._new_neuron(cue, "run")
                    # a longer run starts out with the opinion of the shorter one
                    w = self._strengths()
                    share = 1.0 / (1.0 + np.exp(w[chain[-1], 1] - w[chain[-1], 0])) if chain else 0.5
                    w[n] = np.log(np.maximum(self.NEWBORN * np.array([share, 1.0 - share]), 1.0))
                chain.append(n)
            longest += chain[-1:]
            shorter += chain[:-1]
        return longest, shorter

    def _expectation_at(self, s: Utterance, i: int, learning: bool) -> List[int]:
        wanted = [(("sound", s[i - 1]), "sound"), (("sound again", s[i]), "sound"), (("pair", s[i - 1], s[i]), "pair"), ("any", "any")]
        return [self._new_neuron(c, k) if c not in self.cues else self.cues[c] for c, k in wanted if learning or c in self.cues]

    @staticmethod
    def _cue_events(groups: Sequence[List[List[int]]], starts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Flatten the cue volleys into event times, cue indices and counts per decision."""
        lengths = np.array([[len(heard) for heard in place] for place in groups], dtype=int)
        # Hearings are 0.6 ms apart so each cue can fire again. Within a
        # hearing, stagger the individual neurons by 0.003 ms.
        starts = starts[:, None] + 0.6 * np.arange(lengths.shape[1])
        counts = lengths.ravel()
        first = np.cumsum(counts) - counts
        cues = np.fromiter(chain.from_iterable(chain.from_iterable(groups)), dtype=np.int32)
        within = np.arange(len(cues)) - np.repeat(first, counts)
        times = np.repeat(starts, counts) + 0.003 * within
        return times, cues, lengths.sum(axis=1)

    def _race(self, places: List[Place]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Let BREAK and FLOW race at every place. Returns whether BREAK won at each, and which cue neurons
        fired where. The second list of a place fires after the race, only to learn from its outcome.
        """
        if not places:
            return np.zeros(0, bool), np.zeros(0, int), np.zeros(0, int)
        starts = self.GAP_MS * np.arange(len(places))
        before, after = zip(*places)
        early, now, counts = self._cue_events(before, starts + 1.0)
        late, then, _ = self._cue_events(after, starts + 100.0)

        # Add the cue strengths in firing order, using the synapses' own
        # precision. This only sets the shared initial push. The two neurons
        # still race one spike at a time in the event engine.
        evidence = np.zeros((len(places), 2), dtype=self.net.syn_weight.dtype)
        np.add.at(evidence, np.repeat(np.arange(len(places)), counts), self._strengths()[now])
        head_start = self.head_start + (self.PAIR_OFFSET * self.trust_in_expectation if self.expectation else 0.0)
        evidence = evidence / self.hearings + (head_start, 0.0)
        extra = len(before[0]) - 1    # a little evidence leaks away while hearing more
        steps = np.arange(60 + 4 * extra)
        times = starts[:, None, None] + 5.0 + 0.6 * extra + self.PUSH_MS * steps
        times = times + np.array([0.0, 0.004])[:, None]
        kinds = np.broadcast_to(self._kind0 + np.arange(2, dtype=np.int32)[:, None], times.shape)
        pushes = np.full(times.shape, self.PUSH, dtype=np.float32)
        first = self.THETA - evidence.max(axis=1) - 1.0 - 0.1 * extra
        pushes[:, 0, 0], pushes[:, 1, 0] = first + head_start, first

        t = np.concatenate((early, late, times.ravel()))
        n = np.concatenate((self._cue0 + now, self._cue0 + then, kinds.ravel()))
        c = np.concatenate((np.full(len(now) + len(then), 1.85, dtype=np.float32), pushes.ravel()))
        order = np.argsort(t, kind="stable")
        sim = self.net.run(
            ext_times=t[order], ext_neurons=n[order], ext_currents=c[order],
            t_max=len(places) * self.GAP_MS, max_spikes=len(now) + len(then) + 4 * len(places) + 100,
            group_tx_gain={"CUE->KIND": 1.0 / self.hearings}, backend=self.backend,
        )
        if not sim.is_strictly_sequential():
            raise AssertionError("simultaneous spikes while listening")
        self.spikes += sim.total_spikes
        place = (sim.spike_times // self.GAP_MS).astype(int)
        ran = (sim.spike_neurons >= self._kind0) & (sim.spike_neurons < self._kind0 + 2)
        where, first = np.unique(place[ran], return_index=True)
        if len(where) != len(places):
            raise AssertionError("a race without a winner")
        is_cue = (sim.spike_neurons >= self._cue0) & (sim.spike_neurons < self._cue0 + self.growths[-1])
        return sim.spike_neurons[ran][first] == self._kind0, place[is_cue], sim.spike_neurons[is_cue] - self._cue0

    def _strengthen(self, neurons: np.ndarray, kinds: np.ndarray) -> None:
        """Synapses used together with a spike of BREAK (0) or FLOW (1) gain transmitter; strength is its logarithm."""
        w = self._strengths()
        at = neurons * 2 + kinds
        used, times = np.unique(at, return_counts=True)
        gain = self.use[used // 2] * times / self.hearings
        flat = w.reshape(-1)
        flat[used] = np.minimum(np.log(np.exp(flat[used].astype(np.float64)) + gain), 25.0)

    def _place(self, runs: List[List[int]], expected: List[List[int]], after: List[List[int]]) -> Place:
        volleys = [run + each for run, each in zip(runs, expected)]
        return volleys + [each for each in expected for _ in range(self.trust_in_expectation - 1)], after

    def listen(self, utterances: Sequence[Utterance]) -> None:
        """Hear utterances, each followed by a pause, and learn from them."""
        for b in range(0, len(utterances), self.BATCH):
            batch = [u for u in utterances[b:b + self.BATCH] if len(u)]
            places, at_pause, counted = [], [], []
            for u in batch:
                heard = self._hear(u, self.rng)
                for i in range(len(u) + 1):
                    runs_at = [self._runs_at(s, i, learning=True) for s in heard] if self.runs else [([], [])] * len(heard)
                    if 0 < i < len(u):
                        expected = [self._expectation_at(s, i, learning=True) for s in heard] if self.expectation else [[]] * len(heard)
                        counted += [n for each in expected for n in each]
                        places.append(self._place([now for now, _ in runs_at], expected, [after for _, after in runs_at]))
                    else:
                        at_pause += [n for now, after in runs_at for n in now + after]
            won, where, cue = self._race(places)
            if self.runs:
                runs = self.use[cue] == self.USE["run"]
                if self.heard < self.PAUSES_ONLY or not self.own_breaks:
                    won = np.zeros_like(won)
                self._strengthen(cue[runs], np.where(won[where[runs]], 0, 1))
                # silence makes BREAK fire, whatever was heard around it
                self._strengthen(np.array(at_pause, dtype=int), np.zeros(len(at_pause), dtype=int))
            if counted:
                # these grow by being used, whatever follows: sounds onto BREAK, pairs and "any" onto FLOW
                counted_ = np.array(counted, dtype=int)
                self._strengthen(counted_, (self.use[counted_] == self.USE["pair"]) | (counted_ == self.cues["any"]))
            self.heard += len(batch)

    def breaks(self, utterances: Sequence[Utterance]) -> List[List[bool]]:
        """For each utterance, whether a word ends after each sound but the last. Learns nothing."""
        out: List[List[bool]] = []
        rng = np.random.default_rng(self.seed)
        for b in range(0, len(utterances), 50):
            batch = utterances[b:b + 50]
            places = []
            for u in batch:
                heard = self._hear(u, rng)
                for i in range(1, len(u)):
                    longest = [self._runs_at(s, i, learning=False)[0] if self.runs else [] for s in heard]
                    expected = [self._expectation_at(s, i, learning=False) if self.expectation else [] for s in heard]
                    places.append(self._place(longest, expected, []))
            won = iter(self._race(places)[0])
            out += [[bool(next(won)) for _ in range(1, len(s))] for s in batch]
        return out

    def words(self, utterance: Utterance) -> List[Tuple[Hashable, ...]]:
        """The utterance, cut into words."""
        out, start = [], 0
        for i, ends in enumerate(self.breaks([utterance])[0] + [True] if len(utterance) else [], start=1):
            if ends:
                out.append(tuple(utterance[start:i]))
                start = i
        return out


def description_length(utterances: Sequence[Utterance], breaks: Sequence[Sequence[bool]]) -> float:
    """
    How long a note would have to be that lists the words found and then says what was heard with them,
    per sound. Whole utterances as words make the list long; single sounds as words make the rest long.
    """
    words: Counter = Counter()
    for u, ends in zip(utterances, breaks):
        at = [0] + [i for i, e in enumerate(ends, start=1) if e] + [len(u)]
        words.update(tuple(u[a:b]) for a, b in zip(at, at[1:]))
    sounds = Counter(x for u in utterances for x in u)
    n, m = sum(sounds.values()), sum(words.values())
    spell = {x: -np.log(c / n) for x, c in sounds.items()}
    listed = sum(sum(spell[x] for x in w) + np.log(len(sounds) + 1) + 0.5 * np.log(m) for w in words)
    return float((listed - sum(c * np.log(c / m) for c in words.values())) / n)


def settle(
    utterances: Sequence[Utterance], seed: int = 0, head_starts: Sequence[float] = (1.5, 2.1, 2.7, 3.3, 3.9, 4.5, 5.1),
    judge: int = 4000, **parts,
) -> WordFinder:
    """Raise a brain with each head start, then look closer around the best, and keep the one with the briefest description."""
    raised: Dict[float, Tuple[float, WordFinder]] = {}

    def best(tries: Sequence[float]) -> float:
        for h in tries:
            finder = WordFinder(seed=seed, head_start=h, **parts)
            finder.listen(utterances)
            heard = utterances[-judge:]
            raised[h] = (description_length(heard, finder.breaks(heard)), finder)
            keep = min(raised, key=lambda x: raised[x][0])
            for x in raised:
                if x != keep:
                    raised[x] = (raised[x][0], None)   # only the best is still needed
        return keep

    first = best(head_starts)
    step = min(np.diff(sorted(head_starts))) / 2 if len(head_starts) > 1 else 0.3
    return raised[best([first - step, first + step])][1]
