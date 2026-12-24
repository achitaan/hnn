"""
Learning words from talk that nobody explains, by hearing it while seeing and feeling what is around.

Nobody points and nobody says which word matters. `Overhearer` keeps, for every word form it
has heard a few times, the average of what its senses reported while the word was said. Most of what
is around when "flower" is said has nothing to do with flowers, but it differs from time to time,
while the flower is usually there. Two things turn the averages into meanings:

  - what is around anyway is taken off, by inhibition that has grown to match it. So "the", which is
    said about everything, ends up meaning nothing;
  - a word heard only a few times is trusted little, since anything may have been around by chance.

Word cells then add up the spikes of the senses. Pushed slowly towards their threshold, the one with
the most evidence speaks first. That names a thing, and turned around it finds the thing that a
sentence is about: the one for which any of the heard words speaks soonest.

The averages are kept by a local rule (each synapse sees its own receptor and whether its word was
heard; instar learning, as for the brain's pictures of words) that is computed directly from the
receptors' spike counts, not from spike times.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.engine.network import EventDrivenSpikingNetwork

SENSES = {"image": "vis_encoder", "touch": "touch_encoder", "taste": "taste_encoder", "sound": "sound_encoder"}
Spikes = Mapping[str, np.ndarray]     # what the receptors of each sense that is in use send about one thing


def receptor_spikes(brain: NeuroGenesisBrain, sensed: Mapping[str, Optional[np.ndarray]]) -> Dict[str, np.ndarray]:
    """How many spikes each of the brain's receptors sends about a thing, as in `build_external_spikes`."""
    out = {}
    for sense, encoder in SENSES.items():
        if sensed.get(sense) is not None:
            value = brain.look(sensed[sense]) if sense == "image" else sensed[sense]
            level = getattr(brain, encoder).encode(value)
            out[sense] = sum((level >= threshold).astype(np.float32) for threshold in (0.14, 0.26, 0.38))
    return out


class Overhearer:
    FAMILIAR = 5          # times a word form is heard before it gets a cell of its own
    DOUBT = 20.0          # hearings after which a word is trusted half
    RATE = 1 / 2000       # least that one hearing moves a word's average; the first ones move it more
    USUAL_RATE = 1 / 5000  # the same for the average of everything
    THETA = 40.0
    STEPS = 300           # of the slow push towards the threshold
    STEP_MS = 0.5
    LOOK_MS = (1.0, 30.0)

    def __init__(self, senses: Mapping[str, int], seed: int = 0, n_words: int = 512, use_cpp: bool = True, familiar: int = FAMILIAR):
        """`senses`: the number of receptors of each sense. `familiar` words get a cell the time they are heard that often."""
        self.senses = dict(senses)
        self.seed, self.familiar = seed, familiar
        self.backend = "cpp" if use_cpp else "python"
        ends = np.cumsum([0, *self.senses.values()])
        self.part = {s: slice(int(a), int(b)) for s, a, b in zip(self.senses, ends, ends[1:])}
        self.n_receptors = int(ends[-1])
        self.words: Dict[str, int] = {}
        self.strange: Dict[str, int] = {}     # word forms without a cell yet, and how often they were heard
        self.around = np.zeros((n_words, self.n_receptors), dtype=np.float32)   # by word: what is sensed when it is said
        self.times = np.zeros((n_words, len(self.senses)), dtype=np.int64)
        self.usual = np.zeros(self.n_receptors)          # what is sensed whatever is said
        self.usual_thing = np.zeros(self.n_receptors)    # the same for one thing alone, and its square
        self.usual_square = np.zeros(self.n_receptors)
        self.usual_times = np.zeros(len(self.senses), dtype=np.int64)
        self.net = self._build(n_words)
        self._settled = False

    @classmethod
    def for_brain(cls, brain: NeuroGenesisBrain, seed: int = 0) -> "Overhearer":
        return cls({s: getattr(brain, e).N_RECEPTORS if s == "image" else getattr(brain, e).n_receptors for s, e in SENSES.items()}, seed)

    def _build(self, n_words: int) -> EventDrivenSpikingNetwork:
        net = EventDrivenSpikingNetwork(seed=self.seed)
        n = self.n_receptors
        steady = dict(theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("SENSE", "OVERHEARING", n, is_input=True, tau_m=5.0, tau_ref=1.0, theta_base=1.0, **steady)
        net.add_population("SENSE_INH", "OVERHEARING", n, is_inhibitory=True, tau_m=5.0, tau_ref=1.0, theta_base=0.9, **steady)
        net.add_population("WORD", "OVERHEARING", n_words, tau_m=5000.0, tau_ref=1000.0, theta_base=self.THETA, **steady)
        net.add_projection("SENSE->INH", "SENSE", "SENSE_INH", one_to_one=True, w_init_range=(2.0, 2.0), w_min=0.0, w_max=2.0, delay_range=(0.05, 0.11))
        net.add_projection("SENSE->WORD", "SENSE", "WORD", connectivity=1.0, w_init_range=(0.0, 0.0), w_min=0.0, w_max=self.THETA, delay_range=(1.0, 2.0))
        net.add_projection("INH->WORD", "SENSE_INH", "WORD", connectivity=1.0, w_init_range=(0.0, 0.0), w_min=-self.THETA, w_max=0.0, delay_range=(1.0, 2.0))
        net.compile()
        return net

    def _grow(self) -> None:
        n = 2 * len(self.around)
        self.around = np.vstack([self.around, np.zeros_like(self.around)])
        self.times = np.vstack([self.times, np.zeros_like(self.times)])
        self.net = self._build(n)      # its synapses are set from the averages in `_settle`

    # -- Listening ------------------------------------------------------------------
    def _notice(self, word: str) -> Optional[int]:
        if word not in self.words:
            self.strange[word] = self.strange.get(word, 0) + 1
            if self.strange[word] < self.familiar:
                return None
            del self.strange[word]
            if len(self.words) == len(self.around):
                self._grow()
            self.words[word] = len(self.words)
        return self.words[word]

    def overhear(self, words: Sequence[str], things: Sequence[Spikes]) -> None:
        """Something is said while these things are around."""
        cells = np.array([c for c in map(self._notice, dict.fromkeys(words)) if c is not None], dtype=np.int64)
        for i, (sense, part) in enumerate(self.part.items()):
            felt = [t[sense] for t in things if sense in t]
            if not felt:
                continue
            seen = np.sum(felt, axis=0)      # the eye goes over all of them
            self.usual_times[i] += 1
            rate = max(1.0 / self.usual_times[i], self.USUAL_RATE)
            self.usual[part] += rate * (seen - self.usual[part])
            self.usual_square[part] += rate * (np.mean(np.square(felt), axis=0) - self.usual_square[part])
            self.usual_thing[part] += rate * (np.mean(felt, axis=0) - self.usual_thing[part])
            self.times[cells, i] += 1
            rates = np.maximum(1.0 / self.times[cells, i], self.RATE)[:, None]
            self.around[cells, part] += (rates * (seen - self.around[cells, part])).astype(np.float32)
        self._settled = False

    # -- What the words have come to mean ---------------------------------------------
    def meanings(self) -> np.ndarray:
        """By word and receptor, how much each spike speaks for the word, or against it."""
        n = len(self.words)
        out = np.zeros((n, self.n_receptors))
        for i, part in enumerate(self.part.values()):
            times = self.times[:n, i][:, None]
            more = np.where(times > 0, self.around[:n, part] - self.usual[part], 0.0)
            # A sense that reports with many spikes counts no more than one that reports with few
            size = max(float(self.usual_square[part].sum()), 1e-9)
            out[:, part] = more * times / (times + self.DOUBT) / size
        return out

    def _settle(self) -> None:
        """Set the synapses to what was learned: excitation where a receptor speaks for a word, inhibition where against."""
        if self._settled:
            return
        meanings = self.meanings()
        self._scale = 0.25 * self.THETA / max(float((np.abs(meanings) @ np.full(self.n_receptors, 3.0)).max(initial=0.0)), 1e-9)
        self._usually = {s: self._scale * (meanings[:, p] @ self.usual_thing[p]) for s, p in self.part.items()}
        weights = np.zeros((self.n_receptors, len(self.around)), dtype=np.float32)
        weights[:, : len(meanings)] = self._scale * meanings.T
        self.net.syn_weight[self.net.groups["SENSE->WORD"].slice] = np.maximum(weights, 0.0).ravel()
        self.net.syn_weight[self.net.groups["INH->WORD"].slice] = np.minimum(weights, 0.0).ravel()
        self._settled = True

    # -- Speaking and understanding -------------------------------------------------
    def _listen(self, cells: np.ndarray, thing: Spikes, max_spikes: int, again: bool = False) -> List[Tuple[int, float]]:
        """
        Sense one thing while these word cells are ready; (cell, when it spoke) in order.
        `again`: the call just before was for the same cells, so the engine may keep what it prepared.
        """
        self._settle()
        net = self.net
        sense0, word0 = net.populations["SENSE"].start_idx, net.populations["WORD"].start_idx
        times, neurons, currents = [], [], []
        for sense, spikes in thing.items():
            at = np.arange(self.part[sense].start, self.part[sense].stop)
            for k in range(int(np.max(spikes))):
                on = at[np.asarray(spikes) > k]
                first = self.LOOK_MS[0] + (self.LOOK_MS[1] - self.LOOK_MS[0]) * k / 3
                times.append(first + 0.013 * np.arange(len(on)))
                neurons.append(sense0 + on)
                currents.append(np.full(len(on), 1.85))
        # How ready a cell is makes up for what things in general would tell it
        ready = 0.5 * self.THETA - sum(self._usually[s][cells] for s in thing)
        push = np.full((self.STEPS, len(cells)), 0.75 * self.THETA / (self.STEPS - 1))
        push[0] = ready
        within = np.arange(len(cells)) * self.STEP_MS / (len(cells) + 1)
        times.append((self.LOOK_MS[1] + 5.0 + self.STEP_MS * np.arange(self.STEPS)[:, None] + within).ravel())
        neurons.append(np.tile(word0 + cells, self.STEPS))
        currents.append(push.ravel())
        t, n, c = (np.concatenate(x) for x in (times, neurons, currents))
        order = np.argsort(t, kind="stable")
        silent = np.ones(len(self.around), dtype=bool)
        silent[cells] = False
        net.is_lesioned[word0 : word0 + len(silent)] = silent
        n_receptor_spikes = 2 * sum(int(np.sum(s)) for s in thing.values())
        sim = net.run(
            ext_times=t[order].astype(np.float64), ext_neurons=n[order].astype(np.int32), ext_currents=c[order].astype(np.float32),
            t_max=float(t.max()) + 1.0, max_spikes=n_receptor_spikes + max_spikes, backend=self.backend, reuse_edge_cache=again,
        )
        net.is_lesioned[word0 : word0 + len(silent)] = False
        if sim.simultaneous_count:
            raise AssertionError("simultaneous spikes while listening")
        spoke = (sim.spike_neurons >= word0) & (sim.spike_neurons < word0 + len(silent))
        when = sim.spike_times[spoke]
        return [(int(c), float(w)) for c, w in zip(sim.spike_neurons[spoke] - word0, when)]

    def names(self, thing: Spikes, n: int = 1) -> List[str]:
        """The first `n` words that come to mind about a thing."""
        if not self.words:
            return []
        said = {v: k for k, v in self.words.items()}
        return [said[c] for c, _ in self._listen(np.arange(len(self.words)), thing, n)][:n]

    def which(self, words: Sequence[str], things: Sequence[Spikes]) -> Optional[int]:
        """Which of the things the words are about: the one for which any of them speaks soonest."""
        cells = np.array(sorted({self.words[w] for w in words if w in self.words}), dtype=np.int64)
        if len(cells) == 0:
            return None
        soonest = [min((w for _, w in self._listen(cells, t, 1, again=i > 0)), default=np.inf) for i, t in enumerate(things)]
        return int(np.argmin(soonest)) if np.isfinite(min(soonest)) else None

    # -- Saving ---------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        n = len(self.words)
        np.savez_compressed(
            Path(path), around=self.around[:n], times=self.times[:n], usual=self.usual, usual_thing=self.usual_thing,
            usual_square=self.usual_square, usual_times=self.usual_times,
            meta_json=json.dumps({"senses": self.senses, "seed": self.seed, "familiar": self.familiar, "n_words": len(self.around),
                                  "words": list(self.words), "strange": self.strange}),
        )

    @classmethod
    def load(cls, path: str | Path, use_cpp: bool = True) -> "Overhearer":
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        out = cls(meta["senses"], meta["seed"], meta["n_words"], use_cpp, meta["familiar"])
        out.words = {w: i for i, w in enumerate(meta["words"])}
        out.strange = dict(meta["strange"])
        out.around[: len(out.words)] = data["around"]
        out.times[: len(out.words)] = data["times"]
        for name in ("usual", "usual_thing", "usual_square", "usual_times"):
            setattr(out, name, data[name])
        return out


class NameFinder:
    """
    Finds other people's names for things the brain knows, such as "penny" for its coin.

    A name is said when the thing is around, but so is "cream" when there is ice. What gives "cream"
    away is that the ice was just called by its name: a thing that has been named needs no second
    name (mutual exclusivity, Markman & Wachtel 1988). So a word is only linked to things around
    whose name was not heard in this stretch of talk. A guess has to hold on two days in a row, and
    on the second the first day's guesses count as names as well.

    What is around is what the brain recognises. The links are kept as counts, not by spiking cells.
    """

    SURE = 0.5        # how much more often than usual the thing must be around, unnamed, when the word is said
    DOUBT = 5.0       # hearings after which a word is trusted half
    FAMILIAR = 5

    def __init__(self, own_names: Iterable[str] = ()):
        self.own_names = frozenset(own_names)
        self.guesses: Dict[str, str] = {}
        self.found: Dict[str, str] = {}
        self._new_day()

    def _new_day(self) -> None:
        self.heard: Counter = Counter()
        self.with_thing: Counter = Counter()
        self.usual: Counter = Counter()
        self.utterances = 0

    def overhear(self, talk: Sequence[Sequence[str]], things: Iterable[Optional[str]]) -> None:
        """One stretch of talk, utterance by utterance, and the things recognised around (None for unknown ones)."""
        around = {t for t in things if t is not None}
        said: Set[str] = set()
        for words in map(set, talk):
            said |= words
            self.utterances += 1
            self.usual.update(around)
            for word in words - self.own_names:
                self.heard[word] += 1
                self.with_thing.update((word, t) for t in around - self.named(word, words, said))

    def named(self, word: str, now: Set[str], lately: Set[str]) -> Set[str]:
        """
        Things called by a name other than `word`. For a word that is itself taken for a name, only in the
        same breath: people do say "a penny" and then "that coin".
        """
        return {self.guesses.get(w, w) for w in (now if word in self.guesses else lately) if w != word}

    def sleep(self) -> Dict[str, str]:
        """End the day: keep what held twice, and take the day's best guesses along. Returns the names found so far."""
        best: Dict[str, Tuple[float, str]] = {}
        for (word, thing), n in self.with_thing.items():
            times = self.heard[word]
            more = (n / times - self.usual[thing] / self.utterances) * times / (times + self.DOUBT)
            if times >= self.FAMILIAR and more >= max(self.SURE, best.get(word, (0.0, ""))[0]):
                best[word] = (more, thing)
        today = {word: thing for word, (_, thing) in best.items()}
        self.found.update({w: t for w, t in today.items() if self.guesses.get(w) == t})
        self.guesses = {**today, **self.found}
        self._new_day()
        return self.found
