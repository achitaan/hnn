"""
Saying a sentence about a photo, one word at a time.

A second set of word neurons decides what to say next. They listen to cells that stand for what
was just said: the last word, the last two or three, what was said before, how long the sentence
is. And they are primed by sight: each gets a push that fits how unusually well `PhotoWords`
finds its word in the photo, until the word has been said.

They learn by listening to captions while looking at the photo, with the same rule as
`PhotoWords`: a neuron that kept silent although its word came next strengthens its synapses, one
that fired although another word came weakens them. No grammar, no kinds of words and no sentence is given
or stored. Captions with a word it does not know are not listened to.

To speak, all neurons are pushed at the same slow pace. The first to fire is said and becomes part of
what was just said.
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork
from neurogenesis.world.photo_world import words_of

END = "."
Heard = Tuple[int, Tuple[str, ...]]      # which photo, and what was said about it


def known_captions(captions: Sequence[Sequence[str]], words: Sequence[str], least: int = 4) -> List[Heard]:
    """Every caption made of known words only, with the number of its photo."""
    known = set(words)
    out = []
    for i, photo in enumerate(captions):
        for caption in photo:
            said = tuple(words_of(caption))
            if len(said) >= least and known.issuperset(said):
                out.append((i, said))
    return out


def cues(said: Sequence[str]) -> List[Tuple[Hashable, ...]]:
    """What there is to go by in what was said so far."""
    three, two, one = (["<start>"] * 3 + list(said))[-3:]
    out: List[Tuple[Hashable, ...]] = [("1", one), ("2", two, one), ("3", three, two, one), ("long", min(len(said), 14)), ("1 long", one, min(len(said) // 3, 5))]
    out += [("ago", w) for w in sorted(set(said[:-1]))]
    out += [("1 ago", one, w) for w in sorted(set(said[:-2]))]
    return out


class Talker:
    THETA = 100.0
    SCALE = 0.1          # evidence, in full synapses, that makes a word e times as likely
    RATE = (0.2, 0.02)   # change of a synapse from the first lesson to the last, shared by the cells that fire
    HEARD = 30           # times a cue must have come up to get a cell of its own
    TRUST = 1.5          # in sight while learning
    TRUST_SPEAKING = 1.75
    STRONGEST, WEAKEST, STEP = 9.0, -9.0, 0.05   # the slow push, in the same units as SCALE
    LONGEST = 18

    def __init__(self, words: Sequence[str], cells: Sequence[Tuple[Hashable, ...]], seed: int, use_cpp: bool = True):
        self.words = tuple(words) + (END,)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.cells = {c: i for i, c in enumerate(cells)}
        self.seed = seed
        self.backend = "cpp" if use_cpp else "python"
        self.rng = np.random.default_rng([seed, 4])
        self.common = np.zeros(len(self.words))
        net = EventDrivenSpikingNetwork(seed=seed)
        still = dict(theta_adapt_inc=0.0, heterogeneity=0.0, tau_trace_pre=200.0, tau_trace_post=200.0)
        net.add_population("SAID", "TALKING", max(1, len(self.cells)), is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, **still)
        net.add_population("NEXT", "TALKING", len(self.words), tau_m=1e5, tau_theta=20.0, tau_ref=3.0, theta_base=self.THETA, **still)
        net.add_projection("SAID->NEXT", "SAID", "NEXT", connectivity=1.0, w_init_range=(0.5, 0.5), w_min=0.0, w_max=1.0, delay_range=(1.0, 1.0))
        net.compile()
        self.net = net
        self.word0 = net.populations["NEXT"].start_idx
        self._silent = net.build_group_array({}, default=0.0).copy()
        self._learns = net.build_group_array({"SAID->NEXT": 1.0}, default=0.0).copy()

    # -- Running ----------------------------------------------------------------
    def _run(self, *events, t_max: float, max_spikes: int = 20000, **kw):
        t, neurons, currents = (np.concatenate(part) for part in zip(*events))
        sim = self.net.run(
            ext_times=t.astype(np.float64), ext_neurons=neurons.astype(np.int32), ext_currents=currents.astype(np.float32),
            t_max=t_max, max_spikes=max_spikes, backend=self.backend, **kw,
        )
        if sim.simultaneous_count:
            raise AssertionError("simultaneous spikes while talking")
        return sim

    def _heard(self, said: Sequence[str]) -> np.ndarray:
        return np.array(sorted(self.cells[c] for c in cues(said) if c in self.cells), dtype=np.int32)

    @staticmethod
    def _fire(cells: np.ndarray, at: float):
        return at + 0.003 * np.arange(len(cells)), cells, np.full(len(cells), 1.85)

    def _needs(self, cells: np.ndarray, sight: np.ndarray, trust: float) -> np.ndarray:
        """The push that would bring each neuron to its threshold if the cells told it nothing."""
        return self.THETA - 0.5 * len(cells) + self.SCALE * (self.common + trust * sight)

    # -- Learning ---------------------------------------------------------------
    @classmethod
    def raised_on(cls, words: Sequence[str], heard: Sequence[Heard], fits: np.ndarray, seed: int, use_cpp: bool = True) -> "Talker":
        """Listen once to every caption. `fits`: for each photo, how unusually well each word fits it."""
        times = Counter(c for _, said in heard for j in range(len(said) + 1) for c in cues(said[:j]))
        out = cls(words, [c for c, n in times.items() if n >= cls.HEARD], seed, use_cpp)
        came = Counter(w for _, said in heard for w in (*said, END))
        share = np.array([came[w] + 0.5 for w in out.words]) / sum(came.values())
        out.common = np.log(share / (1 - share))
        for k, i in enumerate(out.rng.permutation(len(heard))):
            photo, said = heard[i]
            out.listen(said, fits[photo], float(np.exp(np.interp(k / len(heard), (0, 1), np.log(cls.RATE)))))
        return out

    def listen(self, said: Sequence[str], fit: np.ndarray, rate: float) -> int:
        """Hear one caption, expecting each next word. Returns how many neurons were wrong."""
        n, wrong_ones = len(self.words), 0
        sight = np.append(fit, 0.0)
        ids = self.word0 + np.arange(n)
        for j, word in enumerate((*said, END)):
            cells, right = self._heard(said[:j]), self.index[word]
            push = self._needs(cells, sight, self.TRUST) + self.SCALE * self.rng.logistic(size=n)
            sim = self._run(self._fire(cells, 1.0), (10.0 + 0.001 * np.arange(n), ids, push), t_max=20.0)
            fired = sim.spike_counts[self.word0:self.word0 + n] > 0
            missed = [] if fired[right] else [right]
            fired[right] = False
            wrong = np.flatnonzero(fired)
            if len(cells) and (missed or len(wrong)):
                force = 3 * self.THETA
                self._run(
                    (1.0 + 0.001 * np.arange(len(wrong)), ids[wrong], np.full(len(wrong), force)),
                    self._fire(cells, 3.0),
                    (np.full(len(missed), 8.0), ids[missed], np.full(len(missed), force)),
                    t_max=20.0, enable_learning=True, group_lr=self._learns * np.float32(rate / len(cells)),
                    group_tx_gain=self._silent, a_plus=1.0, a_minus=1.0, ltd_inactive=0.0,
                )
            wrong_ones += len(missed) + len(wrong)
            sight[right] = 0.0
        return wrong_ones

    # -- Speaking ---------------------------------------------------------------
    def say(self, fit: np.ndarray) -> List[str]:
        """A sentence about a photo, from how unusually well each word fits it."""
        n = len(self.words)
        sight = np.append(fit, 0.0)
        steps = np.arange(int(round((self.STRONGEST - self.WEAKEST) / self.STEP)) + 1)
        when = (10.0 + 0.1 * steps[:, None] + 1e-4 * np.arange(n) * 100 / n).ravel()
        who = np.tile(self.word0 + np.arange(n), len(steps))
        said: List[str] = []
        while len(said) < self.LONGEST:
            cells = self._heard(said)
            push = np.full((len(steps), n), self.STEP * self.SCALE)
            push[0] = self._needs(cells, sight, self.TRUST_SPEAKING) - self.SCALE * self.STRONGEST
            if said:
                push[:, self.index[said[-1]]] = 0.0      # a neuron that has just fired is still tired
            # The first word neuron to fire is said, so nothing after it matters
            sim = self._run(self._fire(cells, 1.0), (when, who, push.ravel()), t_max=100.0, max_spikes=len(cells) + 1)
            fired = sim.spike_neurons[sim.spike_neurons >= self.word0]
            word = self.words[int(fired[0]) - self.word0] if len(fired) else END
            if word == END:
                break
            said.append(word)
            sight[self.index[word]] = min(sight[self.index[word]], 0.0)
        return said

    # -- Saving -----------------------------------------------------------------
    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            np.savez_compressed(f, words=np.array(self.words[:-1]), cells=json.dumps([repr(c) for c in self.cells]), weights=self.net.syn_weight, common=self.common, seed=self.seed)

    @classmethod
    def load(cls, path: Path) -> "Talker":
        with np.load(path, allow_pickle=False) as d:
            out = cls([str(w) for w in d["words"]], [ast.literal_eval(c) for c in json.loads(str(d["cells"]))], int(d["seed"]))
            out.net.syn_weight[:] = d["weights"]
            out.common = d["common"]
        return out


def most_alike(fit: np.ndarray, fits: np.ndarray, heard: Sequence[Heard]) -> List[str]:
    """For comparison: a caption heard with the photo most like this one, repeated word for word."""
    first: Dict[int, Tuple[str, ...]] = {}
    for photo, said in heard:
        first.setdefault(photo, said)
    photos = np.array(list(first))
    near = fits[photos] @ fit / np.linalg.norm(fits[photos], axis=1)
    return list(first[int(photos[near.argmax()])])
