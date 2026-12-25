"""
Word neurons that learn from photos and captions what in a photo goes with which word.

Every cell of the eye reaches every word neuron. While learning, a photo is shown and each word
neuron gathers what arrives. Then all are pushed by how common their word is and by some noise
of their own, so a neuron fires about as often as it believes its word belongs to the photo.
Then the captions are heard. A word that was said although its neuron kept silent makes that neuron
fire just after the eye's cells, so their synapses strengthen; a neuron that fired although nobody
said its word is made to fire just before them, so they weaken. Nothing else changes.

Nobody says which word goes with what in the photo, or which words can be seen at all ("dog") and
which cannot ("of").

When asked, the neurons are pushed slowly instead, each at a pace that fits how much its evidence
usually varies. How early a neuron fires is then how unusually well its word fits this photo.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork
from neurogenesis.photos.deep_eye import DeepEye
from neurogenesis.photos.eye import Eye
from neurogenesis.world.photo_world import words_of

AnyEye = Union[Eye, DeepEye]


class PhotoWords:
    THETA = 1000.0
    SCALE = 2.5          # evidence, in full synapses, that makes a word e times as likely
    RATE = 5.0           # change in a lesson, shared by all the cells that fire
    HABIT = 0.01         # how fast a neuron learns how common its word is
    STEPS = 200          # of the slow push, covering SPAN spreads either way
    SPAN = 8.0

    def __init__(self, words: Sequence[str], n_cells: int, n_active: int, seed: int, use_cpp: bool = True):
        self.words = tuple(words)
        self.index: Dict[str, int] = {w: i for i, w in enumerate(self.words)}
        self.n_active = n_active
        self.backend = "cpp" if use_cpp else "python"
        self.rng = np.random.default_rng([seed, 2])
        self.common = np.zeros(len(self.words))
        self.usual = np.zeros(len(self.words))
        self.spread = np.ones(len(self.words))
        net = EventDrivenSpikingNetwork(seed=seed)
        net.add_population("EYE", "PHOTOS", n_cells, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.0, heterogeneity=0.0,
                           tau_trace_pre=200.0, tau_trace_post=200.0)
        net.add_population("WORD", "PHOTOS", len(self.words), tau_m=1e5, tau_theta=20.0, tau_ref=3.0, theta_base=self.THETA, theta_adapt_inc=0.0, heterogeneity=0.0,
                           tau_trace_pre=200.0, tau_trace_post=200.0)
        net.add_projection("EYE->WORD", "EYE", "WORD", connectivity=1.0, w_init_range=(0.5, 0.5), w_min=0.0, w_max=1.0, delay_range=(1.0, 1.0))
        net.compile()
        self.net = net
        self.word0 = net.populations["WORD"].start_idx
        self._silent = net.build_group_array({}, default=0.0).copy()
        self._learns = net.build_group_array({"EYE->WORD": 1.0}, default=0.0).copy()
        # What arrives from the eye when nothing has been learned
        self.nothing = 0.5 * n_active

    # -- Saving -----------------------------------------------------------------
    def save(self, path: Path, eye: AnyEye) -> None:
        with open(path, "wb") as f:
            np.savez_compressed(f, words=np.array(self.words), weights=self.net.syn_weight, common=self.common, usual=self.usual,
                                spread=self.spread, **eye.state())

    @classmethod
    def load(cls, path: Path) -> Tuple["PhotoWords", AnyEye]:
        with np.load(path, allow_pickle=False) as d:
            eye = (DeepEye if "eye_meaning" in d else Eye).from_state(d)
            words = cls([str(w) for w in d["words"]], eye.n_cells, eye.n_active, 0)
            words.net.syn_weight[:] = d["weights"]
            words.common, words.usual, words.spread = d["common"], d["usual"], d["spread"]
        return words, eye

    # -- For comparison: a brain whose words have nothing, or the wrong thing, to do with photos ---------------
    def forget(self) -> None:
        self.net.syn_weight[:] = 0.5

    def mix_up(self, seed: int) -> None:
        order = np.random.default_rng([seed, 5]).permutation(len(self.words))
        self.words = tuple(self.words[i] for i in order)
        self.index = {w: i for i, w in enumerate(self.words)}

    # -- Running ----------------------------------------------------------------
    def _run(self, *events, t_max: float, **kw):
        t, neurons, currents = (np.concatenate(part) for part in zip(*events))
        sim = self.net.run(
            ext_times=t.astype(np.float64), ext_neurons=neurons.astype(np.int32),
            ext_currents=currents.astype(np.float32), t_max=t_max, max_spikes=20000, backend=self.backend, **kw,
        )
        if sim.simultaneous_count:
            raise AssertionError("simultaneous spikes while learning from photos")
        return sim

    def _seen(self, cells: np.ndarray, at: float):
        return at + 0.003 * np.arange(len(cells)), cells, np.full(len(cells), 1.85)

    # -- Learning ---------------------------------------------------------------
    def lesson(self, cells: np.ndarray, said: np.ndarray, rate: float = 1.0) -> int:
        """One photo and whether each word was said about it. Returns how many neurons were wrong."""
        n = len(self.words)
        noise = self.rng.logistic(size=n)
        push = self.THETA - self.nothing + self.SCALE * (self.common + noise)
        ids = self.word0 + np.arange(n)
        sim = self._run(self._seen(cells, 1.0), (10.0 + 0.001 * np.arange(n), ids, push), t_max=20.0)
        fired = sim.spike_counts[self.word0:self.word0 + n] > 0
        self.common += self.HABIT * rate * (said.astype(float) - fired)
        missed, wrong = np.flatnonzero(said & ~fired), np.flatnonzero(fired & ~said)
        if len(missed) or len(wrong):
            force = 3 * self.THETA
            self._run(
                (1.0 + 0.001 * np.arange(len(wrong)), ids[wrong], np.full(len(wrong), force)),
                self._seen(cells, 3.0),
                (8.0 + 0.001 * np.arange(len(missed)), ids[missed], np.full(len(missed), force)),
                t_max=20.0, enable_learning=True, group_lr=self._learns * np.float32(self.RATE / self.n_active * rate),
                group_tx_gain=self._silent, a_plus=1.0, a_minus=1.0, ltd_inactive=0.0,
            )
        return len(missed) + len(wrong)

    def strengthen(self, cells: np.ndarray, word: int, rate: float) -> None:
        """The word is said while these cells fire: its neuron fires just after them, so their synapses get stronger."""
        self._run(
            self._seen(cells, 3.0), (np.array([8.0]), np.array([self.word0 + word]), np.array([3 * self.THETA])), t_max=20.0, enable_learning=True,
            group_lr=self._learns * np.float32(rate), group_tx_gain=self._silent, a_plus=1.0, a_minus=1.0, ltd_inactive=0.0)

    def settle(self, looks: np.ndarray) -> None:
        """Get used to how much evidence each word usually gets, from photos already seen."""
        self.usual, self.spread = np.zeros(len(self.words)), np.full(len(self.words), self.n_active / (2 * self.SPAN))
        for least in (1.0, 0.05):     # roughly first, then finely
            fit = self.fits(looks)
            self.usual, self.spread = self.usual + fit.mean(0) * self.spread, np.maximum(fit.std(0) * self.spread, least)

    def learn(self, looks: np.ndarray, said: np.ndarray, first: int = 0, last: int = 0) -> None:
        """Go through photos `first` to `last` once, changing less and less towards the end of all of them."""
        for i in range(first, last or len(looks)):
            self.lesson(looks[i], said[i], rate=1.0 - 0.9 * i / len(looks))

    # -- Asking -----------------------------------------------------------------
    def belief(self, fit: np.ndarray) -> np.ndarray:
        """How likely it holds each word to be said of a photo it fits so well (0 is half of the time), common words more so than rare ones."""
        return (self.usual + fit * self.spread) / self.SCALE + self.common

    def fits(self, looks: np.ndarray) -> np.ndarray:
        """How unusually well each word fits each photo, from how early its neuron fires (photos, words)."""
        n = len(self.words)
        first = self.THETA - self.nothing - self.usual - self.SPAN * self.spread
        pace = 2 * self.SPAN * self.spread / self.STEPS
        k = np.arange(self.STEPS + 1)
        when = (10.0 + 0.1 * k[:, None] + 1e-4 * np.arange(n) * 100 / n).ravel()
        push = np.repeat(pace[None], len(k), axis=0)
        push[0] = first
        who = np.tile(self.word0 + np.arange(n), len(k))
        out = np.full((len(looks), n), -self.SPAN)
        for i, cells in enumerate(looks):
            sim = self._run(self._seen(cells, 1.0), (when, who, push.ravel()), t_max=60.0)
            t = sim.first_spike_times[self.word0:self.word0 + n]
            waited = np.floor((t - 10.0) / 0.1 + 1e-6)
            out[i] = np.where(t >= 0, self.SPAN - 2 * self.SPAN * waited / self.STEPS, -self.SPAN)
        return out


def common_words(captions: Sequence[Sequence[str]], share: float = 0.01) -> List[str]:
    """Every word heard with at least this share of the photos, whatever kind of word it is."""
    heard = Counter(w for photo in captions for w in {w for c in photo for w in words_of(c)})
    return [w for w, c in sorted(heard.items(), key=lambda x: (-x[1], x[0])) if c >= share * len(captions)]


def said_about(captions: Sequence[Sequence[str]], words: Sequence[str]) -> np.ndarray:
    index = {w: i for i, w in enumerate(words)}
    out = np.zeros((len(captions), len(words)), dtype=bool)
    for i, photo in enumerate(captions):
        for w in {w for c in photo for w in words_of(c)}:
            if w in index:
                out[i, index[w]] = True
    return out
