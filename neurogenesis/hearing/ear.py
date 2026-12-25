"""
Learning to tell spoken words apart, whoever says them.

  sound -> cochlea -> SOUND (cells that each like one short shape of sound) -> WORD

Six groups of cells each hear something else in the same sound (`GROUPS`): how loud every pitch is, what
suddenly starts, how neighbouring pitches differ, in shorter or longer stretches. They mishear different
words, so they do better together than any one of them, however large.

The `SoundCells` of a group come to prefer the shapes of sound that occur in speech, by competition. What differs
when several people say the same moment of the same word is toned down first, because it says who is
speaking and not what is said. A cell that fires passes its spike down delay lines, so there is one
synapse for every cell and part of the word: "an s at the start" and "an s at the end" count apart.

Word neurons learn from each group by itself, add up what arrives and are then all pushed towards their threshold at the same
pace, as in `conversation.sorting`, so the word with the most evidence fires first. In a sentence, the
words around it add evidence of their own (`EXPECT`), which is learned from the lesson sentences.

What is spiking and what is not: answering runs in the event-driven network (`hear`). Practice needs
hundreds of thousands of hearings, so `learn` computes the same sums and the same local change (the
right word's active synapses up, those of words that came too close down) in batches, and then sets
the synapses. `evidence` is that sum; `tests/test_hearing.py` checks that both name the same words.
The cochlea, the competition among sound cells and the toning down are computed as well.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import _sparsetools, csr_matrix, hstack, vstack

from neurogenesis.engine.network import EventDrivenSpikingNetwork
from neurogenesis.hearing.cochlea import BANDS, MOMENTS, cochlea

HOP = 2             # moments between two looks
PARTS = 8           # parts of a second that word neurons tell apart
WINNERS = 10        # sound cells that fire at each look
START, END = "<start>", "<end>"
STRANGE = "<strange>"      # what the ear can be taught to call words that it does not know
UNHEARD = "mumble"         # and what it passes on for them: like the mumbling in the lessons, it means nothing


def _change(x: np.ndarray, reach: int, axis: int) -> np.ndarray:
    """How the loudness around each moment (axis 1) or pitch (axis 2) rises from `reach` before it to `reach` after it."""
    padded = np.pad(x, [(reach, reach) if a == axis else (0, 0) for a in range(3)], mode="edge")
    n = x.shape[axis]
    return padded.take(np.arange(n) + 2 * reach, axis=axis) - padded.take(np.arange(n), axis=axis)


# What cells can hear in the cochlea's report, the logarithm of how strong each pitch is
ASPECTS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "level": lambda x: x,
    "loudness": lambda x: np.exp(x / 3),                         # as loud as it seems: only what is strong counts
    "starts": lambda x: _change(x, 1, 1),
    "loud starts": lambda x: _change(np.exp(x / 3), 2, 1),
    "slopes": lambda x: _change(x, 3, 2),                        # between neighbouring pitches
}
# (aspect, moments of 10 ms that one cell listens to) for each group of cells
GROUPS = (("level", 10), ("loud starts", 10), ("starts", 10), ("level", 5), ("loudness", 5), ("slopes", 5))


def adapt(loudness: np.ndarray) -> np.ndarray:
    """Get used to the room and the loudness of a voice: (n, MOMENTS, BANDS)."""
    x = np.asarray(loudness, dtype=np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    return x / (x.std(axis=(1, 2), keepdims=True) + 1e-3)


def other_voice(x: np.ndarray, rng: np.random.Generator, pitch: float = 2.0, late: int = 4) -> np.ndarray:
    """The same words as if from a longer or shorter throat, and a little earlier or later."""
    n = len(x)
    shift, stretch = rng.uniform(-pitch, pitch, n), rng.uniform(-0.04 * pitch, 0.04 * pitch, n)
    place = np.clip(np.arange(BANDS) * (1 + stretch[:, None]) + shift[:, None], 0, BANDS - 1.001)
    low = place.astype(int)
    part = (place - low).astype(np.float32)[:, None]
    when = np.clip(np.arange(MOMENTS) + rng.integers(-late, late + 1, n)[:, None], 0, MOMENTS - 1)
    x = np.take_along_axis(x, when[:, :, None], axis=1)
    return np.take_along_axis(x, low[:, None], axis=2) * (1 - part) + np.take_along_axis(x, low[:, None] + 1, axis=2) * part


def _shapes(x: np.ndarray, length: int, hop: int) -> np.ndarray:
    """Every stretch of `length` moments, evened out in level and contrast: (n, looks, length * BANDS)."""
    v = np.lib.stride_tricks.sliding_window_view(x, length, axis=1)[:, ::hop]
    v = v.reshape(*v.shape[:2], -1)
    v = v - v.mean(axis=-1, keepdims=True)
    return v / np.sqrt(v.var(axis=-1, keepdims=True) + 0.1)


class SoundCells:
    """A group of cells that each prefer one short shape of the same aspect of sound."""

    def __init__(self, n: int, seed: int, aspect: str = "level", length: int = 10, directions: int = 20):
        self.n, self.directions = n, directions
        self.aspect, self.length = aspect, length
        self.rng = np.random.default_rng(seed + 77)
        self.mean = np.zeros(length * BANDS, np.float32)
        self.view = np.zeros((length * BANDS, directions), np.float32)
        self.prefers = np.zeros((directions, n), np.float32)

    def _attend(self, loudness: np.ndarray) -> np.ndarray:
        return adapt(ASPECTS[self.aspect](np.asarray(loudness, dtype=np.float32)))

    def grow(self, loudness: np.ndarray, words: np.ndarray, rounds: int = 8) -> None:
        """Listen to many words, `words[i]` being the one said in `loudness[i]`."""
        x = self._attend(loudness)
        shapes = _shapes(x, self.length, 4)
        self.mean = shapes.reshape(-1, shapes.shape[-1]).mean(axis=0)
        # Across voices: how the same moment of the same word differs. Across moments: how those averages differ.
        voices = np.zeros((shapes.shape[-1],) * 2, np.float32)
        averages = []
        for w in np.unique(words):
            same = shapes[words == w]
            average = same.mean(axis=0, keepdims=True)
            d = (same - average).reshape(-1, shapes.shape[-1])
            voices += d.T @ d
            averages.append(average[0])
        size, axes = np.linalg.eigh(voices / (len(shapes) * shapes.shape[1]))
        calm = axes / np.sqrt(size + 0.02 * size.max())
        between = np.cov((np.concatenate(averages) - self.mean) @ calm, rowvar=False)
        self.view = (calm @ np.linalg.eigh(between)[1][:, -self.directions:]).astype(np.float32)

        looks = _shapes(x[self.rng.permutation(len(x))[:4000]], self.length, 1)
        pick = self.rng.permutation(looks.shape[1])[:20]
        heard = (looks[:, pick].reshape(-1, looks.shape[-1]) - self.mean) @ self.view
        self.prefers = self._compete(heard, rounds).T

    def _compete(self, heard: np.ndarray, rounds: int) -> np.ndarray:
        """Each shape moves the one cell that likes it best; cells that never win start over."""
        cells = heard[self.rng.choice(len(heard), self.n, replace=False)]
        cells = cells / np.linalg.norm(cells, axis=1, keepdims=True)
        for _ in range(rounds):
            winner = np.concatenate([(part @ cells.T).argmax(axis=1) for part in np.array_split(heard, max(1, len(heard) // 8192))])
            moved = np.asarray(csr_matrix((np.ones(len(heard), np.float32), (winner, np.arange(len(heard)))), (self.n, len(heard))) @ heard)
            idle = np.bincount(winner, minlength=self.n) == 0
            moved[idle] = heard[self.rng.choice(len(heard), int(idle.sum()))]
            cells = moved / np.linalg.norm(moved, axis=1, keepdims=True)
        return cells.astype(np.float32)

    def winners(self, loudness: np.ndarray, hop: int) -> Tuple[np.ndarray, np.ndarray]:
        """The cells that fire at each look, (n, looks, WINNERS) in no order, and how strongly each was driven."""
        shapes = _shapes(self._attend(loudness), self.length, hop)
        n, looks, _ = shapes.shape
        drive = (shapes.reshape(n * looks, -1) - self.mean) @ self.view @ self.prefers
        best = np.argpartition(drive, self.n - WINNERS, axis=1)[:, -WINNERS:]
        return tuple(a.reshape(n, looks, WINNERS) for a in (best, np.take_along_axis(drive, best, axis=1)))

    def fire(self, loudness: np.ndarray) -> csr_matrix:
        """Which cells fire in which part of each word: (n, cells * PARTS) of ones."""
        rows = []
        for part in np.array_split(loudness, max(1, len(loudness) // 25)):
            best = self.winners(part, HOP)[0]
            n, looks, _ = best.shape
            when = (np.arange(looks) * HOP + self.length / 2) / MOMENTS * PARTS
            here = when.astype(int)
            near = np.clip(np.where(when - here < 0.5, here - 1, here + 1), 0, PARTS - 1)   # parts overlap
            lines = np.concatenate([best * PARTS + p[None, :, None] for p in (here, near)], axis=2).reshape(n, -1)
            lines.sort(axis=1)
            new = np.ones(lines.shape, bool)
            new[:, 1:] = lines[:, 1:] != lines[:, :-1]
            rows.append((lines[new].astype(np.int32), new.sum(axis=1)))
        ids = np.concatenate([r[0] for r in rows])
        ends = np.concatenate([[0], np.cumsum(np.concatenate([r[1] for r in rows]))])
        return csr_matrix((np.ones(len(ids), np.float32), ids, ends), shape=(len(loudness), self.n * PARTS))


@dataclass
class Heard:
    word: Optional[str]
    likely: List[str]          # in the order in which their neurons fired
    simultaneous_count: int = 0
    behind: List[float] = field(default_factory=list)   # by how much evidence each is behind the first, from how much later it fired

    @property
    def lead(self) -> float:
        return self.behind[1] if len(self.behind) > 1 else float("inf")


class Ear:
    """Names spoken words. `learn` first, then `hear` a recording or `hear_sentence`."""

    LR = (0.02, 0.002)     # from the first round of practice to the last
    MARGIN = 10.0          # lead below which there is still something to learn
    LAPSES = 0.6           # share of sound cells that fail to get through in practice
    BATCH = 256
    RIVALS = 8             # words at most that are pushed down by one mistake

    def __init__(self, words: Sequence[str], seed: int = 0, n_cells: int = 2500, use_cpp: bool = True, groups: Sequence[Tuple[str, int]] = GROUPS):
        self.words = tuple(words)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.seed = seed
        self.backend = "cpp" if use_cpp else "python"
        self.rng = np.random.default_rng(seed + 78)
        self.groups = [SoundCells(n_cells, seed + 1000 * i, aspect, length) for i, (aspect, length) in enumerate(groups)]
        self.sound = np.zeros((len(groups) * n_cells * PARTS, len(self.words)), np.float32)   # synapses SOUND -> WORD
        self.contexts: Dict[Tuple[str, ...], int] = {}
        self.expect = np.zeros((0, len(self.words)), np.float32)                # synapses EXPECT -> WORD
        self.remembered: Optional[csr_matrix] = None
        self.remembered_words = np.zeros(0, np.int32)
        self._net: Optional[EventDrivenSpikingNetwork] = None

    # -- Learning --------------------------------------------------------------
    def learn(self, loudness: np.ndarray, words: Sequence[str], rounds: int = 4, voices: int = 1, verbose: bool = False) -> None:
        """Practise on recordings and the words said in them, each also in `voices` made-up voices."""
        y = np.array([self.index[w] for w in words])
        some = np.sort(self.rng.permutation(len(y))[:12_000])
        self.sound = np.concatenate([
            self._learn_from(cells, loudness, y, some, rounds, voices, verbose) for cells in self.groups
        ]) / np.float32(len(self.groups))
        self._net = None

    def _learn_from(self, cells: SoundCells, loudness: np.ndarray, y: np.ndarray, some: np.ndarray, rounds: int, voices: int, verbose: bool) -> np.ndarray:
        """Let one group of cells grow, and practise naming words with it alone. Returns its synapses."""
        cells.grow(loudness[some], y[some])
        chunks = np.array_split(np.arange(len(y)), max(1, len(y) // 2000))      # no need to hold it all at once
        spikes = [vstack([cells.fire(loudness[c]) for c in chunks], format="csr")]
        for _ in range(voices):
            spikes.append(vstack([cells.fire(other_voice(np.asarray(loudness[c], np.float32), self.rng)) for c in chunks], format="csr"))
        sound = np.zeros((cells.n * PARTS, len(self.words)), np.float32)
        order_of = [(i, j) for i in range(voices + 1) for j in range(0, len(y), self.BATCH)]
        for r, lr in enumerate(np.geomspace(*self.LR, rounds)):
            shuffles = [self.rng.permutation(len(y)) for _ in spikes]
            wrong = 0
            for k in self.rng.permutation(len(order_of)):
                i, j = order_of[k]
                rows = shuffles[i][j:j + self.BATCH]
                wrong += self._practise(sound, spikes[i][rows], y[rows], lr)
            if verbose:
                print(f"{cells.aspect}, round {r + 1}: {wrong / (len(y) * len(spikes)):.3f} wrong in practice", flush=True)
        return sound

    def _change(self, evidence: np.ndarray, right: np.ndarray, margin: float) -> Tuple[np.ndarray, int]:
        """+1 for the right word per rival that came too close, -1 for each rival (at most RIVALS)."""
        here = np.arange(len(right))
        own = evidence[here, right].copy()
        evidence[here, right] = -np.inf
        most = min(self.RIVALS, evidence.shape[1] - 1)
        rivals = np.argpartition(-evidence, most, axis=1)[:, :most]
        lead = own[:, None] - np.take_along_axis(evidence, rivals, axis=1)
        change = np.zeros_like(evidence)
        np.put_along_axis(change, rivals, -(lead < margin).astype(np.float32), axis=1)
        change[here, right] = (lead < margin).sum(axis=1)
        return change, int((lead.min(axis=1) <= 0).sum())

    def _practise(self, sound: np.ndarray, spikes: csr_matrix, right: np.ndarray, lr: float) -> int:
        spikes.data = (self.rng.random(spikes.nnz) >= self.LAPSES).astype(np.float32)
        spikes.eliminate_zeros()
        change, wrong = self._change(np.asarray(spikes @ sound), right, self.MARGIN)
        learns = np.flatnonzero(change.any(axis=1))
        spikes, change = spikes[learns], change[learns]
        # sound += lr * spikes.T @ change, without a copy of `sound`, which is large
        _sparsetools.csc_matvecs(*spikes.shape[::-1], change.shape[1], spikes.indptr, spikes.indices, spikes.data * np.float32(lr), change.ravel(), sound.ravel())
        return wrong

    # -- Listening ---------------------------------------------------------------
    def fire(self, loudness: np.ndarray) -> csr_matrix:
        return hstack([cells.fire(loudness) for cells in self.groups], format="csr")

    def evidence(self, spikes: csr_matrix) -> np.ndarray:
        """What reaches each word neuron, computed directly. `hear` lets the neurons find out."""
        return np.asarray(spikes @ self.sound)

    def _network(self) -> EventDrivenSpikingNetwork:
        """The neurons and synapses behind the sums above."""
        if self._net is not None:
            return self._net
        n = len(self.words)
        net = EventDrivenSpikingNetwork(seed=self.seed)
        quick = dict(is_input=True, tau_m=12.0, tau_ref=0.01, theta_base=1.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("SOUND", "HEARING", len(self.sound), **quick)
        net.add_population("EXPECT", "HEARING", max(1, len(self.expect)), **quick)
        net.add_population("PUSH", "HEARING", 1, **quick)
        net.add_population("WORD", "HEARING", n, tau_m=self.TAU_MS, tau_theta=20.0, tau_ref=1000.0, theta_base=self.THETA, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("WORD_INH", "HEARING", 1, is_inhibitory=True, tau_m=1000.0, tau_theta=10.0, tau_ref=1.0, theta_base=(self.LIKELY - 0.5) / self.LIKELY, theta_adapt_inc=0.0, heterogeneity=0.0)
        fixed = dict(connectivity=1.0, w_min=0.0, delay_range=(0.02, 0.03))
        for name, source, weights in (("SOUND->WORD", "SOUND", self.sound), ("EXPECT->WORD", "EXPECT", self.expect)):
            net.add_projection(name, source, "WORD", connectivity=1.0, w_init_range=(0.0, 0.0), w_min=0.0, w_max=float(np.ptp(weights, axis=1).max(initial=0.0)) + 1.0, delay_range=(1.0, 1.25))
        net.add_projection("PUSH->WORD", "PUSH", "WORD", w_init_range=(self.PUSH, self.PUSH), w_max=self.RUSH, **fixed)
        net.add_projection("WORD->INH", "WORD", "WORD_INH", w_init_range=(1 / self.LIKELY, 1 / self.LIKELY), w_max=1.0, **fixed)
        net.add_projection("INH->WORD", "WORD_INH", "WORD", connectivity=1.0, w_init_range=(-4 * self.THETA,) * 2, w_min=-4 * self.THETA, w_max=0.0, delay_range=(0.02, 0.03))
        net.compile()
        # Excitatory synapses cannot be negative. Raising all synapses of one cell alike changes nothing
        # about which word is ahead, so the lowest of each cell is put at zero.
        for name, weights in (("SOUND->WORD", self.sound), ("EXPECT->WORD", self.expect)):
            if len(weights):
                group = net.groups[name].slice
                source = net.syn_pre[group] - net.populations[name.split("->")[0]].start_idx
                target = net.syn_post[group] - net.populations["WORD"].start_idx
                net.syn_weight[group] = (weights - weights.min(axis=1, keepdims=True))[source, target]
        self._net = net
        return net

    THETA = 4000.0
    RUSH, PUSH = 10.0, 0.1 # evidence by which all words are pushed at a time, first and then
    PACE_MS, TAU_MS = 0.25, 20_000.0
    UNSURE = 14.0          # lead below which it asks to hear a word again
    PATIENCE = 3           # how often it asks for the same word
    LIKELY = 5             # how many words come to mind before the rest are silenced

    def hear(self, sound: Optional[csr_matrix], context: Sequence[Tuple[str, ...]] = ()) -> Heard:
        """
        Which word was said, from the cells that fired (`fire`: one row, or several when the word was
        said again) and the words around it.
        """
        net = self._network()
        first = {name: net.populations[name].start_idx for name in ("SOUND", "EXPECT", "PUSH", "WORD")}
        cells = sound.indices if sound is not None else np.zeros(0, np.int32)
        around = np.array([self.contexts[c] for c in context if c in self.contexts], dtype=np.int32)
        ids = np.concatenate([cells + first["SOUND"], around + first["EXPECT"]]).astype(np.int32)
        n = len(self.words)

        def race(start: float, push: float, steps: int) -> Tuple[List[int], List[float], int, int]:
            """All words but `start` short of their threshold when the sound arrives, then `steps` pushes.
            Returns the words in the order in which they fired, when, and the pushes the first one took."""
            all_in = 3.0 + 0.002 * len(ids)
            t = np.concatenate([1.0 + 0.002 * np.arange(len(ids)), all_in + 0.0005 * np.arange(n), all_in + 1.0 + self.PACE_MS * np.arange(steps)])   # each push arrives before the next
            neurons = np.concatenate([ids, first["WORD"] + np.arange(n), np.full(steps, first["PUSH"])])
            currents = np.concatenate([np.full(len(ids), 1.85), np.full(n, self.THETA - start), np.full(steps, 1.85)])
            net.syn_weight[net.groups["PUSH->WORD"].slice] = push
            sim = net.run(
                ext_times=t.astype(np.float64), ext_neurons=neurons.astype(np.int32), ext_currents=currents.astype(np.float32),
                t_max=float(t[-1] + 1.0), max_spikes=len(ids) + steps + 2 * n + 10, backend=self.backend,
            )
            fired = (sim.spike_neurons >= first["WORD"]) & (sim.spike_neurons < first["WORD"] + n)
            order = list(sim.spike_neurons[fired] - first["WORD"])
            pushes = int((sim.spike_neurons[:int(np.argmax(fired))] == first["PUSH"]).sum()) if order else 0
            return order, list(sim.spike_times[fired]), pushes, int(sim.simultaneous_count)

        # Fast at first, to find out how strong the evidence is, then slowly from just below that
        most = float(np.ptp(self.sound[cells], axis=1).sum() + np.ptp(self.expect[around], axis=1).sum()) + 1.0
        order, _, pushes, ties = race(most, self.RUSH, int(np.ceil(most / self.RUSH)) + 1)
        if not order:
            return Heard(None, [], ties)
        gain = self.PUSH - self.THETA * self.PACE_MS / self.TAU_MS     # some of every push leaks away before the next
        order, when, _, more = race(most - max(0, pushes - 2) * self.RUSH, self.PUSH, int(5 * self.RUSH / gain))
        likely = [self.words[i] for i in order[:self.LIKELY]]
        behind = [(t - when[0]) / self.PACE_MS * gain for t in when[:self.LIKELY]]
        return Heard(likely[0] if likely else None, likely, ties + more, behind)

    def hear_running(self, wave: np.ndarray, rate: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Speech of any length, without words found in it: (when in ms, cells, drive), one row every
        10 ms with the cells of the first group that fire for the stretch of sound around that time.
        """
        cells, drive = self.groups[0].winners(cochlea(wave, rate, moments=None)[None], 1)
        return 10.0 * (np.arange(cells.shape[1]) + self.groups[0].length / 2), cells[0], drive[0]

    # -- Sentences ---------------------------------------------------------------
    @staticmethod
    def around(words: Sequence[Optional[str]], i: int) -> List[Tuple[str, ...]]:
        """What the neighbours of a word say about it."""
        framed = [START, START, *["?" if w in (None, "", STRANGE) else w for w in words], END, END]
        b2, b1, _, a1, a2 = framed[i:i + 5]
        return [("after", b1), ("before", a1), ("two after", b2), ("two before", a2)]

    @staticmethod
    def in_view(things: Sequence[str]) -> List[Tuple[str, ...]]:
        """What can be seen while somebody speaks."""
        return [("there", t) for t in dict.fromkeys(things)]

    def learn_sentences(
        self, sentences: Sequence[Sequence[Optional[str]]], recordings: Dict[str, np.ndarray], evidence: np.ndarray,
        rounds: int = 4, lr: Tuple[float, float] = (1.0, 0.1), there: Optional[Sequence[Sequence[str]]] = None,
    ) -> None:
        """
        Learn what to expect next to which words. `recordings[word]` are rows of `evidence`, by people
        not heard in `learn`, so that hearing is as unsure as it will be with strangers. `there`: the things in
        view while each sentence was said, which it learns to expect as well.
        """
        for step in np.geomspace(*lr, rounds):
            for chunk in np.array_split(self.rng.permutation(len(sentences)), max(1, len(sentences) // 16)):
                sums, right, cues = [], [], []
                for s in chunk:
                    words = sentences[s]
                    spoken = [i for i, w in enumerate(words) if w in recordings]
                    rows = [evidence[self.rng.choice(recordings[words[i]])] for i in spoken]
                    heard: List[Optional[str]] = list(words)
                    for i, row in zip(spoken, rows):
                        heard[i] = self.words[int(row.argmax())]
                    for i, row in zip(spoken, rows):
                        cues.append([self.contexts.setdefault(c, len(self.contexts)) for c in (*self.around(heard, i), *self.in_view(there[s] if there is not None else ()))])
                        sums.append(row)
                        right.append(self.index[words[i]])
                if not right:
                    continue
                if len(self.contexts) > len(self.expect):
                    more = np.zeros((max(len(self.contexts), 2 * len(self.expect)) - len(self.expect), len(self.words)), np.float32)
                    self.expect = np.concatenate([self.expect, more])
                ends = np.concatenate([[0], np.cumsum([len(c) for c in cues])])
                near = csr_matrix((np.ones(ends[-1], np.float32), np.concatenate(cues), ends), shape=(len(cues), len(self.expect)))
                change, _ = self._change(np.stack(sums) + np.asarray(near @ self.expect), np.array(right), self.MARGIN)
                used, column = np.unique(near.indices, return_inverse=True)
                small = csr_matrix((near.data, column.astype(np.int32), near.indptr), shape=(len(cues), len(used)))
                self.expect[used] += np.float32(step) * np.asarray(small.T @ change)
        self.expect = self.expect[:len(self.contexts)]
        self._net = None

    def hear_sentence(
        self, said: Sequence[object], passes: int = 3, spiking: bool = True,
        again: Optional[Callable[[int, List[str]], object]] = None, gist: Optional[Callable[[List[str]], object]] = None,
        there: Sequence[str] = (),
    ) -> List[str]:
        """
        The words of a sentence, each either typed (a string) or heard (from `fire`, see `hear`). First every
        word by itself, then again with what was made out around it.

        With `again`, it asks for words that it is unsure of, the least clear one first, and listens anew
        after each answer. `again(i, words)` gets what it made out so far and returns how word i sounded
        this time, or typed, or None for never mind. With `gist` (what a sentence comes down to) it only
        asks if another word that it may have heard would change that. `there`: the things in view.
        """
        said, seen = list(said), self.in_view(there)
        known: Dict[Tuple[int, Tuple[Tuple[str, ...], ...]], Heard] = {}

        def listen(i: int, context: Sequence[Tuple[str, ...]]) -> Heard:
            key = (i, tuple(context))
            if key not in known:       # nothing new around it, nothing new to hear
                known[key] = self.hear(said[i], context) if spiking else self._sum(said[i], context)
                if known[key].simultaneous_count:
                    raise AssertionError("simultaneous spikes while hearing")
            return known[key]

        def make_out() -> List[Optional[str]]:
            words = [w if isinstance(w, str) else listen(i, ()).word for i, w in enumerate(said)]
            for _ in range(passes - 1 if len(self.contexts) else 0):
                better = [w if isinstance(w, str) else listen(i, [*self.around(words, i), *seen]).word for i, w in enumerate(said)]
                if better == words:
                    break
                words = better
            return words

        def passed_on(words: List[str]) -> List[str]:
            return [UNHEARD if w in ("", STRANGE) else w for w in words]

        def matters(i: int, words: List[str], heard: Heard) -> bool:
            if gist is None:
                return True
            others = [w for w, behind in zip(heard.likely[1:], heard.behind[1:]) if behind < self.UNSURE]
            as_heard = gist(passed_on(words))
            return any(gist(passed_on([*words[:i], w, *words[i + 1:]])) != as_heard for w in others)

        words = [w or "" for w in make_out()]
        asked = [0] * len(said)
        while again is not None:
            heard = {i: listen(i, [*self.around(words, i), *seen]) for i, w in enumerate(said) if not isinstance(w, str) and asked[i] < self.PATIENCE}
            unsure = sorted((h.lead, i) for i, h in heard.items() if h.lead < self.UNSURE)
            i = next((i for _, i in unsure if matters(i, words, heard[i])), None)
            if i is None:
                break
            answer = again(i, passed_on(words))
            asked[i] = asked[i] + 1 if answer is not None else self.PATIENCE
            if answer is not None:
                said[i] = answer if isinstance(answer, str) else vstack([said[i], answer], format="csr")
                known = {key: h for key, h in known.items() if key[0] != i}
                words = [w or "" for w in make_out()]
        return passed_on(words)

    def _sum(self, sound: csr_matrix, context: Sequence[Tuple[str, ...]]) -> Heard:
        """What `hear` finds out, computed directly."""
        ids = [self.contexts[c] for c in context if c in self.contexts]
        total = self.evidence(sound).sum(axis=0) + self.expect[ids].sum(axis=0)
        order = np.argsort(-total)[:self.LIKELY]
        likely = [self.words[int(i)] for i in order]
        return Heard(likely[0], likely, behind=[float(total[order[0]] - total[i]) for i in order])

    # -- New words ---------------------------------------------------------------
    def remember(self, loudness: np.ndarray, words: Sequence[str]) -> None:
        """Keep some recordings of known words in mind, to tell new words from them."""
        self.remembered = self.fire(loudness)
        self.remembered_words = np.array([self.index[w] for w in words], dtype=np.int32)

    def add_word(self, word: str, loudness: np.ndarray, voices: int = 40, rounds: int = 60, lr: float = 0.02) -> None:
        """
        Teach a new word from a few recordings, each also imagined in other voices, and compare it
        with remembered recordings of known words. Only the synapses onto the new word neuron
        change, so words already known keep theirs.
        """
        x = np.asarray(loudness, dtype=np.float32)
        new = self.fire(np.concatenate([x, *(other_voice(x, self.rng) for _ in range(max(1, voices // len(x))))]))
        others = self.evidence(new).max(axis=1)
        old, own = self.remembered, np.zeros(0, np.float32)
        if old is not None:
            own = self.evidence(old)[np.arange(old.shape[0]), self.remembered_words]
        synapses = np.zeros(len(self.sound), np.float32)
        for step in np.geomspace(lr, lr / 10, rounds) / len(self.groups):
            missed = new @ synapses < others + self.MARGIN
            change = np.asarray(new.T @ missed.astype(np.float32))
            if old is not None:
                change -= np.asarray(old.T @ (old @ synapses > own - self.MARGIN).astype(np.float32))
            synapses += np.float32(step) * change
        new = synapses
        self.words += (word,)
        self.index[word] = len(self.words) - 1
        self.sound = np.concatenate([self.sound, new[:, None]], axis=1)
        self.expect = np.concatenate([self.expect, np.zeros((len(self.expect), 1), np.float32)], axis=1)
        self._net = None

    # -- Saving --------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        old = self.remembered if self.remembered is not None else csr_matrix((0, len(self.sound)), dtype=np.float32)
        np.savez_compressed(
            path, old_cells=old.indices.astype(np.int32), old_ends=old.indptr, old_words=self.remembered_words, sound=self.sound.astype(np.float16),
            expect=self.expect.astype(np.float16),
            **{f"{name}_{i}": getattr(cells, name).astype(kind) for i, cells in enumerate(self.groups) for name, kind in (("mean", np.float32), ("view", np.float32), ("prefers", np.float16))},
            meta_json=json.dumps({"seed": self.seed, "words": self.words, "groups": [(g.aspect, g.length) for g in self.groups], "contexts": [list(c) for c in self.contexts]}),
        )

    @classmethod
    def load(cls, path: str | Path, use_cpp: bool = True) -> "Ear":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        ear = cls(meta["words"], meta["seed"], n_cells=data["prefers_0"].shape[1], use_cpp=use_cpp, groups=[tuple(g) for g in meta["groups"]])
        for i, cells in enumerate(ear.groups):
            cells.mean, cells.view, cells.prefers = data[f"mean_{i}"], data[f"view_{i}"], data[f"prefers_{i}"].astype(np.float32)
        ear.sound, ear.expect = data["sound"].astype(np.float32), data["expect"].astype(np.float32)
        if len(data["old_words"]):
            cells = data["old_cells"]
            ear.remembered = csr_matrix((np.ones(len(cells), np.float32), cells, data["old_ends"]), shape=(len(data["old_words"]), len(ear.sound)))
            ear.remembered_words = data["old_words"]
        ear.contexts = {tuple(c): i for i, c in enumerate(meta["contexts"])}
        return ear
