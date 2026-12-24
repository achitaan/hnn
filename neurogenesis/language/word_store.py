"""
A spiking store for thousands of real words: how each is spelled and which other words describe it.

A word has two neurons of its own: `WORD` fires when the word is heard, `IDEA` when it comes to mind.
What keeps the store small is that nothing is linked in advance. A new word sprouts synapses only
from the letter pairs it is heard with, and to and from the ideas it is described with, about 30 in
all, however many words there are. With every pair linked, synapses would grow with the square of
the vocabulary.

Each neuron shares a fixed amount of input among its synapses (each gets 1/sqrt(n) of it), and how
strongly a volley arrives is divided by sqrt(size of the volley). A word therefore gets its full
input only from exactly its own letters or description, not from a longer one that contains it, and
the best partial match otherwise gets the most.

Letters stand in for speech sounds. Learning is local: neurons fire in order, and synapses between
them strengthen (STDP).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork

_LETTERS = "#abcdefghijklmnopqrstuvwxyz"   # "#" is the silence around a word
_IDX = {c: i for i, c in enumerate(_LETTERS)}
N_PAIRS = 2 * len(_LETTERS) ** 2
WORDS_FILE = Path(__file__).with_name("words.json.gz")

Description = Tuple[str, Sequence[str]]


def real_words() -> List[Tuple[str, List[str]]]:
    """Common English words, the most frequent first, each with the content words of its description."""
    with gzip.open(WORDS_FILE, "rt") as f:
        return [(w, d.split()) for w, d in json.load(f)["words"]]


def letter_pairs(word: str) -> np.ndarray:
    """Which letters follow each other in the word, directly and with one letter between them."""
    framed = [_IDX[c] for c in f"#{word}#"]
    n = len(_LETTERS)
    near = {a * n + b for a, b in zip(framed, framed[1:])}
    far = {n * n + a * n + b for a, b in zip(framed, framed[2:])}
    return np.array(sorted(near | far), dtype=np.int32)


class WordStore:
    GAP_MS = 1000.0        # between words, long enough for everything to calm down
    LESSON_GAP_MS = 300.0
    LR = 0.9
    REPEATS = 3            # how often a word is said when it is taught
    CERTAIN = 1.0 / 0.985  # drive at which only a complete match makes a word fire
    LISTEN_HARDER = 1.025  # factor by which the drive is raised when nothing fires
    LEAST_MATCH = 0.5      # share of a full match below which nothing is recognised

    def __init__(self, seed: int = 0, n_words: int = 1024, use_cpp: bool = True):
        self.seed = seed
        self.backend = "cpp" if use_cpp else "python"
        self.rng = np.random.default_rng(seed)
        self.words: List[str] = []           # what each word neuron stands for, only for reporting
        self.size = n_words
        self.net = self._build(n_words)

    def _build(self, n: int) -> EventDrivenSpikingNetwork:
        net = EventDrivenSpikingNetwork(seed=self.seed)
        cell = dict(tau_theta=20.0, tau_ref=3.0, theta_base=1.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("LETTERS", "WORDS", N_PAIRS, is_input=True, tau_m=12.0, **cell)
        net.add_population("WORD", "WORDS", n, tau_m=100.0, **cell)
        net.add_population("IDEA", "WORDS", n, tau_m=20.0, **cell)
        none = dict(connectivity=0.0, w_min=0.0, delay_range=(1.0, 1.25))
        net.add_projection("LETTERS->WORD", "LETTERS", "WORD", w_max=1.0, **none)
        net.add_projection("WORD->IDEA", "WORD", "IDEA", w_max=1.5, **none)
        net.add_projection("IDEA->WORD", "IDEA", "WORD", w_max=1.0, **none)
        net.compile()
        return net

    def _first(self, population: str) -> int:
        return self.net.populations[population].start_idx

    def _run(self, volleys: Sequence[Tuple[float, np.ndarray, float]], t_max: float, **kw):
        """`volleys`: (time, neurons, current) each."""
        t = np.concatenate([t0 + 0.003 * np.arange(len(ids)) for t0, ids, _ in volleys])
        neurons = np.concatenate([ids for _, ids, _ in volleys]).astype(np.int32)
        currents = np.concatenate([np.full(len(ids), c, dtype=np.float32) for _, ids, c in volleys])
        order = np.argsort(t, kind="stable")
        sim = self.net.run(t[order], neurons[order], currents[order], t_max=t_max, max_spikes=200000, backend=self.backend, **kw)
        if sim.simultaneous_count:
            raise AssertionError("simultaneous spikes in the word store")
        return sim

    # -- Finding words -------------------------------------------------------
    def _evoke(self, volleys: Sequence[np.ndarray], tract: str, certain_only: bool) -> List[Optional[int]]:
        """
        For each volley the word it evokes: the first to fire. When none fires, the same volley is
        tried again with a stronger drive, until one does or the match would be too poor.
        """
        out: List[Optional[int]] = [None] * len(volleys)
        by_size: Dict[int, List[int]] = {}
        for i, ids in enumerate(volleys):
            if len(ids):
                by_size.setdefault(len(ids), []).append(i)
        word0 = self._first("WORD")
        for size, waiting in by_size.items():
            drive = self.CERTAIN
            while waiting:
                sim = self._run(
                    [(k * self.GAP_MS + 1.0, volleys[i], 1.85) for k, i in enumerate(waiting)], len(waiting) * self.GAP_MS,
                    group_tx_gain={g: (drive / np.sqrt(size) if g == tract else 0.0) for g in self.net.group_order},
                )
                fired = (sim.spike_neurons >= word0) & (sim.spike_neurons < word0 + self.size)
                for t, nid in zip(sim.spike_times[fired], sim.spike_neurons[fired]):
                    i = waiting[int(t // self.GAP_MS)]
                    if out[i] is None:
                        out[i] = int(nid) - word0
                waiting = [i for i in waiting if out[i] is None]
                drive *= self.LISTEN_HARDER
                if certain_only or drive > 1.0 / self.LEAST_MATCH:
                    break
        return out

    def _hear(self, words: Sequence[str], certain_only: bool) -> List[Optional[int]]:
        first = self._first("LETTERS")
        return self._evoke([first + letter_pairs(w) for w in words], "LETTERS->WORD", certain_only)

    def hear(self, words: Sequence[str], certain_only: bool = True) -> List[Optional[str]]:
        """
        The known word that each heard one is, or None for a word that is new. With
        `certain_only=False` the most similar known word, for words that are misheard or misspelled.
        """
        return [None if i is None else self.words[i] for i in self._hear(words, certain_only)]

    def describe(self, words: Sequence[str]) -> List[Set[str]]:
        """The words that come to mind for each heard one; none for a word that is new."""
        cells = self._hear(words, certain_only=True)
        out: List[Set[str]] = [set() for _ in words]
        known = [i for i, c in enumerate(cells) if c is not None]
        if known:
            word0, idea0 = self._first("WORD"), self._first("IDEA")
            sim = self._run(
                [(k * self.GAP_MS + 1.0, np.array([word0 + cells[i]]), 1.85) for k, i in enumerate(known)], len(known) * self.GAP_MS,
                group_tx_gain={"LETTERS->WORD": 0.0, "IDEA->WORD": 0.0},
            )
            for t, nid in zip(sim.spike_times, sim.spike_neurons):
                if nid >= idea0:
                    out[known[int(t // self.GAP_MS)]].add(self.words[int(nid) - idea0])
        return out

    def name(self, descriptions: Sequence[Sequence[str]]) -> List[Optional[str]]:
        """The word that each description fits best, also when it is incomplete."""
        heard = self._hear([w for d in descriptions for w in d], certain_only=True)
        idea0 = self._first("IDEA")
        volleys, at = [], 0
        for d in descriptions:
            cells = {c for c in heard[at:at + len(d)] if c is not None}
            volleys.append(np.array(sorted(idea0 + c for c in cells), dtype=np.int32))
            at += len(d)
        return [None if i is None else self.words[i] for i in self._evoke(volleys, "IDEA->WORD", certain_only=False)]

    # -- Learning --------------------------------------------------------------
    def _sprout(self, tract: str, pre: np.ndarray, post: np.ndarray, limit: np.ndarray) -> None:
        self.net.sprout(tract, pre, post, 0.05 * limit, self.rng.uniform(1.0, 1.25, len(pre)), w_max=limit)

    def _new_cells(self, words: Sequence[str]) -> Dict[str, int]:
        """The neuron of each word; a word that is not recognised gets a new one."""
        words = list(dict.fromkeys(words))
        cells = dict(zip(words, self._hear(words, certain_only=True)))
        new = [w for w in words if cells[w] is None]
        for w in new:
            cells[w] = len(self.words)
            self.words.append(w)
        if len(self.words) > self.size:
            self.size = max(len(self.words), int(1.5 * self.size))
            grown = self._build(self.size)
            grown.inherit(self.net)
            self.net = grown
        if new:
            pairs = [letter_pairs(w) for w in new]
            sizes = np.array([len(p) for p in pairs])
            self._sprout(
                "LETTERS->WORD", self._first("LETTERS") + np.concatenate(pairs),
                self._first("WORD") + np.repeat([cells[w] for w in new], sizes), np.repeat(1.0 / np.sqrt(sizes), sizes),
            )
            letters, word = self._first("LETTERS"), self._first("WORD")
            self._practise([[(1.0, letters + p, 1.85), (4.0, np.array([word + cells[w]]), 3.0)] for w, p in zip(new, pairs)], ("LETTERS->WORD",))
        return cells

    def _practise(self, lessons: Sequence[Sequence[Tuple[float, np.ndarray, float]]], tracts: Sequence[str]) -> None:
        """Fire the neurons of each lesson in the order given, and let the synapses of `tracts` learn."""
        for _ in range(self.REPEATS):
            self._run(
                [(k * self.LESSON_GAP_MS + t, ids, c) for k, volleys in enumerate(lessons) for t, ids, c in volleys],
                len(lessons) * self.LESSON_GAP_MS, enable_learning=True, group_lr={g: self.LR for g in tracts},
                group_tx_gain={g: 0.0 for g in self.net.group_order}, a_plus=1.0, a_minus=0.0, ltd_inactive=0.0,
            )

    def learn(self, lessons: Sequence[Description]) -> None:
        """
        Be told what words mean, such as ("lemon", ["yellow", "citrus", "fruit"]). Words in a
        description that were never heard get a neuron too, without a meaning of their own yet. A
        word that is described again keeps what it was described with before.
        """
        together: Dict[str, List[str]] = {}
        for word, described in lessons:
            together.setdefault(word, []).extend(d for d in described if d != word)
        cells = self._new_cells([w for word, described in together.items() for w in (word, *described)])

        net = self.net
        word0, idea0 = self._first("WORD"), self._first("IDEA")
        back = net.groups["IDEA->WORD"].slice
        told_pre, told_post = net.syn_pre[back].copy(), net.syn_post[back].copy()
        pairs: List[Tuple[int, int]] = []
        limits: List[float] = []
        taught = []
        for word, described in together.items():
            cell = cells[word]
            mine = told_post == word0 + cell
            had = set((told_pre[mine] - idea0).tolist())
            new = sorted({cells[d] for d in described} - had)
            if not new:
                continue
            share = 1.0 / np.sqrt(len(had) + len(new))
            if had:   # its synapses share the same total input with the new ones
                at = back.start + np.nonzero(mine)[0]
                net.syn_weight[at] *= share * np.sqrt(len(had))
                net.syn_w_max[at] = share
            pairs += [(cell, d) for d in new]
            limits += [share] * len(new)
            taught.append((cell, np.array(new)))
        if not pairs:
            return
        word, idea = np.array(pairs).T
        self._sprout("WORD->IDEA", word0 + word, idea0 + idea, np.full(len(word), 1.5))
        self._sprout("IDEA->WORD", idea0 + idea, word0 + word, np.array(limits))
        self._practise([[(1.0, np.array([word0 + c]), 3.0), (4.0, idea0 + d, 3.0)] for c, d in taught], ("WORD->IDEA",))
        self._practise([[(1.0, idea0 + d, 3.0), (4.0, np.array([word0 + c]), 3.0)] for c, d in taught], ("IDEA->WORD",))

    # -- Size and saving -------------------------------------------------------
    @property
    def n_neurons(self) -> int:
        """Neurons in use: letter pairs, and two for every word."""
        return N_PAIRS + 2 * len(self.words)

    @property
    def n_synapses(self) -> int:
        return self.net.n_synapses

    def save(self, path: Path | str) -> None:
        np.savez_compressed(path, meta=json.dumps({"seed": self.seed, "size": self.size, "words": self.words}), **self.net.synapse_state())

    @classmethod
    def load(cls, path: Path | str, use_cpp: bool = True) -> "WordStore":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            store = cls(seed=meta["seed"], n_words=meta["size"], use_cpp=use_cpp)
            store.words = meta["words"]
            store.net.restore_synapses({k: data[k] for k in data.files if k != "meta"})
        return store


def taught_store(path: Path | str, n: int = 10000) -> WordStore:
    """The store kept at `path`; if there is none, a new one taught the `n` most frequent words (about a minute)."""
    path = Path(path)
    if not path.exists():
        lexicon, store = real_words()[:n], WordStore()
        for i in range(0, len(lexicon), 200):
            store.learn(lexicon[i:i + 200])
        path.parent.mkdir(parents=True, exist_ok=True)
        store.save(path)
    return WordStore.load(path)
