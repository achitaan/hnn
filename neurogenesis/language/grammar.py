"""
Word order, learned by listening to real sentences.

While a sentence is heard, cue neurons stand for what has been said so far: the last three
words (each as itself if it is a very common word, and as its kind), runs of two and three of
them, and what was said earlier in the sentence, which a slower memory still holds without its
order. They reach a neuron for every thing that may come next: each of the commonest words, and
each kind of word (`expecting.Expecting`). Before every word the circuit expects, then hears the
word, and learns from how wrong it was. Nobody tells it what a noun, a phrase or a clause is,
and it never hears a wrong sentence.

How wrong a sentence sounds is its surprise, summed over its words. Of two sentences, the one
that sounds less wrong is taken to be the grammatical one.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.language.expecting import Expecting

START = "<s>"
Sentence = Sequence[str]


class SentenceCircuit:
    LR = (0.2, 0.02)     # from the first sentence to the last
    BATCH = 100          # words expected before they are replayed
    FAMILIAR = 400       # words common enough to be cues as themselves
    OWN = 150            # words common enough to be expected as themselves
    USE = ("W1", "K1", "K2", "K3", "K21", "K321", "X2", "X3", "X21", "X321", "M", "MX")

    def __init__(self, kind_of: Dict[str, int], common: Sequence[str], seed: int, use: Optional[Sequence[str]] = None,
                 guess: Optional[Callable[[Sequence[str]], Dict[str, int]]] = None, size: float = 1.0):
        """
        `kind_of`: the kind of each known word. `common`: words from the most to the least often heard.
        `guess`: what kind words never heard before seem to be; without it they are passed over.
        `size`: target capacity relative to the default. Cue slots and common-word limits grow by its
        square root. The actual synapse count also depends on the vocabulary and number of kinds.
        """
        if not math.isfinite(size) or size <= 0:
            raise ValueError("size must be finite and positive")
        grow = math.sqrt(size)
        room = round(Expecting.ROOM * grow)
        if not room:
            raise ValueError("size must leave room for at least one cue")
        self.kind_of = dict(kind_of)
        self.guess = guess
        self.familiar = frozenset(common[: round(self.FAMILIAR * grow)])
        self.own = frozenset(common[: round(self.OWN * grow)])
        self.use = tuple(use if use is not None else self.USE)
        if size == 1.0:
            self.expecting = Expecting(seed=seed)
        else:   # made as large as it will need at once: growing by doubling leaves synapses unused, which still cost time
            n_kinds = len(set(self.kind_of.values()))
            self.expecting = Expecting(seed=seed, n_cues=room, n_next=len(self.own) + n_kinds + 16, room=room)

    # -- What has been said so far, and what may come ------------------------------
    def cues(self, sentence: Sentence, i: int) -> List[Hashable]:
        """The cues present just before word `i` of the sentence."""
        k = [self.kind_of.get(w) for w in sentence[:i]]
        x = [w if w in self.familiar else kk for w, kk in zip(sentence[:i], k)]   # a familiar word is itself, another only its kind
        k1, k2, k3 = ([START, START, START] + k)[-1:-4:-1]
        x1, x2, x3 = ([START, START, START] + x)[-1:-4:-1]
        every = {
            "W1": [("W1", sentence[i - 1] if i else START)],
            "K1": [("K1", k1)], "K2": [("K2", k2)], "K3": [("K3", k3)],
            "K21": [("K21", k2, k1)], "K321": [("K321", k3, k2, k1)],
            "X2": [("X2", x2)], "X3": [("X3", x3)],
            "X21": [("X21", x2, x1)], "X321": [("X321", x3, x2, x1)],
            "M": [("M", m) for m in sorted({m for m in k[:-3] if m is not None})],
            "MX": [("MX", m) for m in sorted({str(m) for m in x[:-3] if m is not None})],
        }
        return [c for name in self.use for c in every[name] if None not in c]

    def thing(self, word: str) -> Optional[Hashable]:
        """What a word counts as when it is expected: itself if very common, else its kind; None if its kind is unknown."""
        if word in self.own:
            return word
        kind = self.kind_of.get(word)
        return None if kind is None else ("kind", kind)

    def _batches(self, sentences: Sequence[Sentence], batch: int):
        """Build only the next batch of cues. Batches may cross sentence boundaries."""
        if batch < 1:
            raise ValueError("batch must be positive")
        items, came, where = [], [], []
        for n, s in enumerate(sentences):
            for i, w in enumerate(s):
                thing = self.thing(w)
                if thing is not None:
                    items.append(self.cues(s, i))
                    came.append(thing)
                    where.append(n)
                    if len(items) == batch:
                        yield items, came, where
                        items, came, where = [], [], []
        if items:
            yield items, came, where

    # -- Listening ---------------------------------------------------------------
    def listen(self, sentences: Iterable[Sentence], progress: Optional[Callable[[int, int, float], None]] = None) -> float:
        """Hear the sentences once, in order. Returns the mean surprise per word over the last tenth."""
        # Count eligible words first to preserve the learning rate at every replay.
        if not isinstance(sentences, Sequence):
            sentences = list(sentences)
        count = sum(self.thing(w) is not None for s in sentences for w in s)
        starts = range(0, count, self.BATCH)
        surprises = []
        batches = self._batches(sentences, self.BATCH)
        for start, lr, (items, came, _) in zip(starts, np.geomspace(*self.LR, len(starts)), batches):
            surprises.append(self.expecting.learn(items, came, float(lr)))
            if progress and len(surprises) % 200 == 0:
                progress(start, count, float(np.mean(surprises[-200:])))
        return float(np.mean(surprises[-max(1, len(surprises) // 10):]))

    # -- Judging -------------------------------------------------------------------
    def _guess_words(self, sentences: Sequence[Sentence]) -> None:
        if self.guess is not None:
            new = sorted({w for s in sentences for w in s if w not in self.kind_of and w not in self.own})
            self.kind_of.update(self.guess(new) if new else {})

    def wrongness(self, sentences: Sequence[Sentence], batch: int = 400) -> np.ndarray:
        """How wrong each sentence sounds: the surprise at each of its words, summed."""
        self._guess_words(sentences)
        out = np.zeros(len(sentences))
        for items, came, where in self._batches(sentences, batch):
            np.add.at(out, where, self.expecting.surprise(items, came))
        return out

    def word_by_word(self, sentence: Sentence) -> List[Tuple[str, Optional[float]]]:
        """Each word with the surprise at it; None for a word whose kind is unknown."""
        self._guess_words([sentence])
        surprises = (n for items, came, _ in self._batches([sentence], max(1, len(sentence)))
                     for n in self.expecting.surprise(items, came))
        return [(w, float(next(surprises)) if self.thing(w) is not None else None) for w in sentence]

    def prefers(self, pairs: Sequence[Tuple[Sentence, Sentence]]) -> np.ndarray:
        """For (grammatical, ungrammatical) pairs: 1 where the first sounds less wrong, 0.5 where they sound alike, else 0."""
        w = self.wrongness([s for pair in pairs for s in pair])
        good, bad = w[0::2], w[1::2]
        return np.where(good < bad, 1.0, np.where(good == bad, 0.5, 0.0))


    # -- Saving ----------------------------------------------------------------------
    def save(self, path: "str | Path", kinds: Optional[object] = None) -> None:
        """
        Keep the circuit in one .npz file. `kinds` is the `kinds.WordKinds` whose `guess` it uses for
        words never heard, found by itself if the circuit was given just that.
        """
        kinds = kinds or getattr(self.guess, "__self__", None)
        meta = {
            "kind_of": self.kind_of, "familiar": sorted(self.familiar), "own": sorted(self.own), "use": list(self.use),
            "expecting": self.expecting.state(), "kinds": kinds.state() if kinds is not None else None,
        }
        arrays = {"synapses": self.expecting.net.syn_weight}
        if kinds is not None:
            arrays["kinds_synapses"] = kinds.sorter.net.syn_weight
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)

    @classmethod
    def load(cls, path: "str | Path", use_cpp: bool = True) -> "SentenceCircuit":
        with np.load(path) as f:
            meta = json.loads(str(f["meta"]))
            synapses = f["synapses"]
            kinds_synapses = f["kinds_synapses"] if "kinds_synapses" in f else None
        guess = None
        if meta["kinds"] is not None:
            from neurogenesis.language.kinds import WordKinds

            kinds = WordKinds.restore(meta["kinds"], kinds_synapses, use_cpp=use_cpp)
            kinds.kind_of = dict(meta["kind_of"])
            guess = kinds.guess
        out = cls(meta["kind_of"], [], seed=int(meta["expecting"]["seed"]), use=meta["use"], guess=guess)
        out.familiar, out.own = frozenset(meta["familiar"]), frozenset(meta["own"])
        out.expecting = Expecting.restore(meta["expecting"], synapses, use_cpp)
        return out


def common_words(sentences: Sequence[Sentence]) -> List[str]:
    return [w for w, _ in Counter(w for s in sentences for w in s).most_common()]
