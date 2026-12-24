"""
Which words belong together: "you kick a ball" makes sense, "you wear a ball" does not.

`Togetherness` listens to real speech. Two words that are said in one breath more often than they
would be by chance get linked, whatever stands between them. A dictionary (`WordStore`) says the same
in another way: "big" and "small" are described with some of the same words. `Conversation.judge` asks both.

What a Hebbian synapse per pair of words would hold is counted here and compared by computation,
not by spiking neurons; what the dictionary says comes from the spiking `WordStore`.
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import sparse

from neurogenesis.language.word_store import WordStore

Utterance = Sequence[str]


class Togetherness:
    WORDS = 10_000       # as many of the commonest words are linked
    FEW = 5              # words heard less often say nothing

    def __init__(self) -> None:
        self.index: Dict[str, int] = {}
        self.heard = np.zeros(0, dtype=np.int64)       # utterances with each word
        self.both = sparse.csr_matrix((0, 0), dtype=np.int32)     # utterances with both, first index below second
        self.n = 0

    def listen(self, utterances: Sequence[Utterance]) -> None:
        counts = Counter(w for u in utterances for w in set(u))
        self.index = {w: i for i, (w, k) in enumerate(counts.most_common(self.WORDS)) if k >= self.FEW}
        self.heard = np.array([counts[w] for w in self.index], dtype=np.int64)
        self.n = len(utterances)
        size = len(self.index)
        self.both = sparse.csr_matrix((size, size), dtype=np.int32)
        for start in range(0, len(utterances), 50_000):
            pairs = [p for u in utterances[start:start + 50_000] for p in combinations(sorted({self.index[w] for w in u if w in self.index}), 2)]
            if pairs:
                rows, cols = np.array(pairs, dtype=np.int32).T
                self.both = self.both + sparse.coo_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(size, size)).tocsr()

    def link(self, a: str, b: str) -> Optional[float]:
        """How much more often than by chance they are said together (0 is by chance); None if one is hardly known."""
        if a not in self.index or b not in self.index:
            return None
        i, j = sorted((self.index[a], self.index[b]))
        return math.log((self.both[i, j] + 1) / (self.heard[i] * self.heard[j] / self.n + 1))

    def together(self, utterance: Utterance) -> float:
        """The mean link between its words."""
        links = [x for a, b in combinations(sorted(set(utterance)), 2) if (x := self.link(a, b)) is not None]
        return float(np.mean(links)) if links else 0.0

    # -- Saving ----------------------------------------------------------------------
    def save(self, path: Path | str) -> None:
        np.savez_compressed(path, words=np.array(list(self.index)), heard=self.heard, n=self.n,
                            data=self.both.data, indices=self.both.indices, indptr=self.both.indptr)

    @classmethod
    def load(cls, path: Path | str) -> "Togetherness":
        data = np.load(path, allow_pickle=False)
        new = cls()
        new.index = {str(w): i for i, w in enumerate(data["words"])}
        new.heard, new.n = data["heard"], int(data["n"])
        size = len(new.index)
        new.both = sparse.csr_matrix((data["data"], data["indices"], data["indptr"]), shape=(size, size))
        return new


def described_alike(store: WordStore, utterances: Sequence[Utterance]) -> List[float]:
    """
    How much the descriptions of the words in each utterance share, in all: a word that few
    descriptions use says more. A word counts as part of its own description.
    """
    spelled = set(store.words)
    words = sorted({w for u in utterances for w in u if w in spelled})
    about = {w: {w, *described} for w, described in zip(words, store.describe(words)) if described}
    tract = store.net.groups["WORD->IDEA"].slice
    uses = Counter(store.net.syn_post[tract].tolist())
    n_described = len(set(store.net.syn_pre[tract].tolist()))
    first = store.net.populations["IDEA"].start_idx
    cell = {w: first + i for i, w in enumerate(store.words)}
    out = []
    for u in utterances:
        known = [w for w in dict.fromkeys(u) if w in about]
        out.append(sum(math.log(max(n_described, 1) / (1 + uses[cell[x]])) for a, b in combinations(known, 2) for x in about[a] & about[b]))
    return out
