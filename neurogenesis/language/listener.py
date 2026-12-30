"""
Raising a brain that knows how English sentences go, and letting it take the language test.

    heard = real sentences said to children (never a test sentence)
    kinds = words sorted into kinds from the company they keep   (`kinds.WordKinds`, or `word_kinds.WordKinds`)
    order = what kind of word, or which common word, to expect next (`grammar.SentenceCircuit`)

`GrammarEar` judges sentences only. `TalkerWithEar` is the talking brain of PR 14 with this ear
added: it answers as before, and can now also say which of two sentences sounds right.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, List, Optional, Sequence

from neurogenesis.language import corpus
from neurogenesis.language.grammar import SentenceCircuit, common_words
from neurogenesis.language_test.models import Model, Talker, words_of

HEARD = 100_000      # sentences whose word order a brain learns from; about 20 minutes on one core
HEARD_FOR_KINDS = 400_000   # sentences it sorts words by, these included; that takes a minute


def find_kinds(heard: Sequence[Sequence[str]], seed: int, how: str = "company", n_kinds: Optional[int] = None):
    """Word kinds, a guess for new words and the guessing circuit. The default is 48 kinds by company or 100 by usage."""
    if n_kinds is not None and n_kinds < 1:
        raise ValueError("n_kinds must be positive")
    freq = Counter(w for s in heard for w in s)
    if how == "company":     # one competitive layer over typical neighbours and word endings
        from neurogenesis.language.kinds import WordKinds, company

        vocab = [w for w, n in freq.items() if n >= 5]
        kinds = WordKinds(48 if n_kinds is None else n_kinds, seed=seed)
        kinds.learn(company(heard, vocab), {w: freq[w] ** 0.5 for w in vocab})
        return dict(kinds.kind_of), kinds.guess, kinds
    if how == "usage":       # the kinds of `word_kinds`, with guesses for words rarely heard
        from neurogenesis.language.word_kinds import WordKinds as ByUsage

        kinds = ByUsage(seed) if n_kinds is None else ByUsage(seed, n_kinds=n_kinds)
        kinds.listen(heard)
        kind_of = {w: kinds.kind(w) for w in freq}
        return {w: k for w, k in kind_of.items() if k is not None}, None, None
    raise ValueError(how)


def raise_listener(seed: int, n_heard: int = HEARD, kinds: str = "company", use: Optional[Sequence[str]] = None,
                   save: Optional[str] = None, size: float = 1.0, n_kinds: Optional[int] = None) -> SentenceCircuit:
    """
    A new brain that sorts the words it hears into kinds and then learns what to expect. With `save`, it is kept in that .npz file.
    `size` and `n_kinds`: see `SentenceCircuit` and `find_kinds`; the defaults are the circuit's usual size.
    """
    if n_heard < 1:
        raise ValueError("n_heard must be positive")
    more, _ = corpus.split_childes(seed, max(n_heard, HEARD_FOR_KINDS))
    if len(more) < n_heard:
        raise ValueError(f"requested {n_heard} sentences but only {len(more)} are available for training")
    heard = more[:n_heard]
    kind_of, guess, sorter = find_kinds(more, seed, kinds, n_kinds)
    circuit = SentenceCircuit(kind_of, common_words(more), seed, use, guess, size=size)
    circuit.listen(heard)
    if save is not None:
        circuit.save(save, sorter)
    return circuit


class GrammarEar(Model):
    """Judges how right a sentence sounds; says nothing itself."""
    name = "word_order"

    def __init__(self, circuit: SentenceCircuit):
        self.circuit = circuit

    def judge(self, sentences: Sequence[str]) -> List[float]:
        return [-float(x) for x in self.circuit.wrongness([tuple(words_of(s)) for s in sentences])]

    def choose(self, item: Any) -> Optional[int]:
        return None

    def speak(self, item: Any) -> str:
        return ""


class TalkerWithEar(Talker):
    """The talking brain of PR 14, which now also hears whether a sentence is well formed."""
    name = "pr14_word_order"

    def __init__(self, conversation: Any, circuit: SentenceCircuit):
        super().__init__(conversation)
        self.circuit = circuit

    judge = GrammarEar.judge
