"""Real English words with their forms, heard as often as people say them."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Sequence, Tuple

import numpy as np

from neurogenesis.word_forms.word_forms import Example, WordForms

DATA = Path(__file__).parent / "data" / "english_forms.tsv"      # made by collect.py

# "The apples are": what goes with many things rather than one. Kept apart from the words that are counted in tests.
AGREEMENT = ((Example("is", "many", "are"), 300_000), (Example("was", "many", "were"), 300_000))


def load_forms() -> List[Tuple[Example, int]]:
    """Every form with how often it is heard."""
    rows = (line.split("\t") for line in DATA.read_text().splitlines())
    return [(Example(base, meaning, form), int(n)) for base, meaning, form, n in rows]


def stream(forms: Sequence[Tuple[Example, int]], n: int, seed: int, at_a_time: int = 64) -> Iterator[List[Example]]:
    """`n` words drawn as often as they are said, a few at a time."""
    rng = np.random.default_rng(seed + 11)
    p = np.array([k for _, k in forms], dtype=float)
    p /= p.sum()
    for start in range(0, n, at_a_time):
        size = min(at_a_time, n - start)
        yield [forms[i][0] for i in rng.choice(len(forms), size, p=p)]


def learn_word_forms(seed: int = 0, n: int = 20_000, use_cpp: bool = True) -> WordForms:
    """A `WordForms` that has heard `n` words."""
    forms = WordForms(seed, use_cpp=use_cpp)
    for examples in stream([*load_forms(), *AGREEMENT], n, seed):
        forms.hear(examples)
    return forms
