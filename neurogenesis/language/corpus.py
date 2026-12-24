"""
Real sentences for the sentence circuit to hear.

AO-CHILDES: about 890,000 utterances that American parents said to their children (CHILDES,
prepared for BabyBERTa by Huebner et al. 2021), kept whole ("don't" is one word), each with its
full stop or question mark.

Some of what parents say also turns up in Zorro, the published grammar pairs that `language_test`
draws on ("what is this ?"). Zorro is fetched here for one purpose only: every sentence of it,
right or wrong, is left out of what the brain hears. Nothing is ever learned from it.

Both are downloaded once into `~/.cache/neurogenesis` (or `$NEUROGENESIS_CACHE`), where the
language test keeps the same speech.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import List, Tuple

import numpy as np

CHILDES_URL = "https://raw.githubusercontent.com/phueb/BabyBERTa/050688b914afd998d44e5101dbecf9e2d0ff7acc/data/corpora/aochildes.txt"
ZORRO_URL = "https://raw.githubusercontent.com/phueb/Zorro/687ba433e91a3815e8204a8fc0cf0577303b1660/sentences/babyberta/{}.txt"

PARADIGMS = (
    "agreement_determiner_noun-across_1_adjective",
    "agreement_determiner_noun-between_neighbors",
    "agreement_subject_verb-across_prepositional_phrase",
    "agreement_subject_verb-across_relative_clause",
    "agreement_subject_verb-in_question_with_aux",
    "agreement_subject_verb-in_simple_question",
    "anaphor_agreement-pronoun_gender",
    "argument_structure-dropped_argument",
    "argument_structure-swapped_arguments",
    "argument_structure-transitive",
    "binding-principle_a",
    "case-subjective_pronoun",
    "ellipsis-n_bar",
    "filler-gap-wh_question_object",
    "filler-gap-wh_question_subject",
    "irregular-verb",
    "island-effects-adjunct_island",
    "island-effects-coordinate_structure_constraint",
    "local_attractor-in_question_with_aux",
    "npi_licensing-matrix_question",
    "npi_licensing-only_npi_licensor",
    "quantifiers-existential_there",
    "quantifiers-superlative",
)

Sentence = Tuple[str, ...]
Pair = Tuple[Sentence, Sentence]   # (grammatical, ungrammatical)


def data_dir() -> Path:
    d = Path(os.environ.get("NEUROGENESIS_CACHE", Path.home() / ".cache" / "neurogenesis"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fetch(url: str, name: str) -> Path:
    path = data_dir() / name
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.part")     # several brains may fetch at once
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def words(line: str) -> Sentence:
    return tuple(line.lower().split())


def zorro(paradigm: str) -> List[Pair]:
    """Zorro's pairs for one paradigm (right, wrong). Its files list the wrong sentence first. Only for leaving them out."""
    lines = [l for l in _fetch(ZORRO_URL.format(paradigm), f"zorro-{paradigm}.txt").read_text().splitlines() if l.strip()]
    return [(words(good), words(bad)) for bad, good in zip(lines[0::2], lines[1::2])]


def childes(min_words: int = 2, max_words: int = 14) -> List[Sentence]:
    """Every child-directed utterance (with its full stop or question mark), minus all that Zorro contains."""
    held_out = {s for p in PARADIGMS for pair in zorro(p) for s in pair}
    out = []
    for line in _fetch(CHILDES_URL, "aochildes.txt").read_text().splitlines():
        s = words(line)
        if min_words <= len(s) <= max_words and s not in held_out:
            out.append(s)
    return out


def split_childes(seed: int, n_heard: int, n_test: int = 2000) -> Tuple[List[Sentence], List[Sentence]]:
    """
    What one brain hears, and real sentences it never hears (for the word-order test). The last
    tenth of the corpus is kept for testing, so no brain ever hears those sentences; each seed hears
    its own sample of the rest.
    """
    every = childes()
    cut = int(0.9 * len(every))
    heard_pool, unheard_pool = every[:cut], every[cut:]
    heard_set = set(heard_pool)
    rng = np.random.default_rng(seed)
    heard = [heard_pool[i] for i in rng.choice(len(heard_pool), size=min(n_heard, len(heard_pool)), replace=False)]
    fresh = [s for s in dict.fromkeys(unheard_pool) if s not in heard_set and 4 <= len(s) <= 10 and len(set(s[:-1])) > 1]
    test = [fresh[i] for i in np.random.default_rng(1000 + seed).choice(len(fresh), size=min(n_test, len(fresh)), replace=False)]
    return heard, test


def swapped(sentence: Sentence, rng: np.random.Generator) -> Sentence:
    """The same words with two neighbours swapped (never the final mark), different from the original."""
    body = list(sentence[:-1])
    options = [i for i in range(len(body) - 1) if body[i] != body[i + 1]]
    i = options[int(rng.integers(len(options)))]
    body[i], body[i + 1] = body[i + 1], body[i]
    return tuple(body) + sentence[-1:]
