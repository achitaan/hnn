"""
Everyday sentences, to learn which words go together.

What adults said to American children, from the CHILDES database (MacWhinney 2000) as collected in
AO-CHILDES (Huebner & Willits 2021). Not part of this repository; its terms of use are those of TalkBank
(https://talkbank.org). To get it:

    git clone --depth 1 https://github.com/UIUCLearningLanguageLab/AOCHILDES /tmp/neurogenesis_speech/AOCHILDES
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS

Sentence = Tuple[Optional[str], ...]      # None is a word the ear has not learned
_CHILDREN = ("Target_Child", "Child", "Sister", "Brother", "Sibling", "Participant")
_IN_FULL = {
    "can't": "can not", "cannot": "can not", "won't": "will not", "let's": "let us", "gonna": "going to", "wanna": "want to",
    "gotta": "got to", "mommy": "mother", "mom": "mother", "daddy": "father", "dad": "father",
}
_SHORT = {"re": "are", "ll": "will", "ve": "have", "m": "am", "d": "would"}
_THING, _QUALITY = "{n}", "{q}"


def _in_full(word: str) -> List[str]:
    """The conversation lessons have no short forms ("it's")."""
    word = re.sub(r"n't$", " not", _IN_FULL.get(word, word))
    word = re.sub(r"'(re|ll|ve|m|d)$", lambda m: " " + _SHORT[m[1]], word)
    return re.sub(r"^(what|that|it|he|she|there|here|where|who|how)'s$", r"\1 is", word).split()


def read_everyday(folder: str | Path, known: Collection[str]) -> Tuple[List[Sentence], List[Sentence]]:
    """
    (sentences as they were said, sentences with a gap where a thing or a quality was named), each
    once, of 3 to 14 words of which most are known.
    """
    paths = sorted(Path(folder).glob("**/original_transcripts/*.csv"))
    if not paths:
        raise FileNotFoundError(f"no transcripts in {folder}; get them with git clone (see {__name__})")
    known = set(known)
    said: Dict[Sentence, None] = {}
    gaps: Dict[Sentence, None] = {}

    def keep(words: List[str], end: str, into: Dict[Sentence, None]) -> None:
        clear = [w in known or len(w) < 3 or w in (_THING, _QUALITY) for w in words]
        if 3 <= len(words) <= 14 and sum(clear) >= 0.7 * len(words) and all(re.fullmatch(r"[a-z']+|\{[nq]\}", w) for w in words):
            into[(*(w if c else None for w, c in zip(words, clear)), end)] = None

    for path in paths:
        with open(path, newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                words, tags = row["gloss"].lower().replace("_", " ").replace("+", " ").split(), row["part_of_speech"].split()
                if row["speaker_role"] in _CHILDREN or {"xxx", "yyy", "www"} & set(words):
                    continue
                end = "?" if row["type"].startswith(("question", "inter")) else "."
                plain = [x for w in words for x in _in_full(w)]
                if sum(w in known for w in plain) >= 2:
                    keep(plain, end, said)
                if len(words) != len(tags):
                    continue
                before = ["", *tags]
                retold: List[str] = []
                for w, tag, last in zip(words, tags, before):
                    if tag == "n" and last.startswith(("det", "adj", "pro:poss")) and not w.endswith("s"):
                        retold.append(_THING)
                    elif tag == "adj" and (w not in known or w in ATTRIBUTE_WORDS):
                        retold.append(_QUALITY)
                    else:
                        retold += _in_full(w)
                if _THING in retold or _QUALITY in retold:
                    keep(retold, end, gaps)
    return list(said), list(gaps)


def retell(gaps: Sequence[Sentence], rng: np.random.Generator) -> List[Sentence]:
    """The same sentences about things and qualities that this brain knows."""
    fill = {_THING: CORE_CONCEPTS, _QUALITY: ATTRIBUTE_WORDS}
    return [tuple(str(rng.choice(fill[w])) if w in fill else w for w in s) for s in gaps]
