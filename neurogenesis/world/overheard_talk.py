"""
Real talk to children, with things around it to see and feel.

The talk is what mothers, fathers and other adults said to American children, from the CHILDES
database (MacWhinney 2000), as collected in AO-CHILDES (Huebner & Willits 2021). It is not part of
this repository; its terms of use are those of TalkBank (https://talkbank.org). To get it:

    git clone --depth 1 https://github.com/UIUCLearningLanguageLab/AOCHILDES

The transcripts do not say what was in view, so the scenes are made up: around a mention of something
this world has, that thing is there, or a thing with the quality that is mentioned, along with others.
How many things there are and how often the mentioned one is missing follow the one small
recording where that was written down (`PRESENT`, `HOW_MANY`; Frank, Goodman & Tenenbaum 2009).
Words that sound the same but are used otherwise ("a rock" but "rock the baby", "come here, honey")
get no scene of their own, and so are as misleading as in real life. The listener is told none of this.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.transformer.episodes import concept_sensory_profile
from neurogenesis.world.sensory_world import CONCEPT_SPECS

DEV_FAMILIES = ("Bloom70", "Cornell", "Gleason", "Suppes")
FINAL_FAMILIES = ("Brown", "Sachs", "Soderstrom", "Post", "Bernstein")
LEFT_OUT = ("Rollins",)     # the recording with written-down scenes is from here

# In 619 utterances: the share of mentions of a thing where it was in view, and how many things there were
PRESENT = 158 / 180
HOW_MANY = np.array([251, 213, 93, 26, 21, 9, 6]) / 619
_CHILDREN = ("Target_Child", "Child", "Sister", "Brother", "Sibling", "Participant")

THINGS: Dict[str, str] = {c: c for c in CONCEPT_SPECS}
THINGS.update({c + "s": c for c in (
    "apple", "lemon", "banana", "pretzel", "watermelon", "chocolate", "rock", "flower", "pillow", "bell", "coin", "sponge",
    "orange", "feather", "fire", "soup")})
THINGS.update(
    strawberries="strawberry", peaches="peach", stone="rock", stones="rock", penny="coin", pennies="coin", toast="bread",
    cushion="pillow", log="wood", logs="wood",
)
QUALITIES: Dict[str, str] = {q: q for q in (
    "red", "yellow", "green", "blue", "brown", "white", "hot", "cold", "soft", "hard", "smooth", "rough", "sharp", "wet", "dry",
    "sweet", "sour", "salty", "bitter", "spicy", "loud", "quiet", "crunchy")}
QUALITIES.update(
    warm="hot", freezing="cold", chilly="cold", yummy="edible", delicious="edible", tasty="edible", noisy="loud", prickly="sharp",
    pointy="sharp", bumpy="rough", squishy="soft", fluffy="soft",
)
_VALUES = {c: concept_sensory_profile(CONCEPT_SPECS[c]) for c in CONCEPT_SPECS}
HAVING: Dict[str, List[str]] = {q: [c for c in CONCEPT_SPECS if _VALUES[c][q] >= 0.6] for q in set(QUALITIES.values())}
LACKING: Dict[str, List[str]] = {q: [c for c in CONCEPT_SPECS if _VALUES[c][q] <= 0.4] for q in HAVING}
_BEFORE_HONEY = frozenset("the some with of and eat like more this that on for".split())   # else it is mostly a child


class Mention(NamedTuple):
    kind: str     # "thing" or "quality"
    what: str


class Utterance(NamedTuple):
    words: Tuple[str, ...]
    mentions: Tuple[Mention, ...]    # for making and judging scenes; the listener never sees them


def _mentions(words: Sequence[str], tags: Sequence[str]) -> Tuple[Mention, ...]:
    out = []
    for i, (word, tag) in enumerate(zip(words, tags)):
        if word == "honey" and not (i and words[i - 1] in _BEFORE_HONEY):
            continue
        if word in THINGS and tag == "n":
            out.append(Mention("thing", THINGS[word]))
        elif word in QUALITIES and tag == "adj" and not (word == "hard" and words[i + 1 : i + 2] and words[i + 1] in ("to", "for", "time", "work")):
            out.append(Mention("quality", QUALITIES[word]))
    return tuple(out)


def _read(path: Path) -> List[List[Utterance]]:
    talks: Dict[str, List[Utterance]] = {}
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["speaker_role"] in _CHILDREN:
                continue
            words, tags = row["gloss"].lower().replace("_", " ").replace("+", " ").split(), row["part_of_speech"].split()
            if len(words) != len(tags):
                tags = ["?"] * len(words)
            kept = [(w, t) for w, t in zip(words, tags) if re.fullmatch(r"[a-z][a-z'\-]*", w) and w not in ("xxx", "yyy", "www")]
            if kept:
                heard, sorts = zip(*kept)
                talks.setdefault(row["transcript_id"], []).append(Utterance(heard, _mentions(heard, sorts)))
    return list(talks.values())


def moments(talk: Sequence[Utterance], around: int = 2) -> Iterator[List[Utterance]]:
    """The stretches of a talk near something this world has: mentions with `around` utterances on either side."""
    hits = [i for i, u in enumerate(talk) if u.mentions]
    k = 0
    while k < len(hits):
        start, end = max(0, hits[k] - around), hits[k] + around
        while k + 1 < len(hits) and hits[k + 1] <= end + 1 and hits[k + 1] - start < 8:
            k += 1
            end = hits[k] + around
        yield list(talk[start : end + 1])
        k += 1


def read_talk(folder: str | Path, families: Optional[Iterable[str]] = None) -> List[List[Utterance]]:
    """Moments from the AO-CHILDES clone at `folder`; by default from all families not reserved for tests."""
    paths = {p.stem: p for p in sorted(Path(folder).glob("**/original_transcripts/*.csv"))}
    if not paths:
        raise FileNotFoundError(f"no transcripts in {folder}; get them with git clone (see {__name__})")
    chosen = families if families is not None else [f for f in paths if f not in DEV_FAMILIES + FINAL_FAMILIES + LEFT_OUT]
    return [m for family in chosen for talk in _read(paths[family]) for m in moments(talk)]


def make_scene(
    moment: Sequence[Utterance], things: Sequence[str], rng: np.random.Generator,
    present: float = PRESENT, how_many: Sequence[float] = HOW_MANY, at_least: int = 1,
) -> List[str]:
    """What is around while this is said, out of `things`."""
    there: List[str] = []
    for utterance in moment:
        named = any(m.kind == "thing" for m in utterance.mentions)
        for kind, what in utterance.mentions:
            if kind == "quality" and named or rng.random() > present:
                continue     # "a red apple" is about the apple
            fitting = [c for c in ([what] if kind == "thing" else HAVING[what]) if c in things]
            if fitting and not set(fitting) & set(there):
                there.append(fitting[int(rng.integers(len(fitting)))])
    there = there[:6]
    n = max(int(rng.choice(len(how_many), p=how_many)) + 1, at_least)
    while len(there) < n:
        other = things[int(rng.integers(len(things)))]
        if other not in there:
            there.append(other)
    return [there[i] for i in rng.permutation(len(there))]
