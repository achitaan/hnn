"""
Lessons for learning what the words of a question do, from pointing alone.

A caregiver says a whole sentence ("i touch the one next to the hot one") about objects in
view and points at the object that is meant. Nobody says which word matters or what any
word means. The same generator, restricted to object pairs that never occur in training,
makes the test questions.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.transformer.episodes import (
    _CONTRAST_SPECS,
    ACTION_MODES,
    COMPARATIVE_CUES,
    ReasoningEpisode,
    concept_sensory_profile,
)
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CONCEPT_SPECS, CORE_CONCEPTS

# What a word can turn out to mean: a quality, a place in the order of mention, a step from
# the object found so far to another one, "not" for the quality that follows, or an act.
POSITIONS: Tuple[str, ...] = ("pos_0", "pos_1", "pos_2", "pos_last")
RELATIONS: Tuple[str, ...] = ("rel_other", "rel_adjacent", "rel_left", "rel_right")
NOT = "not"
MEANINGS: Tuple[str, ...] = (*ATTRIBUTE_WORDS, *POSITIONS, *RELATIONS, NOT, *ACTION_MODES)

FIRST_KINDS: Tuple[str, ...] = ("quality", "position")
FIRST_KINDS_MIX: Tuple[str, ...] = ("quality",) * 5 + ("position",)
ALL_KINDS: Tuple[str, ...] = (*FIRST_KINDS, "two_qualities", "not", "quality_not", "relation", "other")

_WORDS_FOR: Dict[str, List[str]] = defaultdict(list)
for _word, (_attr, _, _) in COMPARATIVE_CUES.items():
    _WORDS_FOR[_attr].append(_word)
_GAP = {attr: gap for _, attr, _, gap in _CONTRAST_SPECS}
_ACT_WORDS = {
    "taste_bite": "bite eat taste chew drink sip lick smell",
    "touch_feel": "touch feel hold grab poke press squeeze",
    "look_see": "look_at inspect observe describe",
    "listen_hear": "listen_to hear tap drop hit knock ring",
}


def _sayings(templates: Sequence[str]) -> List[Tuple[str, str]]:
    return [
        (t.format(verb.replace("_", " ")), mode)
        for mode, verbs in _ACT_WORDS.items() for verb in verbs.split() for t in templates
    ]


# The same little words turn up with different acts, so only the act word itself tells them apart.
_SAYINGS: Tuple[Tuple[str, str], ...] = (
    *_sayings(("i {} {{}}", "i want to {} {{}}")),
    *((f"she {v} {{}}", m) for v, m in (
        ("bites", "taste_bite"), ("eats", "taste_bite"), ("touches", "touch_feel"))),
    *((t.format(v), m) for t in ("how does {{}} {}", "tell me how {{}} {}s") for v, m in (
        ("taste", "taste_bite"), ("feel", "touch_feel"), ("sound", "listen_hear"))),
    *((t, "safety_check") for t in (
        "is {} safe", "i want to know if {} is safe", "is {} a danger", "should i avoid {}", "avoid {}",
        "warn me about {}", "i want a warning about {}", "tell me if {} is safe")),
)
# Never used in lessons.
_NEW_SAYINGS: Tuple[Tuple[str, str], ...] = (
    *_sayings(("let me {} {{}}", "can you {} {{}}", "please {} {{}}", "now we {} {{}}")),
    *((t, "safety_check") for t in ("do you think {} is safe", "please avoid {}", "could {} be a danger")),
)
_RELATION_PHRASES = (
    ("next to", "rel_adjacent"), ("beside", "rel_adjacent"), ("near", "rel_adjacent"),
    ("adjacent to", "rel_adjacent"), ("left of", "rel_left"), ("before", "rel_left"),
    ("right of", "rel_right"), ("after", "rel_right"),
)


@dataclass(frozen=True)
class WordLesson:
    kind: str
    question: str
    scene: Tuple[str, ...]
    target_slot: int
    action: str  # what the speaker is seen doing
    previous_slot: Optional[int] = None  # object talked about just before ("... now the other one")

    @property
    def prompt(self) -> str:
        return f"i see a {' , a '.join(self.scene)} . {self.question} ."


def related_slots(relation: str, anchor: int, n_slots: int) -> List[int]:
    if relation == "rel_other":
        return [s for s in range(n_slots) if s != anchor]
    steps = {
        "rel_adjacent": (-1, 1), "rel_left": (-1,), "rel_right": (1,),
        "two_left": (-2,), "two_right": (2,),   # for invented words, not among the brain's MEANINGS
    }[relation]
    return [anchor + d for d in steps if 0 <= anchor + d < n_slots]


def training_pairs(train_episodes: Sequence[ReasoningEpisode]) -> Set[FrozenSet[str]]:
    return {frozenset(p) for ep in train_episodes for p in itertools.combinations(ep.scene_entities, 2)}


def build_word_lessons(
    train_episodes: Sequence[ReasoningEpisode],
    n: int,
    seed: int,
    kinds: Sequence[str] = ALL_KINDS,
    held_out: bool = False,
    concepts: Sequence[str] = CORE_CONCEPTS,
    new_phrasing: bool = False,
    relation_phrases: Sequence[Tuple[str, str]] = _RELATION_PHRASES,
) -> List[WordLesson]:
    """
    `n` lessons, cycling through `kinds`. By default every pair in a scene also occurs in
    `train_episodes`; with `held_out`, the meant object never occurs there with any other
    object in the scene. `new_phrasing` wraps the same kinds of question in sentences that
    lessons never use. `relation_phrases` replaces the ways to say "next to".
    """
    seen = training_pairs(train_episodes)
    values = {c: concept_sensory_profile(CONCEPT_SPECS[c]) for c in concepts}
    words = sorted(COMPARATIVE_CUES)
    rng = np.random.default_rng(seed + (57_000 if held_out else 43_000))

    def pick(options):
        return options[int(rng.integers(len(options)))]

    def beats(attr: str, a: str, b: str) -> bool:
        return values[a][attr] >= 0.55 and values[a][attr] - values[b][attr] >= _GAP.get(attr, 0.4)

    def quality_of(scene: Sequence[str], slot: int) -> List[str]:
        """Qualities that single out one object."""
        rivals = [c for i, c in enumerate(scene) if i != slot]
        return [a for a in ATTRIBUTE_WORDS if all(beats(a, scene[slot], r) for r in rivals)]

    def attempt(kind: str) -> Optional[WordLesson]:
        size = int(rng.choice([2, 3, 4], p=[0.5, 0.3, 0.2]))
        if kind in ("two_qualities", "quality_not"):
            size = max(size, 3)
        scene = tuple(str(c) for c in rng.choice(concepts, size=size, replace=False))
        t = int(rng.integers(size))
        rivals = [c for i, c in enumerate(scene) if i != t]
        pairs = [frozenset((scene[t], r)) for r in rivals]
        if held_out:
            if any(p in seen for p in pairs):
                return None
        elif any(frozenset(p) not in seen for p in itertools.combinations(scene, 2)):
            return None
        food = CONCEPT_SPECS[scene[t]].category == "food"
        say, act = pick(_NEW_SAYINGS if new_phrasing else _SAYINGS)
        if act == ("safety_check" if food else "taste_bite"):
            return None

        if kind == "quality":
            # Every describing word comes up equally often, however few objects it fits.
            word = words[quality_count % len(words)]
            if COMPARATIVE_CUES[word][0] not in quality_of(scene, t):
                return None
            return WordLesson(kind, say.format(f"the {word} one"), scene, t, act)
        if kind == "position":
            names = [("first", "second", "third")[t]] if t < 3 else []
            if t == size - 1:
                names += ["last", "it"]
            word = pick(names)
            return WordLesson(kind, say.format(word if word == "it" else f"the {word} one"), scene, t, act)
        if kind == "two_qualities":
            strong = [a for a in ATTRIBUTE_WORDS if values[scene[t]][a] >= 0.55]
            options = [
                (a, b) for a, b in itertools.permutations(strong, 2)
                if all(beats(a, scene[t], r) or beats(b, scene[t], r) for r in rivals)
                and any(not beats(a, scene[t], r) for r in rivals)
                and any(not beats(b, scene[t], r) for r in rivals)
            ]
            if not options:
                return None
            a, b = pick(options)
            return WordLesson(kind, say.format(f"the {pick(_WORDS_FOR[a])} {pick(_WORDS_FOR[b])} one"), scene, t, act)
        if kind == "not":
            options = [a for a in ATTRIBUTE_WORDS if all(beats(a, r, scene[t]) for r in rivals)]
            if not options:
                return None
            word = pick(_WORDS_FOR[pick(options)])
            return WordLesson(kind, say.format(pick((f"the not {word} one", f"the one that is not {word}"))), scene, t, act)
        if kind == "quality_not":
            strong = [a for a in ATTRIBUTE_WORDS if values[scene[t]][a] >= 0.55]
            options = [
                (a, b) for a in strong for b in ATTRIBUTE_WORDS if a != b
                and all(beats(a, scene[t], r) != beats(b, r, scene[t]) for r in rivals)
                and any(beats(b, r, scene[t]) for r in rivals)
                and any(beats(a, scene[t], r) for r in rivals)
            ]
            if not options:
                return None
            a, b = pick(options)
            return WordLesson(kind, say.format(f"the {pick(_WORDS_FOR[a])} not {pick(_WORDS_FOR[b])} one"), scene, t, act)

        anchor = int(rng.integers(size))
        if anchor == t:
            return None
        if kind == "relation":
            phrase, relation = pick(relation_phrases)
            options = quality_of(scene, anchor)
            if related_slots(relation, anchor, size) != [t] or not options:
                return None
            word = pick(_WORDS_FOR[pick(options)])
            return WordLesson(kind, say.format(f"the one {phrase} the {word} one"), scene, t, act)
        if kind == "other":
            # With more than two objects "the other one" is loose talk: fine as a lesson, unfair as a test.
            if held_out and size != 2:
                return None
            if rng.random() < 0.5:
                return WordLesson(kind, say.format("the other one"), scene, t, act, previous_slot=anchor)
            options = quality_of(scene, anchor)
            if not options:
                return None
            word = pick(_WORDS_FOR[pick(options)])
            return WordLesson(kind, f"not the {word} one , " + say.format("the other one"), scene, t, act)
        raise ValueError(f"unknown kind {kind!r}")

    lessons: List[WordLesson] = []
    quality_count = 0
    while len(lessons) < n:
        lesson = attempt(kinds[len(lessons) % len(kinds)])
        if lesson is not None:
            lessons.append(lesson)
            quality_count += lesson.kind == "quality"
    return lessons
