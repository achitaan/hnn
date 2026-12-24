"""
How the talking brain of PR 14 first learned to listen, which is what the grounded brain grew up on (`talk.Ear`).

Since then `conversation.Listener` has come to know more kinds of sentences, word forms and unfamiliar words of an
older vocabulary. The grounded brain has its own ways for these, and learning from both sets of lessons at
once muddles them, so it keeps to this one and to `first_lessons.py`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.sorting import Sorter
from neurogenesis.grounding.first_lessons import (
    ACT, ADD, CONFIRM, DEFINE, DEFINED, DESCRIBE, IDENTIFY, KINDS, LITTLE, MEANS, PARTS, PHRASE, PICKS, REMOVE, SAID,
    TELL, THING, Lesson,
)
from neurogenesis.transformer.episodes import ACTION_MODES
from neurogenesis.transformer.spiking_transformer import _ATTR_TO_IDX, POS_KEYS, REL_KEYS, SpikingCorticalTransformer

_STOPS = frozenset(".?!;")
_CLASS = {THING: "<thing>", "quality": "<quality>", "act": "<act>", "place": "<place>", "relation": "<relation>"}
NEW = "<new>"


class Listener:
    """What a sentence wants, and which part each word plays in it."""

    LR = (0.10, 0.01)      # from the first lesson to the last
    UNKNOWN = 0.2          # how often a content word is treated as unknown, to practise on what is around it
    MISSED = 0.1           # the same for little words
    EXPLAINED = 0.8        # and for words being explained, which usually are unknown
    INTERRUPTED = 0.3      # how often unknown little words come before a sentence, and half as often after it

    def __init__(self, model: SpikingCorticalTransformer, seed: int = 0):
        self.model = model
        self.rng = np.random.default_rng(seed + 3)
        backend = model.backend == "cpp"
        self.wants = Sorter(KINDS, seed + 1, n_cues=1024, use_cpp=backend)
        self.plays = Sorter(PARTS, seed + 2, n_cues=2048, use_cpp=backend)
        self.little: Set[str] = set()     # words that so far were only ever little ones
        self._meanings: Dict[str, Optional[str]] = {}

    def meaning(self, word: str) -> Optional[str]:
        """
        What the word evokes. The senses learned the plain describing words together with the objects;
        everything else was learned from pointing or by being told.
        """
        if word in _ATTR_TO_IDX:
            return word
        if word not in self._meanings:
            self._meanings[word] = dict(self.model.hear([word])).get(word)
        return self._meanings[word]

    def told(self, word: str, meaning: str) -> None:
        self.model.learn_meaning(word, meaning)
        self._meanings.clear()
        self.little.discard(word)

    def sort_of(self, word: str) -> Optional[str]:
        """Thing, quality, act, place or relation; None for little words, `NEW` for unheard ones."""
        if word in self.model.sensory_brain.noun_word_to_slot:
            return THING
        if word in self.little:
            return None
        meaning = self.meaning(word)
        if meaning in _ATTR_TO_IDX:
            return "quality"
        if meaning in ACTION_MODES:
            return "act"
        if meaning in POS_KEYS:
            return "place"
        if meaning in REL_KEYS:
            return "relation"
        return None if meaning is not None or word in self.model.heard_words or not word.isalnum() else NEW

    _MAY_BE: Dict[Optional[str], FrozenSet[str]] = {
        THING: frozenset({THING}), "quality": frozenset({PICKS, SAID, MEANS, DEFINED}), "act": frozenset({ACT, MEANS, DEFINED, LITTLE}),
        "place": frozenset({PICKS, LITTLE, PHRASE}), "relation": frozenset({PICKS, LITTLE, PHRASE}),
        None: frozenset({LITTLE, PHRASE, PICKS}), NEW: frozenset({THING, PICKS, SAID, ACT, DEFINED, PHRASE, LITTLE}),
    }

    # The part that this kind of sentence needs exactly once, and what others that seemed to have it are instead
    _NEEDS = {DESCRIBE: (ACT, LITTLE), CONFIRM: (SAID, PICKS), DEFINE: (DEFINED, LITTLE), TELL: (THING, THING)}

    @staticmethod
    def _may_want(sorts: Sequence[Optional[str]], puzzled: bool) -> FrozenSet[str]:
        """
        The kinds of sentences these words could make. Without a thing in it nothing is said to have
        left, and nothing is explained unless there is a word to explain, or it was just asked about.
        """
        new = NEW in sorts
        thing, quality = new or THING in sorts, new or "quality" in sorts
        meanings = sum(s in ("quality", "act") for s in sorts)
        possible = {
            ADD: thing, REMOVE: thing, TELL: thing and quality, CONFIRM: quality,
            DEFINE: meanings > 1 or meanings == 1 and (new or puzzled),
        }
        return frozenset(k for k in KINDS if possible.get(k, True))

    def _shape(self, words: Sequence[str], sorts: Sequence[Optional[str]]) -> List[str]:
        return [_CLASS.get(s, NEW if s == NEW else w) for w, s in zip(words, sorts)]

    @staticmethod
    def _in_short(shape: Sequence[str], parts: Sequence[str]) -> List[str]:
        """The sentence with every phrase for a thing, however long, as one piece."""
        out: List[str] = []
        for w, p in zip(shape, parts):
            w = "<one>" if p in (THING, PICKS, PHRASE) else w
            if not (w == "<one>" and out and out[-1] == w):
                out.append(w)
        return out

    @staticmethod
    def _sentence_cues(shape: Sequence[str], short: Sequence[str]) -> List[Tuple[str, ...]]:
        cues = []
        for name, words in (("", shape), ("short_", short)):
            framed = ["<start>", *words, "<end>"]
            cues += [(name + "has", w) for w in words]
            cues += [(name + "pair", a, b) for a, b in zip(framed, framed[1:])]
            cues += [(name + "three", a, b, c) for a, b, c in zip(framed, framed[1:], framed[2:])]
            cues.append((name + "content", *[w for w in words if w.startswith("<")][:4]))
        return cues

    @staticmethod
    def _word_cues(shape: Sequence[str], i: int, kind: str) -> List[Tuple[str, ...]]:
        framed = ["<start>", "<start>", *shape, "<end>", "<end>"]
        b2, b1, me, a1, a2 = framed[i:i + 5]
        cues = [
            ("before", b1), ("after", a1), ("around", b1, a1), ("before2", b2, b1), ("after2", a1, a2),
            ("kind", kind), ("kind_before", kind, b1), ("kind_after", kind, a1), ("nth", kind, str(sum(w.startswith("<") for w in shape[:i]))),
        ]
        return cues + [("me", me), ("me_kind", me, kind), ("me_before", me, b1), ("me_after", me, a1)]

    def learn(self, lessons: Sequence[Lesson]) -> None:
        """Grow better at both from sentences, with what the grown-up shows about them (see `lessons`)."""
        small = (LITTLE, PHRASE)
        heard = [(w, p, lesson) for lesson in lessons for w, p in zip(lesson.words, lesson.parts)]
        self.little = {w for w, p, _ in heard if p in small} - {w for w, p, _ in heard if p not in small}
        # Words for what is seen being done, where pointing left them without a meaning or with a wrong one
        for w, act in {w: lesson.act for w, p, lesson in heard if p == ACT}.items():
            if self.meaning(w) != act:
                self.told(w, act)
        for lesson, lr in zip(lessons, np.geomspace(*self.LR, len(lessons))):
            lesson = self._interrupted(lesson)
            sorts = [self.sort_of(w) for w in lesson.words]
            chance = {LITTLE: self.MISSED, PHRASE: self.MISSED, DEFINED: self.EXPLAINED}
            new_thing = lesson.kind == TELL and lesson.words.count("and") == 1
            sorts = [
                NEW if w.isalnum() and self.rng.random() < (self.EXPLAINED if new_thing and p == THING else chance.get(p, self.UNKNOWN)) else s
                for w, s, p in zip(lesson.words, sorts, lesson.parts)
            ]
            shape = self._shape(lesson.words, sorts)
            open_ = [i for i, p in enumerate(lesson.parts) if p in self._MAY_BE[sorts[i]]]
            for kind in ("?", lesson.kind):   # at first glance, and knowing what the sentence wants
                self.plays.practise(
                    [self._word_cues(shape, i, kind) for i in open_], [lesson.parts[i] for i in open_], lr,
                    [self._MAY_BE[sorts[i]] for i in open_],
                )
            short = self._in_short(shape, self._parts(shape, sorts, "?"))
            self.wants.practise([self._sentence_cues(shape, short)], [lesson.kind], lr, [self._may_want(sorts, True) | {lesson.kind}])

    def _interrupted(self, lesson: Lesson) -> Lesson:
        """People also say things that do not matter."""
        words, parts = list(lesson.words), list(lesson.parts)
        stop = [words.pop()] if words[-1] in _STOPS else []
        for chance, at in ((self.INTERRUPTED, 0), (self.INTERRUPTED / 2, len(words))):
            if self.rng.random() < chance:
                extra = ["mumble"] * int(self.rng.integers(1, 4))
                if self.rng.random() < 0.3:
                    extra.insert(0 if at else len(extra), ",")
                words[at:at] = extra
                parts[at:at] = [LITTLE] * len(extra)
        return replace(lesson, words=tuple(words + stop), parts=tuple(parts[:len(words)] + [LITTLE] * len(stop)))

    def _parts(self, shape: Sequence[str], sorts: Sequence[Optional[str]], kind: str) -> List[str]:
        allowed = [self._MAY_BE[s] - ({SAID} if kind == IDENTIFY else set()) for s in sorts]
        return [p or LITTLE for p, _ in self.plays.sort([self._word_cues(shape, i, kind) for i in range(len(shape))], allowed)]

    def understand(self, words: Sequence[str], puzzled: bool = True) -> Tuple[str, List[str], List[Optional[str]]]:
        """
        (what the sentence wants, the part of each word, the sort of each word). `puzzled`: whether
        the meaning of some word was just asked for, so that the answer may leave the word out.
        """
        sorts = [self.sort_of(w) for w in words]
        shape = self._shape(words, sorts)
        short = self._in_short(shape, self._parts(shape, sorts, "?"))
        kind = self.wants.sort([self._sentence_cues(shape, short)], [self._may_want(sorts, puzzled)])[0][0] or DESCRIBE
        parts = [LITTLE if p == PHRASE else p for p in self._parts(shape, sorts, kind)]

        # Some sentences make no sense without a certain part. Where none or several were found, the
        # word with the most evidence for it has it.
        if kind in self._NEEDS:
            part, instead = self._NEEDS[kind]
            found = [i for i, p in enumerate(parts) if p == part]
            if kind == DESCRIBE and "act" in sorts:   # a known word for it is better than a guess
                found = [i for i in found if sorts[i] == "act"] or [i for i, s in enumerate(sorts) if s == "act"]
            could = found or [i for i, s in enumerate(sorts) if part in self._MAY_BE[s] and (s is not None)]
            if len(could) > 1 or not found and could:
                early = self.plays.sort([self._word_cues(shape, i, kind) for i in could], [frozenset({part})] * len(could))
                best = could[int(np.argmax([e for _, e in early]))]
                parts = [part if i == best else instead if i in found else p for i, p in enumerate(parts)]
        return kind, parts, sorts
