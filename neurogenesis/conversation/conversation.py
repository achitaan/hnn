"""
A conversation with the brain about the things around it.

`Listener` finds out what a sentence wants and which part each word plays, with two spiking
circuits (`Sorter`) that learn from lessons. `Conversation` acts on it: it keeps the scene in
working memory, finds what is talked about with the brain's own attention, answers in sentences
the brain has learned to say, remembers what was said before, and asks about words it lacks.

What to do for each kind of sentence is a fixed list (`Conversation._respond`). So is how it gets to
yes or no: from the words that come to mind about the thing, else from how strong the quality is. To
count, it judges the things in view one after the other; the tally itself is kept by plain code.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.lessons import (
    ACT, ADD, ALL, CONFIRM, COUNT, DEFINE, DEFINED, DESCRIBE, EITHER, IDENTIFY, KINDS, LITTLE, MEANS, PARTS, PHRASE, PICKS,
    PUT, REALLY, REMOVE, SAID, SAME, SIDE, TELL, THING, TURNS, WHERE, Lesson, build_lessons,
)
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.transformer.episodes import ACTION_MODES, ParsedPrompt, build_reasoning_datasets, tokenize_text
from neurogenesis.transformer.spiking_transformer import (
    _ATTR_TO_IDX, _HEAD_OF, _OPP_MAP, MAX_WM_SLOTS, N_PLANS, POS_KEYS, REL_KEYS, SpikingCorticalTransformer,
)
from neurogenesis.transformer.word_learning import NOT, build_word_lessons
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS

REPLIES: Dict[str, str] = {
    "yes": "yes , the {n} is {q} .",
    "no_but": "no , the {n} is {q} .",
    "no": "no , the {n} is not {q} .",
    "name": "it is the {n} .",
    "see": "i see the {n} .",
    "noted": "okay , the {n} is {q} .",
    "gone": "okay , the {n} is gone .",
    "is": "the {n} is {q} .",
    "yes_not": "yes , the {n} is not {q} .",
    "noted_not": "okay , the {n} is not {q} .",
    "count_0": "none of them are {q} .",
    "count_1": "one of them is {q} .",
    "count_2": "two of them are {q} .",
    "count_3": "three of them are {q} .",
    "count_4": "four of them are {q} .",
    "all": "yes , all of them are {q} .",
    "not_all": "no , not all of them are {q} .",
    "on_left": "the {n} is on the left .",
    "on_right": "the {n} is on the right .",
}
PLAN: Dict[str, int] = {name: N_PLANS + i for i, name in enumerate(REPLIES)}
_ACROSS = {"rel_left": "rel_right", "rel_right": "rel_left"}
LOST = "i do not understand ."
_SENSED_BY = {"visual": "look_see", "tactile": "touch_feel", "taste": "taste_bite", "acoustic": "listen_hear"}
_STOPS = frozenset(".?!;")
_CLASS = {THING: "<thing>", "quality": "<quality>", "act": "<act>", "place": "<place>", "relation": "<relation>", "side": "<side>", "not": "not"}
NEW = "<new>"


def spelled_out(text: str) -> str:
    """ "isn't it" is "is not it", "it's" is "it is"."""
    text = re.sub(r"\bwon't\b", "will not", text.lower().replace("\u2019", "'"))
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"(\w)n't\b", r"\1 not", text)
    return re.sub(r"\b(it|that|what|there|here|he|she|who|where|which)'s\b", r"\1 is", text)


COMMON_WORDS = Path(__file__).parents[1] / "language_test" / "data" / "child_words.txt"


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
        # Words that are common in talk to children: familiar by sound, though it may not know what they mean
        self.familiar: FrozenSet[str] = frozenset(COMMON_WORDS.read_text().split())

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
        """Thing, quality, act, place, side, relation or "not"; None for little words, `NEW` for unheard ones."""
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
        if meaning in _ACROSS:
            return "side"
        if meaning in REL_KEYS:
            return "relation"
        if meaning == NOT:
            return "not"
        return None if meaning is not None or word in self.model.heard_words or not word.isalnum() else NEW

    def sorts_of(self, words: Sequence[str]) -> List[Optional[str]]:
        sorts = [self.sort_of(w) for w in words]
        for i, after in enumerate(sorts[1:]):
            if sorts[i] == "side" and after == "relation":     # "right next to"
                sorts[i] = None
        known = [w in self.familiar or re.sub(r"(s|es|d|ed|ing)$", "", w) in self.familiar for w in words]
        if any(s == NEW and not k for s, k in zip(sorts, known)):
            # Next to a word it never came across, familiar ones are not what has to be explained
            sorts = [None if s == NEW and k else s for s, k in zip(sorts, known)]
        return sorts

    _MAY_BE: Dict[Optional[str], FrozenSet[str]] = {
        THING: frozenset({THING}), "quality": frozenset({PICKS, SAID, MEANS, DEFINED}), "act": frozenset({ACT, MEANS, DEFINED, LITTLE}),
        "place": frozenset({PICKS, LITTLE, PHRASE}), "relation": frozenset({PICKS, LITTLE, PHRASE}),
        "side": frozenset({SIDE, LITTLE}), "not": frozenset({PICKS, TURNS, LITTLE}),
        None: frozenset({LITTLE, PHRASE, PICKS}), NEW: frozenset({THING, PICKS, SAID, ACT, DEFINED, PHRASE, LITTLE}),
    }

    # The part that this kind of sentence needs exactly once, and what others that seemed to have it are instead
    _NEEDS = {DESCRIBE: (ACT, LITTLE), CONFIRM: (SAID, PICKS), DEFINE: (DEFINED, LITTLE), TELL: (THING, THING), COUNT: (SAID, LITTLE), ALL: (SAID, LITTLE)}

    @staticmethod
    def _may_want(sorts: Sequence[Optional[str]], puzzled: bool, asks: bool = False, it: bool = False, does: bool = False) -> FrozenSet[str]:
        """
        The kinds of sentences these words could make. Without a thing in it nothing is said to have
        left, nothing is explained unless there is a word to explain, or it was just asked about, and a
        question does not say where things are. `does`: something is done to feel, taste or hear it.
        """
        new = NEW in sorts
        thing, quality = new or THING in sorts, new or "quality" in sorts
        qualities = sum(s in ("quality", NEW) for s in sorts)
        meanings = sum(s in ("quality", "act") for s in sorts)
        possible = {
            ADD: thing and not does and not (asks and new and THING in sorts), REMOVE: (thing or it and not asks) and not does, TELL: quality and (thing or it and not asks), EITHER: qualities > 1,
            REALLY: not {THING, "quality", "act"} & {*sorts}, CONFIRM: quality, COUNT: quality, ALL: quality,
            PUT: thing and "side" in sorts and not asks, DEFINE: meanings > 1 or meanings == 1 and (new or puzzled),
        }
        return frozenset(k for k in KINDS if possible.get(k, True))

    @staticmethod
    def _does(words: Sequence[str], sorts: Sequence[Optional[str]]) -> bool:
        return any(s == "act" and w not in ("look", "safe") for w, s in zip(words, sorts))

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
        if me == "not":    # "it is not hot , right ?" and "it is not hot , is it ?" ask opposite things
            cues += [("not_ends", *shape[-3:]), ("not_ends_kind", kind, *shape[-3:])]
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
        for w in dict.fromkeys(w for w, p, _ in heard if p == TURNS and self.meaning(w) != NOT):     # "false"
            self.told(w, NOT)
        for lesson, lr in zip(lessons, np.geomspace(*self.LR, len(lessons))):
            lesson = self._interrupted(lesson)
            sorts = self.sorts_of(lesson.words)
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
            self.wants.practise([self._sentence_cues(shape, short)], [lesson.kind], lr, [self._may_want(sorts, True, lesson.words[-1] == "?", "it" in lesson.words) | {lesson.kind}])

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
        sorts = self.sorts_of(words)
        shape = self._shape(words, sorts)
        short = self._in_short(shape, self._parts(shape, sorts, "?"))
        kind = self.wants.sort([self._sentence_cues(shape, short)], [self._may_want(sorts, puzzled, words[-1] == "?", "it" in words, self._does(words, sorts))])[0][0] or DESCRIBE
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
        if kind == PUT:
            parts = [SIDE if s == "side" else p for p, s in zip(parts, sorts)]
        if kind == IDENTIFY and not {PICKS, THING, SIDE} & {*parts}:     # something has to say which one
            could = [i for i, s in enumerate(sorts) if s in ("quality", "place", "relation")]
            if could:
                early = self.plays.sort([self._word_cues(shape, i, kind) for i in could], [frozenset({PICKS})] * len(could))
                parts[could[int(np.argmax([e for _, e in early]))]] = PICKS
        return kind, parts, sorts


@dataclass
class Reply:
    text: str
    kind: str                       # what the brain took the sentence to want
    thing: Optional[str] = None     # what it took it to be about
    simultaneous_count: int = 0


@dataclass
class _Question:
    kind: str                       # DESCRIBE, CONFIRM, EITHER or IDENTIFY
    act: Optional[str] = None
    quality: Optional[str] = None
    other: Optional[str] = None     # "is it hot or cold ?"
    turned: bool = False            # asked whether it is not so


@dataclass
class _Claim:
    thing: str
    quality: str
    turned: bool
    before: Tuple[Optional[List[str]], Optional[Set[str]]]     # what was said of the thing until then


class Conversation:
    """Talk to a trained brain, one utterance at a time: `Conversation(model).say("is it hot ?")`."""

    def __init__(self, model: SpikingCorticalTransformer, listener: Listener):
        self.model, self.listener = model, listener
        self.start_over()

    def start_over(self) -> None:
        self.scene: List[str] = []                       # things in view, in the order they came up
        self.changed: Dict[str, List[str]] = {}          # what was said to be different about each
        self.lacks: Dict[str, Set[str]] = {}             # what was said not to be so of each
        self.where: Dict[str, str] = {}                  # which thing was said to be on each side
        self.newcomer: Optional[str] = None              # a thing it was shown but does not know
        self.claim: Optional[_Claim] = None              # what was just said to be so
        self.last: Optional[str] = None                  # what "it" is
        self.question: Optional[_Question] = None        # what was asked last ("and the other one ?")
        self.puzzle: Optional[Tuple[str, List[str]]] = None   # a word it asked about, and the sentence it was in
        self._slots: Dict[Tuple[Any, ...], Any] = {}
        self._ties = 0

    # -- One utterance -------------------------------------------------------
    def say(self, text: str) -> Reply:
        self._ties = 0
        sentences: List[List[str]] = [[]]
        for token in tokenize_text(spelled_out(text).replace("!", ".")):
            sentences[-1].append(token)
            if token in _STOPS:
                sentences.append([])
        said, kind = [], DESCRIBE
        sentences = [words for words in sentences if any(w not in _STOPS for w in words)]
        for i, words in enumerate(sentences):
            word = self._word_explained_next(*sentences[i:i + 2]) if i + 1 < len(sentences) else None
            if word is not None:
                self.puzzle = (word, [])
            else:
                reply, kind = self._respond(words)
                said.append(reply)
        return Reply(" ".join(said), kind, self.last, self._ties)

    def _respond(self, words: List[str]) -> Tuple[str, str]:
        kind, parts, sorts = self.listener.understand(words, self.puzzle is not None)
        things = [w for w, p in zip(words, parts) if p == THING]
        said = [w for w, p in zip(words, parts) if p == SAID]
        unknown = [w for w, s, p in zip(words, sorts, parts) if s == NEW and p != LITTLE]

        claim, self.claim = self.claim, None
        newcomer, self.newcomer = self.newcomer, None
        qualities = [m for w, s in zip(words, sorts) if s == "quality" and (m := self.listener.meaning(w)) is not None]
        if newcomer is not None and qualities and words[-1] != "?" and not {THING, NEW} & {*sorts}:
            self.puzzle = None
            return self._note(newcomer, qualities), TELL     # "there is a dax . it is cold and hard ."
        if kind == REALLY:
            return self._is_it_so(claim), kind

        if kind == DEFINE or (self.puzzle is not None and self._explains(words, sorts)):
            answer = self._be_told(words, parts, sorts)
            if answer is not None:
                return answer, DEFINE
        self.puzzle = None

        if kind == TELL and said and not things and "it" in words and self.last is not None:
            things = [self.last]
        if kind == TELL and things and said:
            if all(self.listener.meaning(w) is None for w in said):
                return self._ask(said[0], words), kind
            has, lacks, turned = [], [], False
            for w, p in zip(words, parts):
                if p == TURNS:
                    turned = True
                elif p == SAID:
                    (lacks if turned else has).append(self.listener.meaning(w))
                    turned = False
            thing, (quality, turned) = things[0], (has[0], False) if has else (lacks[0], True)
            before = self.changed.get(thing), self.lacks.get(thing)
            answer = self._note(thing, has, lacks)
            if quality in _ATTR_TO_IDX:
                self.claim = _Claim(thing, quality, turned, before)
            return answer, kind
        sides = [self.listener.meaning(w) for w, p in zip(words, parts) if p == SIDE]
        if kind == PUT and things and sides:
            return self._put(words, things, sides), kind
        if kind == ADD and things:
            known = [t for t in things if t in self._nouns]
            if known:
                return " ".join(self._add(t) for t in known), kind
            self.newcomer = things[0]
            return self._ask(things[0], words), kind
        if kind == REMOVE and not things and "it" in words and self.last in self.scene:
            things = [self.last]
        if kind == REMOVE and things:
            # Others may be named too ("the cat took the apple"); what leaves was here, or at least is known
            answer = self._remove(min(things, key=lambda t: (t not in self.scene, t not in self._nouns)))
            self.last = next((t for t in reversed(things) if t in self._nouns), self.last)    # named most recently
            return answer, kind
        act = next((m for m in self._meanings(words, parts, ACT) if m in ACTION_MODES), None)
        quality = next((m for m in self._meanings(words, parts, SAID) if m in _ATTR_TO_IDX), None)
        lacking = {CONFIRM: quality is None, EITHER: quality is None, COUNT: quality is None, ALL: quality is None, DESCRIBE: act is None}.get(kind, False)
        if kind in (SAME, IDENTIFY) and things:   # "is the apple blicky ?" can pass for either
            lacking = any(parts[words.index(w)] != THING for w in unknown)
            if kind == IDENTIFY and not lacking and PICKS not in parts:
                # Nobody asks which one the apple is, so the word it did not know must matter
                unknown = [w for w, s in zip(words, sorts) if s == NEW][-1:]
                lacking = bool(unknown)
        if unknown and (lacking or not self._points(words, parts)):
            wanted = {CONFIRM: SAID, COUNT: SAID, ALL: SAID, DESCRIBE: ACT}.get(kind, PICKS) if lacking else PICKS
            return self._ask(next((w for w in unknown if parts[words.index(w)] == wanted), unknown[0]), words), kind
        if kind in (COUNT, ALL) and quality is not None:
            return self._count(quality, kind), kind
        if kind == EITHER and len(could := [m for m in self._meanings(words, parts, SAID) if m in _ATTR_TO_IDX]) > 1:
            return self._answer(_Question(EITHER, quality=could[0], other=could[1]), words, parts), kind
        if kind == IDENTIFY and sides:
            thing = self._on_side(sides[0], things)
            if thing is not None:
                self.last, self.question = thing, _Question(IDENTIFY)
                return self._speak("name", thing), kind
        if kind == IDENTIFY and things and not sides and PICKS not in parts and self.question is not None:
            kind = SAME     # nobody asks which one the apple is: it is about the last question again
        if kind == IDENTIFY and things and not sides and PICKS not in parts:
            kind, act = DESCRIBE, "look_see"     # and with no question before it, it is about what the apple is like
        if kind == SAME and self.question is not None:
            question = self.question
        elif kind in (CONFIRM, EITHER) and quality is not None:
            question = _Question(CONFIRM, quality=quality, turned=parts.count(TURNS) % 2 == 1)
        elif kind in (IDENTIFY, WHERE):
            question = _Question(IDENTIFY)
        elif act is not None:
            question = _Question(DESCRIBE, act=act)
        elif kind in (ADD, REMOVE, TELL, DEFINE, COUNT, ALL, PUT):
            return LOST, kind
        else:
            question = _Question(DESCRIBE, act="look_see")
        answer = self._answer(question, words, parts)
        side = next((s for s, t in self.where.items() if t == self.last), None)
        if kind == WHERE and side is not None:
            answer = self._speak("on_left" if side == "rel_left" else "on_right", self.where[side])
        return answer, kind

    def _is_it_so(self, claim: Optional[_Claim]) -> str:
        """ "they say the coin is hot . is that true ?" asks for its own view, so what was claimed is put aside."""
        if claim is not None:
            for said, before in zip((self.changed, self.lacks), claim.before):
                if before is None:
                    said.pop(claim.thing, None)
                else:
                    said[claim.thing] = before
            self.last = claim.thing
            return self._answer(_Question(CONFIRM, quality=claim.quality, turned=claim.turned), [], [])
        if self.question is not None and self.question.kind == CONFIRM and self.last is not None:
            return self._answer(self.question, [], [])
        return LOST

    def _points(self, words: Sequence[str], parts: Sequence[str]) -> bool:
        """Whether something in the sentence picks out what it is about."""
        return any(p == THING and w in self._nouns or p == PICKS and self.listener.meaning(w) not in (None, NOT) for w, p in zip(words, parts))

    # -- Things coming, going and changing -------------------------------------
    @property
    def _nouns(self) -> Dict[str, int]:
        return self.model.sensory_brain.noun_word_to_slot

    def _add(self, thing: str) -> str:
        if thing not in self.scene:
            self.scene = [*self.scene, thing][-MAX_WM_SLOTS:]
        self.last = thing
        return self._speak("see", thing)

    def _remove(self, thing: str) -> str:
        if thing not in self._nouns:
            return LOST
        self.scene = [t for t in self.scene if t != thing]
        self.changed.pop(thing, None)
        self.lacks.pop(thing, None)
        self.where = {side: t for side, t in self.where.items() if t != thing}
        self.last = thing     # not in view any more, but "it" still means this
        return self._speak("gone", thing)

    def _put(self, words: Sequence[str], things: Sequence[str], sides: Sequence[str]) -> str:
        """Remember what is on which side. "The bell is left of the coin" also says where the coin is."""
        things = [t for t in dict.fromkeys(things) if t in self._nouns]
        if not things:
            return LOST
        if len(things) > 1 and len(sides) == 1:
            sides = [sides[0], _ACROSS[sides[0]]]
            if words[max(0, words.index(things[0]) - 2)] == "of":     # "to the left of the coin is the bell"
                sides.reverse()
        for thing, side in zip(things, sides):
            self.where = {s: t for s, t in self.where.items() if t != thing}
            self.where[side] = thing
        said = []
        for thing, side in zip(things, sides):
            if thing not in self.scene:
                self._add(thing)
            said.append(self._speak("on_left" if side == "rel_left" else "on_right", thing))
        self.last = things[0]
        return " ".join(said)

    def _on_side(self, side: str, named: Sequence[str]) -> Optional[str]:
        """What was said to be there; of a thing that is named, what is on that side of it."""
        thing = self.where.get(side)
        return None if thing in named else thing

    def _note(self, thing: str, qualities: Sequence[Optional[str]], lacks: Sequence[Optional[str]] = ()) -> str:
        lacks = [q for q in lacks if q in _ATTR_TO_IDX]
        if lacks:
            if thing not in self._nouns:
                return LOST
            opposites = [ATTRIBUTE_WORDS[_OPP_MAP[_ATTR_TO_IDX[q]]] for q in lacks if _ATTR_TO_IDX[q] in _OPP_MAP]
            if opposites or any(qualities):
                self._note(thing, [*opposites, *(q for q in qualities if q not in opposites)])
            self.changed[thing] = [q for q in self.changed.get(thing, []) if q not in lacks]
            self.lacks[thing] = self.lacks.get(thing, set()) | {*lacks}
            self.last = thing
            return self._speak("noted_not", thing, lacks[0])
        qualities = [q for q in qualities if q in _ATTR_TO_IDX]
        if not qualities:
            return LOST
        if thing not in self._nouns:
            self.model.learn_from_description(thing, qualities)
        opposites = {ATTRIBUTE_WORDS[_OPP_MAP[i]] for q in qualities if (i := _ATTR_TO_IDX[q]) in _OPP_MAP}
        kept = [q for q in self.changed.get(thing, []) if q not in opposites and q not in qualities]
        self.changed[thing] = [*kept, *qualities]
        self.lacks[thing] = self.lacks.get(thing, set()) - {*qualities}
        self.last = thing
        return self._speak("noted", thing, qualities[0])

    # -- Words it does not know --------------------------------------------------
    def _ask(self, word: str, words: List[str]) -> str:
        self.puzzle = (word, words)
        return f"what does {word} mean ?"

    def _explains(self, words: Sequence[str], sorts: Sequence[Optional[str]]) -> bool:
        content = [s for s in sorts if s in ("quality", "act")]
        return len(content) == 1 and THING not in sorts

    def _word_explained_next(self, words: Sequence[str], then: Sequence[str]) -> Optional[str]:
        """The new word in "have you heard of W ? it means M ." """
        kind, _, sorts = self.listener.understand(then)
        new = [w for w in words if self.listener.sort_of(w) == NEW]
        if kind == DEFINE and len(new) == 1 and self._explains(then, sorts) and NEW not in sorts:
            return new[0]
        return None

    def _be_told(self, words: Sequence[str], parts: Sequence[str], sorts: Sequence[Optional[str]]) -> Optional[str]:
        """Learn what a word means, and answer the question it was in, if there was one."""
        new = [w for w, p, s in zip(words, parts, sorts) if s == NEW and p != LITTLE]
        if not new and self.puzzle is None:
            new = [w for w, s in zip(words, sorts) if s == NEW][:1]
        new.sort(key=lambda w: parts[words.index(w)] != DEFINED)
        word = self.puzzle[0] if self.puzzle is not None else new[0] if new else None
        known = [w for w, p, s in zip(words, parts, sorts) if s in ("quality", "act") and w != word]
        known.sort(key=lambda w: parts[words.index(w)] != MEANS)
        if word is None or not known:
            return None
        if new and parts[words.index(new[0])] == DEFINED and new[0] != word:   # never mind what it asked
            word, self.puzzle = new[0], None
        if self.puzzle is None and len(known) > 1 and all(sorts[words.index(w)] == "quality" for w in known):
            return self._note(word, [self.listener.meaning(w) for w in known])   # two qualities make a thing
        self.listener.told(word, self.listener.meaning(known[0]))
        asked, self.puzzle = self.puzzle, None
        thanks = f"okay , {word} means {known[0]} ."
        return f"{thanks} {self._respond(asked[1])[0]}" if asked is not None and asked[1] else thanks

    # -- Answering ---------------------------------------------------------------
    def _meanings(self, words: Sequence[str], parts: Sequence[str], part: str) -> List[str]:
        return [m for w, p in zip(words, parts) if p == part and (m := self.listener.meaning(w)) is not None]

    def _in_mind(self, things: Sequence[str]) -> List[Any]:
        """Working memory of these things, with what was said about them."""
        key = tuple((t, tuple(self.changed.get(t, ()))) for t in things)
        if key not in self._slots:
            self._slots[key] = self.model.encode_scene_to_working_memory(things, {i: list(q) for i, (_, q) in enumerate(key)})
        return self._slots[key]

    def _answer(self, question: _Question, words: Sequence[str], parts: Sequence[str]) -> str:
        cues: List[Tuple[str, str]] = []
        negated: List[Tuple[str, str]] = []
        place = relation = named = None
        negate = False
        for i, (w, p) in enumerate(zip(words, parts)):
            if p == THING and w in self._nouns:
                named = named or w
            elif p == PICKS:
                m = self.listener.meaning(w)
                if m == NOT:
                    negate = True
                elif m in _ATTR_TO_IDX:
                    (negated if negate else cues).append((m, _HEAD_OF[m]))
                    negate = False
                elif w == "it":
                    pass     # whatever was last talked about, as when nothing is said
                elif m in POS_KEYS:
                    place = place or m
                elif m in REL_KEYS and (m == "rel_other" or any(q == THING or x == "it" for x, q in zip(words[i:], parts[i:]))):
                    relation = relation or m
        scene = self.scene
        if named is not None and named not in scene:
            scene, relation = [named], None     # not in view, but one can still think of it
        elif not scene or (self.last not in scene and self.last is not None and not (named or cues or negated or place or relation)):
            scene = [self.last] if self.last is not None else []
        if not scene:
            return LOST
        if not cues and not negated and place is None:
            anchor = named or self.last
            place = POS_KEYS[min(scene.index(anchor), 3)] if anchor in scene else "pos_last"
        sense = _SENSED_BY[_HEAD_OF[question.quality]] if question.kind in (CONFIRM, EITHER) else None
        parsed = ParsedPrompt(
            raw_text=" ".join(words), tokens=list(words), scene_entities=list(scene), entity_explicit_attrs={},
            query_cues=cues, position_cue=place, action_mode=question.act or sense or "look_see", action_word="",
            negated_cues=negated, relation_cue=relation, query_tokens=list(words),
        )
        res = self.model._think_and_generate_with_slots(
            parsed.raw_text, parsed, self._in_mind(scene), max_gen_tokens=13 if question.kind == DESCRIBE else 0,
        )
        self._ties += res.simultaneous_count
        thing = self.last = scene[res.attended_slot]
        self.question = question
        if question.kind == DESCRIBE:
            return " ".join(res.generated_tokens)
        if question.kind == IDENTIFY:
            return self._speak("name", thing)
        quality = question.quality
        if question.kind == EITHER:
            slot = res.wm_slots[res.attended_slot]
            has = [self._has(thing, q, res, slot) for q in (quality, question.other)]
            felt = [slot.sensory_profile[_ATTR_TO_IDX[q]] for q in (quality, question.other)]
            return self._speak("is", thing, question.other if (has[1], felt[1]) > (has[0], felt[0]) else quality)
        if self._has(thing, quality, res, res.wm_slots[res.attended_slot]):
            return self._speak("no_but" if question.turned else "yes", thing, quality)
        if question.turned:
            return self._speak("yes_not", thing, quality)
        opposite = self._opposite(quality)
        return self._speak("no_but", thing, opposite) if opposite is not None else self._speak("no", thing, quality)

    @staticmethod
    def _opposite(quality: str) -> Optional[str]:
        q = _ATTR_TO_IDX[quality]
        return ATTRIBUTE_WORDS[_OPP_MAP[q]] if q in _OPP_MAP else None

    def _has(self, thing: str, quality: str, res: Any, slot: Any) -> bool:
        """What comes to mind when sensing it that way decides; failing that, how strong the quality is."""
        if quality in self.lacks.get(thing, ()):
            return False
        opposite = self._opposite(quality)
        changed = {*self.changed.get(thing, ())}
        thought = changed if changed & {quality, opposite} else {*res.thought_attributes}
        felt = slot.sensory_profile
        if quality in thought:
            return True
        if opposite is not None:
            return opposite not in thought and bool(felt[_ATTR_TO_IDX[quality]] > felt[_ATTR_TO_IDX[opposite]])
        return bool(felt[_ATTR_TO_IDX[quality]] > 0.5)

    def _count(self, quality: str, kind: str) -> str:
        """Turn to each thing in view, judge it, and keep the tally."""
        if not self.scene:
            return LOST
        having = []
        for thing in self.scene:
            parsed = ParsedPrompt(
                raw_text=thing, tokens=[thing], scene_entities=[thing], entity_explicit_attrs={}, query_cues=[],
                position_cue="pos_0", action_mode=_SENSED_BY[_HEAD_OF[quality]], action_word="", negated_cues=[],
                relation_cue=None, query_tokens=[thing],
            )
            res = self.model._think_and_generate_with_slots(thing, parsed, self._in_mind([thing]), max_gen_tokens=0)
            self._ties += res.simultaneous_count
            if self._has(thing, quality, res, res.wm_slots[0]):
                having.append(thing)
        if kind == ALL:
            return self._speak("all" if len(having) == len(self.scene) else "not_all", self.scene[0], quality)
        return self._speak(f"count_{len(having)}", self.scene[0], quality)

    def _speak(self, reply: str, thing: str, quality: Optional[str] = None) -> str:
        q = _ATTR_TO_IDX[quality] if quality else 0
        words, _, (_, _, ties), _ = self.model._speak(PLAN[reply], self._nouns[thing], q, q)
        self._ties += ties
        return " ".join(words)

    # -- Saving ---------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Save the brain at `path`, and next to it what it learned about conversations."""
        path = Path(path)
        self.model.save_checkpoint(path)
        ear = self.listener
        np.savez_compressed(
            path.with_suffix(".talk.npz"), wants=ear.wants.net.syn_weight, plays=ear.plays.net.syn_weight,
            meta_json=json.dumps({
                "seed": ear.wants.seed - 1, "wants": ear.wants.state(), "plays": ear.plays.state(), "little": sorted(ear.little),
            }),
        )

    @classmethod
    def load(cls, path: str | Path, use_cpp: bool = True) -> "Conversation":
        path = Path(path)
        model = SpikingCorticalTransformer.load_checkpoint(path, use_cpp=use_cpp)
        data = np.load(path.with_suffix(".talk.npz"), allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        ear = Listener(model, meta["seed"])
        ear.wants.restore(meta["wants"], data["wants"])
        ear.plays.restore(meta["plays"], data["plays"])
        ear.little = set(meta["little"])
        return cls(model, ear)


def revisit_relations(model: SpikingCorticalTransformer, seed: int, n: int = 160) -> List[str]:
    """
    Some brains leave their first lessons with a wrong idea of "next" or "other", which in scenes of
    two things can pass for "not". Each such word that keeps leading to the wrong thing is
    learned again from pointing, among more things. Returns the words learned again.
    """
    train = build_reasoning_datasets(seed=seed)["train"]
    lessons = [
        x for x in build_word_lessons(train, 12 * n, seed + 7, ("relation",)) if len(x.scene) >= 3
    ]
    again = []
    for word in ("next", "beside", "left", "right"):
        about = [x for x in lessons if word in tokenize_text(x.question)][:n]
        right = 0
        for x in about[:20]:
            keys = np.stack([slot.contrast_keys for slot in model.encode_scene_to_working_memory(x.scene)])
            words = tokenize_text(x.question)
            evoked = dict(model.hear(words))
            right += model._imagine([evoked[w] for w in words if w in evoked], keys, None) == [x.target_slot]
        if right < 0.8 * len(about[:20]):
            again.append(word)
            for x, lr in zip(about, np.geomspace(0.2, 0.02, len(about))):
                model.learn_words(x, lr, frozenset(tokenize_text(x.question)) - {word})
    return again


def learn_to_converse(model: SpikingCorticalTransformer, seed: int = 0, n_lessons: int = 18000) -> Conversation:
    """Teach a brain that already knows words and objects to hold a conversation."""
    revisit_relations(model, seed)
    listener = Listener(model, seed)
    listener.learn(build_lessons(n_lessons, seed))
    for name, sentence in REPLIES.items():
        model.learn_reply(sentence, PLAN[name])
    return Conversation(model, listener)
