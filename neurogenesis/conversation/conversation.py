"""
A conversation with the brain about the things around it.

`Listener` finds out what a sentence wants and which part each word plays, with two spiking
circuits (`Sorter`) that learn from lessons. `Conversation` acts on it: it keeps the scene in
working memory, finds what is talked about with the brain's own attention, answers in sentences
the brain has learned to say, remembers what was said before, and asks about words it lacks.

What to do for each kind of sentence is a fixed list (`Conversation._respond`). So is how it gets to
yes or no: from the words that come to mind about the thing, else from how strong the quality is.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.lessons import (
    ACT, ADD, CONFIRM, DEFINE, DEFINED, DESCRIBE, IDENTIFY, KINDS, LITTLE, MEANS, PARTS, PHRASE, PICKS, REMOVE, SAID,
    SAME, TELL, THING, Lesson, build_lessons,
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
}
PLAN: Dict[str, int] = {name: N_PLANS + i for i, name in enumerate(REPLIES)}
LOST = "i do not understand ."
AGAIN = ("in", "other", "words")   # how a person says once more, differently, what was not understood
_SENSED_BY = {"visual": "look_see", "tactile": "touch_feel", "taste": "taste_bite", "acoustic": "listen_hear"}
_STOPS = frozenset(".?!;")
_CLASS = {THING: "<thing>", "quality": "<quality>", "act": "<act>", "place": "<place>", "relation": "<relation>"}
NEW = "<new>"


class Listener:
    """What a sentence wants, and which part each word plays in it."""

    LR = (0.10, 0.01)      # from the first lesson to the last
    UNKNOWN = 0.2          # how often a content word is treated as unknown, to practise on what is around it
    MISSED = 0.1           # the same for little words
    EXPLAINED = 0.8        # and for words being explained, which usually are unknown
    DAY_LR = 0.05          # for lessons spread over days, when nobody knows how many are still to come
    ROOM = 300             # sentences it can keep in mind for the nights
    MISTAKEN_ROOM = 100    # and more for those it got wrong in a conversation, which are rare
    MISTAKEN_LR = 0.05
    MISTAKEN_TIMES = 5     # how often it goes over such a sentence at once
    INTERRUPTED = 0.3      # how often unknown little words come before a sentence, and half as often after it

    def __init__(self, model: SpikingCorticalTransformer, seed: int = 0):
        self.model = model
        self.rng = np.random.default_rng(seed + 3)
        backend = model.backend == "cpp"
        self.wants = Sorter(KINDS, seed + 1, n_cues=1024, use_cpp=backend)
        self.plays = Sorter(PARTS, seed + 2, n_cues=2048, use_cpp=backend)
        self.little: Set[str] = set()     # words that so far were only ever little ones
        self.content: Set[str] = set()    # words that ever were anything else
        self.memories: List[Lesson] = []  # sentences to dream of, an even sample of all it ever heard
        self.heard = 0                    # how many that were
        self.mistaken: List[Lesson] = []  # the latest it got wrong in a conversation
        self._nights = np.random.default_rng(seed + 4)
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
        if word in self.little:    # also where it was once taken for a name, before it was corrected
            return None
        if word in self.model.sensory_brain.noun_word_to_slot:
            return THING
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
        self.little, self.content, self.memories, self.mistaken, self.heard = set(), set(), [], [], 0
        self.notice(lessons)
        for lesson, lr in zip(lessons, np.geomspace(*self.LR, len(lessons))):
            self.practise(lesson, lr)
            self._remember(lesson)

    def spend_day(self, lessons: Sequence[Lesson]) -> None:
        """Learn from one day's sentences, on top of everything before. Without a `sleep` after it, a day about
        one kind of sentence pushes out the others: they share the synapses of the words they have in common."""
        self.notice(lessons)
        for lesson in lessons:
            self.practise(lesson, self.DAY_LR)
            self._remember(lesson)

    def _remember(self, lesson: Lesson) -> None:
        """Keep the sentence if there is room; else it takes the place of a random other, ever more rarely."""
        self.heard += 1
        if len(self.memories) < self.ROOM:
            self.memories.append(lesson)
        elif (i := int(self._nights.integers(self.heard))) < self.ROOM:
            self.memories[i] = lesson

    def sleep(self, n: int = 200, lr: float = DAY_LR) -> int:
        """
        A night: `n` remembered sentences from any day come back in random order and are worked out
        again, with what the grown-up showed about them then. Returns the mistakes made in the dreams.
        """
        memories = [*self.memories, *self.mistaken]
        if not memories:
            return 0
        return sum(self.practise(memories[i], lr) for i in self._nights.integers(len(memories), size=n))

    def compare(self, words: Sequence[str], again: Sequence[str]) -> Optional[Lesson]:
        """
        Learn from hearing the same thing twice, first in words that were not understood, then in others.
        It takes the first to have wanted the same, and every word in both to play the same part. The rest
        are little words, unless exactly one unknown word stands where the second has another: then
        that is what it means. None if the second leaves nothing to go by, or if the first was understood
        just so: then it was the answer that was wrong, not the listening.
        """
        kind, parts, sorts = self.understand(again)
        roles = {w: p for w, p in zip(again, parts) if p != LITTLE}
        if not roles:
            return None
        took, played, old = self.understand(words)
        shape = self._shape(words, old)
        small = [p if p in (LITTLE, PHRASE) else LITTLE for p in self._parts(shape, old, kind)]
        missing = [(w, p) for w, p, s in zip(again, parts, sorts) if s in ("quality", "act") and p != LITTLE and w not in words]
        spare = [i for i, (w, s) in enumerate(zip(words, old)) if w not in roles and s in ("quality", "act")]
        unknown = [i for i, s in enumerate(old) if s == NEW and words[i] not in roles]
        found = {i: roles[w] for i, w in enumerate(words) if w in roles}
        if len(missing) == 1:
            word, part = missing[0]
            if len(spare) == 1:
                found[spare[0]] = part
            elif not spare and len(unknown) == 1:
                found[unknown[0]] = part
                self.told(words[unknown[0]], self.meaning(word) or word)
        lesson = Lesson(kind, tuple(words), tuple(found.get(i, p) for i, p in enumerate(small)))
        if took == kind and all(a == b or b == PHRASE for a, b in zip(played, lesson.parts)):
            return None
        self.little |= {w for w, p in zip(words, lesson.parts) if p in (LITTLE, PHRASE)} - self.content
        for _ in range(self.MISTAKEN_TIMES):
            self.practise(lesson, self.MISTAKEN_LR)
        self.mistaken = [*self.mistaken, lesson][-self.MISTAKEN_ROOM:]
        return lesson

    def notice(self, lessons: Sequence[Lesson]) -> None:
        """Take in which of these words are little ones, and what the others for acts mean."""
        small = (LITTLE, PHRASE)
        heard = [(w, p, lesson) for lesson in lessons for w, p in zip(lesson.words, lesson.parts)]
        self.content |= {w for w, p, _ in heard if p not in small}
        self.little = (self.little | {w for w, p, _ in heard if p in small}) - self.content
        # Words for what is seen being done, where pointing left them without a meaning or with a wrong one
        for w, act in {w: lesson.act for w, p, lesson in heard if p == ACT}.items():
            if self.meaning(w) != act:
                self.told(w, act)

    def practise(self, lesson: Lesson, lr: float) -> int:
        """Work out one sentence, and learn from what was wrong or uncertain. Returns the mistakes."""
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
        wrong = 0
        for kind in ("?", lesson.kind):   # at first glance, and knowing what the sentence wants
            wrong += self.plays.practise(
                [self._word_cues(shape, i, kind) for i in open_], [lesson.parts[i] for i in open_], lr,
                [self._MAY_BE[sorts[i]] for i in open_],
            )
        short = self._in_short(shape, self._parts(shape, sorts, "?"))
        return wrong + self.wants.practise([self._sentence_cues(shape, short)], [lesson.kind], lr, [self._may_want(sorts, True) | {lesson.kind}])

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


@dataclass
class Reply:
    text: str
    kind: str                       # what the brain took the sentence to want
    thing: Optional[str] = None     # what it took it to be about
    simultaneous_count: int = 0


@dataclass
class _Question:
    kind: str                       # DESCRIBE, CONFIRM or IDENTIFY
    act: Optional[str] = None
    quality: Optional[str] = None


class Conversation:
    """Talk to a trained brain, one utterance at a time: `Conversation(model).say("is it hot ?")`."""

    NIGHT_LR = 0.01        # gentler than after days of lessons, since a talk teaches little that could push other things out

    def __init__(self, model: SpikingCorticalTransformer, listener: Listener):
        self.model, self.listener = model, listener
        self.start_over()

    def start_over(self) -> None:
        self.scene: List[str] = []                       # things in view, in the order they came up
        self.changed: Dict[str, List[str]] = {}          # what was said to be different about each
        self.last: Optional[str] = None                  # what "it" is
        self.question: Optional[_Question] = None        # what was asked last ("and the other one ?")
        self.puzzle: Optional[Tuple[str, List[str]]] = None   # a word it asked about, and the sentence it was in
        self._slots: Dict[Tuple[Any, ...], Any] = {}
        self._ties = 0
        self._before: Optional[Tuple[List[str], Dict[str, Any]]] = None   # the last sentence, and how things stood before it

    def sleep(self) -> None:
        """The day is over: what was in view is gone, and what was learned from it settles."""
        self.start_over()
        self.listener.sleep(lr=self.NIGHT_LR)

    # -- One utterance -------------------------------------------------------
    def say(self, text: str) -> Reply:
        """
        Answer. If the person says the last sentence again "in other words", it learns from the
        difference what the last one meant, and answers as if only the second had been said.
        """
        self._ties = 0
        words = tokenize_text(text.replace("!", "."))
        if tuple(words[:len(AGAIN)]) == AGAIN and self._before is not None:
            words = words[len(AGAIN) + (words[len(AGAIN):][:1] == [","]):]
            unclear, stood = self._before
            if any(w not in _STOPS for w in words):
                self.__dict__.update(copy.deepcopy(stood))
                self.listener.compare(unclear, words)
                text = " ".join(words)
        self._before = (words, {k: copy.deepcopy(self.__dict__[k]) for k in ("scene", "changed", "last", "question", "puzzle")})
        sentences: List[List[str]] = [[]]
        for token in tokenize_text(text.replace("!", ".")):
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

        if kind == DEFINE or (self.puzzle is not None and self._explains(words, sorts)):
            answer = self._be_told(words, parts, sorts)
            if answer is not None:
                return answer, DEFINE
        self.puzzle = None

        if kind == TELL and things and said:
            if all(self.listener.meaning(w) is None for w in said):
                return self._ask(said[0], words), kind
            return self._note(things[0], [self.listener.meaning(w) for w in said]), kind
        if kind == ADD and things:
            known = [t for t in things if t in self._nouns]
            if known:
                return " ".join(self._add(t) for t in known), kind
        if kind == REMOVE and things:
            # Others may be named too ("the cat took the apple"); what leaves was here, or at least is known
            return self._remove(min(things, key=lambda t: (t not in self.scene, t not in self._nouns))), kind
        act = next((m for m in self._meanings(words, parts, ACT) if m in ACTION_MODES), None)
        quality = next((m for m in self._meanings(words, parts, SAID) if m in _ATTR_TO_IDX), None)
        lacking = {CONFIRM: quality is None, DESCRIBE: act is None}.get(kind, False)
        if kind in (SAME, IDENTIFY) and things:   # "is the apple blicky ?" can pass for either
            lacking = any(parts[words.index(w)] != THING for w in unknown)
            if kind == IDENTIFY and not lacking and PICKS not in parts:
                # Nobody asks which one the apple is, so the word it did not know must matter
                unknown = [w for w, s in zip(words, sorts) if s == NEW][-1:]
                lacking = bool(unknown)
        if unknown and (lacking or not self._points(words, parts)):
            wanted = {CONFIRM: SAID, DESCRIBE: ACT}.get(kind, PICKS) if lacking else PICKS
            return self._ask(next((w for w in unknown if parts[words.index(w)] == wanted), unknown[0]), words), kind
        if kind == IDENTIFY and things and PICKS not in parts and self.question is not None:
            kind = SAME     # nobody asks which one the apple is: it is about the last question again
        if kind == SAME and self.question is not None:
            question = self.question
        elif kind == CONFIRM and quality is not None:
            question = _Question(CONFIRM, quality=quality)
        elif kind == IDENTIFY:
            question = _Question(IDENTIFY)
        elif act is not None:
            question = _Question(DESCRIBE, act=act)
        elif kind in (ADD, REMOVE, TELL, DEFINE):
            return LOST, kind
        else:
            question = _Question(DESCRIBE, act="look_see")
        return self._answer(question, words, parts), kind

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
        self.last = None
        return self._speak("gone", thing)

    def _note(self, thing: str, qualities: Sequence[Optional[str]]) -> str:
        qualities = [q for q in qualities if q in _ATTR_TO_IDX]
        if not qualities:
            return LOST
        if thing not in self._nouns:
            self.model.learn_from_description(thing, qualities)
        opposites = {ATTRIBUTE_WORDS[_OPP_MAP[i]] for q in qualities if (i := _ATTR_TO_IDX[q]) in _OPP_MAP}
        kept = [q for q in self.changed.get(thing, []) if q not in opposites and q not in qualities]
        self.changed[thing] = [*kept, *qualities]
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
        sense = _SENSED_BY[_HEAD_OF[question.quality]] if question.kind == CONFIRM else None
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
        # What comes to mind when sensing it that way decides; failing that, how strong the quality is
        q = _ATTR_TO_IDX[question.quality]
        opposite = ATTRIBUTE_WORDS[_OPP_MAP[q]] if q in _OPP_MAP else None
        changed = {*self.changed.get(thing, ())}
        thought = changed if changed & {question.quality, opposite} else {*res.thought_attributes}
        felt = res.wm_slots[res.attended_slot].sensory_profile
        if question.quality in thought:
            yes = True
        elif opposite is not None:
            yes = opposite not in thought and bool(felt[q] > felt[_ATTR_TO_IDX[opposite]])
        else:
            yes = bool(felt[q] > 0.5)
        if yes:
            return self._speak("yes", thing, question.quality)
        return self._speak("no_but", thing, opposite) if opposite is not None else self._speak("no", thing, question.quality)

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
                "content": sorted(ear.content), "heard": ear.heard,
                **{k: [[x.kind, x.words, x.parts, x.act] for x in kept] for k, kept in (("memories", ear.memories), ("mistaken", ear.mistaken))},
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
        ear.little, ear.content = set(meta["little"]), set(meta.get("content", ()))
        # Those saved before there were nights had the same lessons, but did not keep any of them
        ear.heard = meta.get("heard", 6000)
        kept = {k: [Lesson(kind, tuple(w), tuple(p), act) for kind, w, p, act in meta.get(k, ())] for k in ("memories", "mistaken")}
        ear.memories, ear.mistaken = kept["memories"] or build_lessons(ear.ROOM, meta["seed"]), kept["mistaken"]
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
    for word in ("next", "beside"):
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


def learn_to_converse(model: SpikingCorticalTransformer, seed: int = 0, n_lessons: int = 6000) -> Conversation:
    """Teach a brain that already knows words and objects to hold a conversation."""
    revisit_relations(model, seed)
    listener = Listener(model, seed)
    listener.learn(build_lessons(n_lessons, seed))
    for name, sentence in REPLIES.items():
        model.learn_reply(sentence, PLAN[name])
    return Conversation(model, listener)
