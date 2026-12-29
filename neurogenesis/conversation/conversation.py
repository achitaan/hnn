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

import copy
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Container, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.events import EVENT, OTHER, EventListener, Told, learn_events
from neurogenesis.conversation.lessons import (
    ACT, ADD, ALL, CONFIRM, COUNT, DEFINE, DEFINED, DESCRIBE, EITHER, IDENTIFY, KINDS, LESSONS, LITTLE, MEANS, PARTS, PHRASE, PICKS,
    PUT, REALLY, REMOVE, SAID, SAME, SENSE_VERBS, SIDE, TELL, THING, TURNS, WATCHING, WHERE, Lesson, build_lessons, lessons_on_doing, lessons_on_many,
    mix,
)
from neurogenesis.conversation.outcomes import GONE as GONE_OUTCOME
from neurogenesis.conversation.outcomes import OUTCOMES, STILL_THERE, Outcomes, learn_outcomes
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.language.childes import split_word
from neurogenesis.language.dictionary import Dictionary
from neurogenesis.language.grammar import SentenceCircuit
from neurogenesis.language.togetherness import Togetherness, described_alike
from neurogenesis.language.word_kinds import WordKinds
from neurogenesis.language.word_store import WordStore
from neurogenesis.speaking.lessons import SENSES
from neurogenesis.speaking.meaning import BE, DO, GONE, KNOWN, NAME, Fact, Message, Thing
from neurogenesis.speaking.meaning import NEW as NEW_THING
from neurogenesis.speaking.narrator import learn_to_speak
from neurogenesis.speaking.speaker import Speaker
from neurogenesis.shared.experience import FELT
from neurogenesis.shared.words import Meanings
from neurogenesis.transformer.episodes import ACTION_MODES, ParsedPrompt, build_reasoning_datasets, tokenize_text
from neurogenesis.transformer.spiking_transformer import (
    _ATTR_TO_IDX, _HEAD_OF, _OPP_MAP, MAX_WM_SLOTS, N_PLANS, POS_KEYS, REL_KEYS, SpikingCorticalTransformer, ThoughtGenerationResult,
)
from neurogenesis.transformer.word_learning import MEANINGS, NOT, build_word_lessons
from neurogenesis.word_forms.lessons import AGREEMENT, learn_word_forms
from neurogenesis.word_forms.word_forms import WordForms
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS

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
    "here": "here is the {n} .",
    "is_gone": "is the {n} gone ?",
    "stays": "okay , the {n} is still here .",
}
PLAN: Dict[str, int] = {name: N_PLANS + i for i, name in enumerate(REPLIES)}
_ACROSS = {"rel_left": "rel_right", "rel_right": "rel_left"}
LOST = "i do not understand ."
AGAIN = ("in", "other", "words")   # how a person says once more, differently, what was not understood
_SENSED_BY = {"visual": "look_see", "tactile": "touch_feel", "taste": "taste_bite", "acoustic": "listen_hear"}
STOPS = frozenset(".?!;")
_Prompt = Tuple[bool, Optional[Tuple[str, str]]]    # follow-up allowed, and any pending (thing, verb)
_OPPOSITE = {q: ATTRIBUTE_WORDS[_OPP_MAP[i]] if i in _OPP_MAP else None for q, i in _ATTR_TO_IDX.items()}
_CLASS = {THING: "<thing>", "quality": "<quality>", "act": "<act>", "place": "<place>", "relation": "<relation>", "side": "<side>", "not": "not"}
NEW = "<new>"
FELT_QUALITIES = tuple(w for w in ATTRIBUTE_WORDS if _HEAD_OF[w] != "visual")     # colours and the like rest on pictures
_ONE = tuple(e.base for e, _ in AGREEMENT)
MAX_EVENTS = 7          # told events that it keeps in mind


def spelled_out(text: str) -> str:
    """ "isn't it" is "is not it", "it's" is "it is", and so is "the bell's": somebody's own things are rarely talked about."""
    text = re.sub(r"\bwon't\b", "will not", text.lower().replace("\u2019", "'"))
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"(\w)n't\b", r"\1 not", text)
    text = re.sub(r"\blet's\b", "let us", text)
    text = re.sub(r"\bi'm\b", "i am", text)
    for short, long in (("re", "are"), ("ll", "will"), ("ve", "have"), ("d", "would"), ("s", "is")):
        text = re.sub(rf"(\w)'{short}\b", rf"\1 {long}", text)
    return text


class _Rephrasing(NamedTuple):
    """One explicit question correction, with shared words bound by position."""
    form: Tuple[str, ...]
    clearer: Tuple[str | int, ...]
    examples: Tuple[str, ...]


def _single_question(words: Sequence[str]) -> bool:
    return bool(words) and words[-1] == "?" and not STOPS.intersection(words[:-1])


def _question_form(words: Sequence[str], sorts: Sequence[Optional[str]]) -> Tuple[str, ...]:
    return tuple(_CLASS[s] if s in (THING, "quality") else w for w, s in zip(words, sorts))


class Listener:
    """
    What a sentence wants, and which part each word plays in it.

    With `word_kinds`, found by listening to real speech, a word that no lesson had is heard as the
    word it does know that is used most alike: "she sold the apple" as "she took the apple".
    """

    LR = (0.10, 0.01)      # from the first lesson to the last
    MISSED_DOING = 0.5     # and for verbs, to practise on what they do to things
    UNKNOWN = 0.2          # how often a content word is treated as unknown, to practise on what is around it
    MISSED = 0.1           # the same for little words
    MISSED_NAMING = 0.25   # and for those in phrases for things ("our apple", "the salty object")
    EXPLAINED = 0.8        # and for words being explained, which usually are unknown
    DAY_LR = 0.05          # for lessons spread over days, when nobody knows how many are still to come
    # Right after a question, by how much each of these has to be more likely than the same question about another thing
    EXPECTS: Dict[str, float] = {ADD: 2.0, WHERE: 2.0, COUNT: 2.0, DESCRIBE: 1.5, IDENTIFY: 1.0}
    ROOM = 300             # sentences it can keep in mind for the nights
    ALIKE = 0.5            # how alike an unfamiliar word must be used to a familiar one to be heard as that
    HEARD = 10             # and in how many uses, since a few say little about a word
    MISTAKEN_ROOM = 100    # and more for those it got wrong in a conversation, which are rare
    MISTAKEN_LR = 0.05
    MISTAKEN_TIMES = 5     # how often it goes over such a sentence at once
    INTERRUPTED = 0.3      # how often unknown little words come before a sentence, and half as often after it

    def __init__(self, model: SpikingCorticalTransformer, seed: int = 0, word_kinds: Optional[WordKinds] = None, outcomes: Optional[Outcomes] = None):
        self.model, self.outcomes = model, outcomes
        self.word_kinds = word_kinds
        self.literally = False      # whether to take every word as itself
        self.wanted: Optional[str] = None      # what the sentence is already known to want, for instance from `mind.gist`
        self._stand_ins: Dict[str, str] = {}
        self.rng = np.random.default_rng(seed + 3)
        backend = model.backend == "cpp"
        self.wants = Sorter(KINDS, seed + 1, n_cues=1024, use_cpp=backend)
        self.plays = Sorter(PARTS, seed + 2, n_cues=2048, use_cpp=backend)
        self.little: Set[str] = set()     # words that so far were only ever little ones
        self.other_names: Dict[str, str] = {}   # other people's names for things it knows (see `NameFinder`)
        self.content: Set[str] = set()    # words that ever were anything else
        self.memories: List[Lesson] = []  # sentences to dream of, an even sample of all it ever heard
        self.heard = 0                    # how many that were
        self.mistaken: List[Lesson] = []  # the latest it got wrong in a conversation
        self.rephrasings: List[_Rephrasing] = []
        self._nights = np.random.default_rng(seed + 4)
        self._meanings: Dict[str, Optional[str]] = {}
        self.meanings = Meanings()        # what words have to do with sensations; shared with other skills
        self.forms: Optional[WordForms] = None     # how words change ("apples", "touched"), if it learned that
        self._known_forms: Optional[Tuple[Tuple[int, ...], FrozenSet[Tuple[str, str]]]] = None

    def own_name(self, word: str) -> str:
        """The brain's own name for the thing, for a word that it knows only from overhearing others use it."""
        return self.other_names[word] if word in self.other_names and self._sort(word) == NEW else word

    def meaning(self, word: str) -> Optional[str]:
        """
        What the word evokes. The senses learned the plain describing words together with the objects;
        everything else was learned from pointing or by being told. Failing that, it may have been heard
        while comparing things or when something changed: then it means the same as the describing word
        that it is most like, or, if there is none, stands for itself.
        """
        if word in _ATTR_TO_IDX:
            return word
        if word not in self._meanings:
            self._meanings[word] = dict(self.model.hear([word])).get(word)
        if self._meanings[word] is None and word not in self.little and word not in self.model.sensory_brain.noun_word_to_slot:
            # Only consider content words from conversation lessons. A preposition
            # such as "of" can share the effect of the words beside it.
            if self.model.operations is not None and word in self.content:
                relation = self.model.operations.conversation_relation(word)
                if relation is not None:
                    return relation
            return self.meanings.like(word, FELT_QUALITIES) or (word if self.meanings.has_own(word) else None)
        return self._meanings[word]

    def told(self, word: str, meaning: str) -> None:
        if meaning in MEANINGS:
            self.model.learn_meaning(word, meaning)
        self.meanings.told(word, meaning)
        self._meanings.clear()
        self._known_forms = None
        self._stand_ins.clear()
        self.little.discard(word)

    def sort_of(self, word: str) -> Optional[str]:
        """Thing, quality, act, place, side, relation or "not"; None for little words, `NEW` for unheard ones."""
        return self._sort(self.heard_as(word))

    def _sort(self, word: str) -> Optional[str]:
        """The same for the word as it is, whatever other word it may be used like."""
        if word in self.little:    # also where it was once taken for a name, before it was corrected
            return None
        if word in self.model.sensory_brain.noun_word_to_slot:
            return THING
        meaning = self.meaning(word)
        if meaning in _ATTR_TO_IDX or meaning is not None and self.meanings.has_own(meaning):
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
        return None if meaning is not None or word in self.model.heard_words or not word.isalnum() or self._outcome(word) else NEW

    def _outcome(self, word: str) -> Optional[str]:
        """What happens to a thing when this is done to it, as far as the brain has seen."""
        return self.outcomes.after(word) if self.outcomes is not None else None

    def _could_be_a_form(self, word: str) -> bool:
        """Not a word of the lessons. "Squeezed", which it only watched being done, still tells how a thing feels, as "squeeze" does."""
        met = word in self.little or self.meaning(word) is not None or word in self.model.heard_words
        return self._sort(word) == NEW or not met and self._outcome(word) == STILL_THERE

    def _other_forms(self, words: Sequence[str]) -> List[Optional[Tuple[str, str]]]:
        """For each unheard word that is another form of a word it knows: which word, and what the form means."""
        if self.forms is None or not any(self._could_be_a_form(w) for w in words):
            return [None] * len(words)
        model = self.model
        size = (len(model.sensory_brain.noun_word_to_slot), len(model.heard_words), len(self.little))
        if self._known_forms is None or self._known_forms[0] != size:
            known = {(w, "many") for w in [*model.sensory_brain.noun_word_to_slot, *_ONE]}
            for w in {*model.heard_words, *_ATTR_TO_IDX}:
                sort = self._sort(w) if len(w) > 1 else None
                if sort == "act":
                    known |= {(w, m) for m in ("now", "before", "going on")}
                elif sort == "quality":
                    known.add((w, "most"))     # not "hotter": that compares, which it cannot do
            self._known_forms = (size, frozenset(known))
        found = [self.forms.recognise(w, self._known_forms[1]) for w in words]
        return [x if x is not None and (x[0] in _ONE or self._could_be_a_form(w)) else None for w, x in zip(words, found)]

    def plain(self, words: Sequence[str]) -> List[str]:
        """Use familiar word forms, then a demonstrated wording for a single question."""
        words = self._roots(words)
        if not self.rephrasings or not _single_question(words):
            return words
        form = _question_form(words, self.sorts_of(words))
        matches = [r for r in self.rephrasings if r.form == form]
        if len(matches) < 2 or len({r.clearer for r in matches}) != 1:
            return words
        # Repeating the same example cannot show which words can vary.
        if any(len(set(values)) < 2 for values in zip(*(r.examples for r in matches))):
            return words
        return [words[w] if isinstance(w, int) else w for w in matches[0].clearer]

    def _roots(self, words: Sequence[str]) -> List[str]:
        """
        The words, with unheard ones that are only another form of a word it knows ("apples", "touched",
        "softest") put back into that word. Where there are many of something, so are "are" and "were".
        """
        found = self._other_forms(words)
        several = any(x is not None and x[1] == "many" and x[0] not in _ONE for x in found)
        return [w if x is None or (x[0] in _ONE and not several) else x[0] for w, x in zip(words, found)]

    def _plain_lesson(self, lesson: Lesson) -> Lesson:
        """
        The same for a lesson, except for "looks", which lessons have often enough to be learned as it
        is, and little words that only happen to sound like a form ("a bit hot").
        """
        found = self._other_forms(lesson.words)
        return replace(lesson, words=tuple(
            x[0] if x is not None and (x[1] in ("going on", "many") or x[1] == "before" and p == ACT) else w for w, p, x in zip(lesson.words, lesson.parts, found)
        ))

    def heard_as(self, word: str) -> str:
        """
        The word itself if it was in a lesson or has a meaning, or if nothing is known about how it
        is used. Otherwise the little word that is used most like it, unless a word with a meaning is
        used even more like it: then it probably has a meaning too, which is worth asking about. So does
        a word that is used unlike any it knows: "all" is no "mine" and no "called".
        """
        if self.word_kinds is None or self.literally or not word.isalnum() or word in self.little or word in self.model.sensory_brain.noun_word_to_slot or self._outcome(word):
            return word
        if word not in self._stand_ins:
            alike = None
            if self.meaning(word) is None and word not in self.model.heard_words and len(self.word_kinds.uses.get(word, ())) >= self.HEARD:
                known = {*self.little, *self.model.sensory_brain.noun_word_to_slot, *_ATTR_TO_IDX, *self.model.heard_words}
                alike = self.word_kinds.most_alike(word, known, self.ALIKE)
            self._stand_ins[word] = alike if alike in self.little else word
        return self._stand_ins[word]

    def familiar(self, word: str) -> bool:
        """Whether it often heard the word, or one it is a form of, though it may not know what it means."""
        return self.word_kinds is not None and any(len(self.word_kinds.uses.get(w, ())) >= self.HEARD for w in (word, re.sub(r"(s|es|d|ed|ing)$", "", word)))

    def sorts_of(self, words: Sequence[str]) -> List[Optional[str]]:
        sorts = [self.sort_of(w) for w in words]
        for i, after in enumerate(sorts[1:]):
            if sorts[i] == "side" and after == "relation":     # "right next to"
                sorts[i] = None
        if NEW in sorts:
            known = [s == NEW and self.familiar(w) for w, s in zip(words, sorts)]
            if any(s == NEW and not k for s, k in zip(sorts, known)):
                # Next to a word it never came across, familiar ones are not what has to be explained
                sorts = [None if k else s for s, k in zip(sorts, known)]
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

    def _doing_cues(self, words: Sequence[str], shape: Sequence[str], parts: Sequence[str]) -> List[Tuple[str, ...]]:
        """What the verbs in it do to things, whichever verbs they are, and what is around them."""
        doing = {f"<{o}>" for o in OUTCOMES}
        marked = [f"<{o}>" if (s == NEW or not s.startswith("<")) and (o := self._outcome(w)) else s for w, s in zip(words, shape)]
        if not doing & {*marked}:
            return []
        short = self._in_short(marked, parts)
        framed = ["<start>", *short, "<end>"]
        order = [w for w in short if w in ("<one>", "not", "by", *doing)]
        return [
            *(("does_has", w) for w in short if w in doing),
            *(("does_pair", a, b) for a, b in zip(framed, framed[1:]) if {a, b} & doing),
            *(("does_three", a, b, c) for a, b, c in zip(framed, framed[1:], framed[2:]) if {a, b, c} & doing), ("does_order", *order[:6]),
        ]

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
        self.rephrasings.clear()
        self.little, self.content, self.memories, self.mistaken, self.heard = set(), set(), [], [], 0
        lessons = [self._plain_lesson(lesson) for lesson in lessons]
        self.notice(lessons)
        for lesson, lr in zip(lessons, np.geomspace(*self.LR, len(lessons))):
            self.practise(lesson, lr)
            self._remember(lesson)

    def spend_day(self, lessons: Sequence[Lesson]) -> None:
        """Learn from one day's sentences, on top of everything before. Without a `sleep` after it, a day about
        one kind of sentence pushes out the others: they share the synapses of the words they have in common."""
        lessons = [self._plain_lesson(lesson) for lesson in lessons]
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

    def _keep_question(self, words: Sequence[str], old: Sequence[Optional[str]],
                       again: Sequence[str], sorts: Sequence[Optional[str]]) -> None:
        """Some corrections explain a phrase without explaining any one word in it.
        Remember how a speaker rephrases it, never the answer or the scene.
        """
        if not _single_question(words) or not _single_question(again) or NEW in sorts:
            return
        form = _question_form(words, old)
        if NEW not in old and not any(r.form == form for r in self.rephrasings):
            return  # leave established wordings to the ordinary listener
        shared = [w for w, s in zip(words, old) if s in (THING, "quality")]
        other = [w for w, s in zip(again, sorts) if s in (THING, "quality")]
        if not shared or len(set(shared)) != len(shared) or sorted(shared) != sorted(other):
            return  # ambiguous reference, or a correction to what was asked about
        if old.count("not") != sorts.count("not"):
            return
        positions = {w: words.index(w) for w in shared}
        clearer = tuple(positions.get(w, w) for w in again)
        pair = _Rephrasing(form, clearer, tuple(shared))
        self.rephrasings = [*self.rephrasings, pair][-self.MISTAKEN_ROOM:]

    def compare(self, words: Sequence[str], again: Sequence[str]) -> Optional[Lesson]:
        """
        Learn from hearing the same thing twice, first in words that were not understood, then in others.
        It takes the first to have wanted the same, and every word in both to play the same part. The rest
        are little words, unless exactly one unknown word stands where the second has another: then
        that is what it means. Return a lesson only when the correction supplies roles and changes
        the reading. Even an unchanged reading may help explain a phrase on a later question.
        """
        words, again = self._roots(words), self._roots(again)
        kind, parts, sorts = self.understand(again)
        roles = {w: p for w, p in zip(again, parts) if p != LITTLE}
        if not roles:
            return None
        took, played, old = self.understand(words)
        self._keep_question(words, old, again, sorts)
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
        for w in dict.fromkeys(w for w, p, _ in heard if p == TURNS and self.meaning(w) != NOT):     # "false"
            self.told(w, NOT)

    def practise(self, lesson: Lesson, lr: float) -> int:
        """Work out one sentence, and learn from what was wrong or uncertain. Returns the mistakes."""
        lesson = self._interrupted(lesson)
        sorts = self.sorts_of(lesson.words)
        chance = {LITTLE: self.MISSED, PHRASE: self.MISSED_NAMING, DEFINED: self.EXPLAINED}
        new_thing = lesson.kind == TELL and lesson.words.count("and") == 1
        sorts = [
            NEW if not lesson.known and w.isalnum() and self.rng.random() < (
                self.EXPLAINED if new_thing and p == THING else self.MISSED_DOING if p == LITTLE and self._outcome(w) else chance.get(p, self.UNKNOWN)
            ) else s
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
        parts = self._parts(shape, sorts, "?")
        cues = self._sentence_cues(shape, self._in_short(shape, parts)) + self._doing_cues(lesson.words, shape, parts)
        may_want = self._may_want(sorts, True, lesson.words[-1] == "?", "it" in lesson.words) | {lesson.kind}
        return wrong + self.wants.practise([cues], [lesson.kind], lr, [may_want])

    def _interrupted(self, lesson: Lesson) -> Lesson:
        """People also say things that do not matter."""
        words, parts = list(lesson.words), list(lesson.parts)
        stop = [words.pop()] if words[-1] in STOPS else []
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

    def _could_ask_again(self, words: Sequence[str], sorts: Sequence[Optional[str]], kind: str, here: Container[str]) -> bool:
        """
        Whether it speaks of nothing but things in view. With a word for sensing in it, it is a question
        of its own, and with a word it does not know it is about that word ("is the dax hot ?").
        """
        if NEW in sorts or kind == DESCRIBE and "act" in sorts or any(s == THING and w not in here for w, s in zip(words, sorts)):
            return False
        if kind != ADD or THING not in sorts or self.outcomes is None:
            return True
        verb = self.outcomes.find_verb(words, {*self.model.sensory_brain.noun_word_to_slot})     # "the wolf devoured the mint ."
        return verb is None or self.outcomes.after(verb) is None and self._sort(verb) != NEW

    def _expected(self, kind: str, cues: Sequence[Tuple[str, ...]]) -> str:
        """After a question the same about another thing is likely, so less evidence for that will do."""
        (first, other), (second, same) = self.wants.sort([cues, cues], [frozenset({kind}), frozenset({SAME})])
        # In older sorters a strongly supported kind can fire before the allowed
        # kind is pushed. Its time tells us nothing about the other candidate.
        if first != kind or second != SAME:
            return kind
        steps = int(np.ceil((1.1 * (len(cues) + 1) + self.wants.MARGIN) / self.wants.PUSH))
        return SAME if (other - same) * steps * self.wants.PUSH < self.EXPECTS.get(kind, 0.0) else kind

    def understand(self, words: Sequence[str], puzzled: bool = True, here: Optional[Container[str]] = None) -> Tuple[str, List[str], List[Optional[str]]]:
        """
        (what the sentence wants, the part of each word, the sort of each word). `puzzled`: whether
        the meaning of some word was just asked for, so that the answer may leave the word out.
        `here`: the things in view, if a question was just answered, so that the next may be the same
        about another of them.
        """
        heard, words = words, [self.heard_as(w) for w in words]
        sorts = self.sorts_of(words)
        shape = self._shape(words, sorts)
        parts = self._parts(shape, sorts, "?")
        cues = self._sentence_cues(shape, self._in_short(shape, parts)) + self._doing_cues(heard, shape, parts)
        kind = self.wanted or self.wants.sort([cues], [self._may_want(sorts, puzzled, words[-1] == "?", "it" in words, self._does(words, sorts))])[0][0] or DESCRIBE
        if self.wanted is None and here is not None and kind in self.EXPECTS and self._could_ask_again(words, sorts, kind, here):
            kind = self._expected(kind, cues)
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
    act: Optional[str] = None       # in which way it is sensed, if that was said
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

    NIGHT_LR = 0.01        # gentler than after days of lessons, since a talk teaches little that could push other things out

    def __init__(
        self, model: SpikingCorticalTransformer, listener: Listener, events: Optional[EventListener] = None,
        words: Optional[WordStore] = None, speaker: Optional[Speaker] = None, together: Optional[Togetherness] = None,
        order: Optional[SentenceCircuit] = None, dictionary: Optional[Dictionary] = None,
    ):
        """
        `events`: understands who did what to whom. `words`: real words it knows from their
        descriptions; with them it can work out some words by itself. With a `speaker` it builds its
        own sentences; without one it answers in set phrases (`REPLIES`). `together`: which words are
        usually said together, and `order`: what usually comes next in a sentence, both for judging sentences.
        `dictionary`: a book it opens at words that it cannot work out, before it asks.
        """
        self.model, self.listener, self.events, self.words, self.speaker = model, listener, events, words, speaker
        self.together, self.order, self.dictionary = together, order, dictionary
        self.worked_out: Dict[str, str] = {}     # what it took such words to mean, until told otherwise
        self.start_over()

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Conversation":
        """A brain that can go its own way from here. What talking does not change is shared, since some of it is large."""
        ear = self.listener
        memo.update({id(x): x for x in (ear.word_kinds, ear.forms, ear.outcomes and ear.outcomes.which_is_verb, self.words, self.together, self.order, self.events and self.events.wants, self.events and self.events.plays,
                                        self.events and self.events.voice) if x is not None})
        new = object.__new__(type(self))
        memo[id(self)] = new
        for name, value in vars(self).items():
            setattr(new, name, copy.deepcopy(value, memo))
        return new

    @property
    def meanings(self) -> Meanings:
        """What words have to do with sensations, for every skill that uses it."""
        return self.listener.meanings

    @meanings.setter
    def meanings(self, meanings: Meanings) -> None:
        self.listener.meanings = meanings

    def start_over(self) -> None:
        self.scene: List[str] = []                       # things in view, in the order they came up
        self.changed: Dict[str, List[str]] = {}          # what was said to be different about each
        self.lacks: Dict[str, Set[str]] = {}             # what was said not to be so of each
        self.where: Dict[str, str] = {}                  # which thing was said to be on each side
        self.newcomer: Optional[str] = None              # a thing it was shown but does not know
        self.claim: Optional[_Claim] = None              # what was just said to be so
        self.last: Optional[str] = None                  # what "it" is
        self.just_asked = False                          # whether that was the last thing said
        self.question: Optional[_Question] = None        # what was asked last ("and the other one ?")
        self.wondering: Optional[Tuple[str, str]] = None      # a thing of which it asked whether it is gone, and the verb it did not know
        self._incoming: _Prompt = (False, None)          # prompt available to the current sentence
        self.puzzle: Optional[Tuple[str, List[str]]] = None   # a word it asked about, and the sentence it was in
        self.happened: List[Told] = []                   # who did what to whom, as far as it was told
        self._as_said: Dict[Tuple[str, ...], List[str]] = {}    # sentences of this utterance before `Listener.plain`
        self._slots: Dict[Tuple[Any, ...], Any] = {}
        self._ties = 0
        self._before: Optional[Tuple[List[str], Dict[str, Any]]] = None   # the last sentence, and how things stood before it

    def sleep(self) -> None:
        """The day is over: what was in view is gone, and what was learned from it settles."""
        self.start_over()
        self.listener.sleep(lr=self.NIGHT_LR)

    # -- One utterance -------------------------------------------------------
    _STANDING = ("scene", "changed", "lacks", "where", "last", "question", "puzzle", "happened", "claim", "newcomer", "wondering", "just_asked")     # what a correction takes back

    def say(self, text: str) -> Reply:
        """
        Answer. If the person says the last sentence again "in other words", it learns from the
        difference what the last one meant, and answers as if only the second had been said.
        """
        self._ties = 0
        words = [self.listener.own_name(w) for w in tokenize_text(spelled_out(text).replace("!", "."))]
        if tuple(words[:len(AGAIN)]) == AGAIN and self._before is not None:
            words = words[len(AGAIN) + (words[len(AGAIN):][:1] == [","]):]
            unclear, stood = self._before
            if any(w not in STOPS for w in words):
                self.__dict__.update(copy.deepcopy(stood))
                self.listener.compare(unclear, words)
        # A skill may answer the whole utterance without ever reaching _react.
        self._incoming = self._begin_turn(words)
        try:
            return self._reply(words)
        finally:
            self._incoming = (False, None)

    def begin_turn(self, words: Sequence[str]) -> None:
        """Another skill is answering. Save this turn for correction and dismiss the pending question."""
        self._begin_turn(words)

    def _begin_turn(self, words: Sequence[str]) -> _Prompt:
        self._before = (list(words), {k: copy.deepcopy(self.__dict__[k]) for k in self._STANDING})
        return self._take_prompt()

    def _take_prompt(self) -> _Prompt:
        prompt = self.just_asked, self.wondering
        self.just_asked, self.wondering = False, None
        return prompt

    def takes(self, text: str) -> bool:
        """Whether this is meant for something else than talk that the brain can do; see `mind.Mind`."""
        return False

    @staticmethod
    def _sentences(words: Sequence[str]) -> List[List[str]]:
        sentences: List[List[str]] = [[]]
        for word in words:
            sentences[-1].append(word)
            if word in STOPS:
                sentences.append([])
        return [words for words in sentences if any(w not in STOPS for w in words)]

    def comes_to(self, words: Sequence[str]) -> List[Tuple[str, List[Tuple[str, str]]]]:
        """What it would take these words to want, and the meanings that matter in them. Changes nothing."""
        out = []
        for sentence in self._sentences(words):
            sentence = self.listener.plain(sentence)
            kind, parts, _ = self.listener.understand(sentence, self.puzzle is not None)
            out.append((kind, [(p, w if p == THING else self.listener.meaning(w) or w) for w, p in zip(sentence, parts) if p != LITTLE]))
        return out

    def _reply(self, words: Sequence[str]) -> Reply:
        said, kind = [], DESCRIBE
        sentences = self._sentences(words)
        plain = [self.listener.plain(words) for words in sentences]
        self._as_said = {tuple(p): words for p, words in zip(plain, sentences)}
        sentences = plain
        for i, words in enumerate(sentences):
            if i:
                self._incoming = self._take_prompt()
            word = self._word_explained_next(*sentences[i:i + 2]) if i + 1 < len(sentences) else None
            if word is not None:
                self.puzzle = (word, [])
            else:
                reply, kind = self._take_in(words)
                said.append(reply)
        return Reply(" ".join(s for s in said if s), kind, self.last, self._ties)

    def _take_in(self, words: List[str]) -> Tuple[str, str]:
        """One sentence of an utterance; see `mind.recalling.Recall`."""
        return self._respond(words)

    def _respond(self, words: List[str]) -> Tuple[str, str]:
        """What it says, and what it took the sentence to want."""
        puzzle = self.puzzle
        reply = self._react(words)
        if reply[0] == LOST and any(self.listener.heard_as(w) != w for w in words):
            # Hearing an unfamiliar word as one it knows led nowhere, so take it as the unknown word it is
            self.puzzle, self.listener.literally = puzzle, True
            try:
                reply = self._react(words)
            finally:
                self.listener.literally = False
        return reply

    def _react(self, words: List[str]) -> Tuple[str, str]:
        (asked, wondering), self._incoming = self._incoming, (False, None)
        kind, parts, sorts = self.listener.understand(words, self.puzzle is not None, self.scene if asked else None)
        things = [w for w, p in zip(words, parts) if p == THING]
        said = [w for w, p in zip(words, parts) if p == SAID]
        if wondering is not None and words[0] in ("yes", "no"):
            return self._hear_if_gone(*wondering, words[0] == "yes"), REMOVE if words[0] == "yes" else ADD
        if not (kind == TELL and said) and (verb := self._unknown_doing(words, kind, things)) is not None:
            before = self.happened
            if self.events is not None:
                self._about_events(words, more=True)     # whoever did it, that is worth remembering
            done_to = [told.done_to for told in self.happened[-1:] if self.happened is not before]
            thing = next(t for t in [*done_to, *things] if t in self.scene)
            self.wondering, self.puzzle, self.last = (thing, verb), None, thing
            return self._speak("is_gone", thing), kind
        unknown = [w for w, s, p in zip(words, sorts, parts) if s == NEW and p != LITTLE]

        claim, self.claim = self.claim, None
        newcomer, self.newcomer = self.newcomer, None
        qualities = [m for w, s in zip(words, sorts) if s == "quality" and (m := self.listener.meaning(w)) is not None]
        if newcomer is not None and qualities and words[-1] != "?" and not {THING, NEW} & {*sorts}:
            self.puzzle = None
            return self._note(newcomer, qualities), TELL     # "there is a dax . it is cold and hard ."
        if kind == REALLY and not (self.events is not None and self.events.reminds(words, self.happened)):     # "so what was eaten ?"
            return self._is_it_so(claim), kind

        if kind == DEFINE or (self.puzzle is not None and self._explains(words, sorts)):
            answer = self._be_told(words, parts, sorts)
            if answer is not None:
                return answer, DEFINE
        self.puzzle = None
        if self.events is not None:
            answer = self._about_events(words, more=bool(things) and (kind == REMOVE or kind == DESCRIBE and "act" in sorts))
            if answer is not None:
                return answer
        for w, s, p in zip(words, sorts, parts):
            # A new word can be a name instead, unless that leaves the sentence without anything said or asked
            name = p == THING and (kind in (ADD, REMOVE) or "quality" in sorts or "act" in sorts)
            # Nor does it look up a word it often hears if there is another quality: "all of a sudden the ice is hot"
            idle = "quality" in sorts and self.listener.familiar(w)
            if s == NEW and kind != DEFINE and not name and not idle and self._work_out(w):
                reply, kind = self._respond(words)
                return f"i think {w} means {self.worked_out[w]} . {reply}", kind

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
            # "All of a sudden the ice is hot": it is more likely something it knows that changes than a new word
            thing = min(things, key=lambda t: t not in self._nouns)
            quality, turned = (has[0], False) if has else (lacks[0], True)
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
        quality = next((m for m in self._meanings(words, parts, SAID) if m in _ATTR_TO_IDX or self.meanings.has_own(m)), None)
        lacking = {CONFIRM: quality is None, EITHER: quality is None, COUNT: quality is None, ALL: quality is None, DESCRIBE: act is None}.get(kind, False)
        if kind == SAME and self.listener.outcomes is not None:     # "how does the coin compare ?" is clear enough without knowing what comparing is
            unknown = [w for w in unknown if not self.listener.familiar(w)]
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
            kind = DESCRIBE     # and with no question before it, it is about what the apple is like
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
            question = _Question(DESCRIBE)
        answer = self._answer(question, words, parts)
        side = next((s for s, t in self.where.items() if t == self.last), None)
        if kind == WHERE and side is not None:
            answer = self._speak("on_left" if side == "rel_left" else "on_right", self.where[side])
        return answer, kind

    # -- What was done to a thing -------------------------------------------------
    def _unknown_doing(self, words: Sequence[str], kind: str, things: Sequence[str]) -> Optional[str]:
        """The verb, if something was done to a thing in view that the brain knows nothing about, so that the thing may be gone or not."""
        outcomes, ear = self.listener.outcomes, self.listener
        if outcomes is None or kind not in (ADD, REMOVE, TELL) or words[-1] == "?" or not {*things} & {*self.scene}:
            return None
        verb = outcomes.find_verb(words, {*self._nouns})
        if verb is None or outcomes.after(verb) is not None or ear._sort(verb) != NEW:
            return None
        return verb

    def _hear_if_gone(self, thing: str, verb: str, gone: bool) -> str:
        self.listener.outcomes.be_told(verb, GONE_OUTCOME if gone else STILL_THERE)
        if gone:
            return self._remove(thing)
        self.last = thing
        return self._speak("stays", thing)

    def _about_events(self, words: List[str], more: bool) -> Optional[Tuple[str, str]]:
        """
        Remember what is said to happen and answer who did it, or whom it was done to; None if it is about
        something else. `more`: something leaves or is sensed, so there is more to say about it if a person does it.
        """
        # "bit" and "bitten" tell who did it, which "bite" does not
        words = [w if w in self._nouns else said for w, said in zip(words, self._as_said.get(tuple(words), words))]
        self.events.nouns.update(self._nouns)
        wants = self.events.wants_what(words, self.happened)
        if wants == OTHER:
            return None
        if wants == EVENT:
            told = self.events.understand(words)
            if told is None:
                return None
            self.happened = [*self.happened, told][-MAX_EVENTS:]
            if more and told.doer not in self._nouns:     # "the boy ate the apple": then the apple is gone as well
                return None
            for thing in (told.done_to, told.doer):
                if thing in self._nouns:
                    self._add(thing)
            return self._say_name("see", told.doer), EVENT
        if not self.events.content(words) and any(self.listener.sort_of(w) in ("quality", "act", "place", "relation") for w in words):
            return None                # "what does the bell feel like ?" is built like "what does the bell kick ?"
        one = self.events.answer(words, wants, self.happened)
        if one is None:
            return None
        self.last = one if one in self._nouns else self.last
        return self._say_name("name", one), wants

    def _say_name(self, reply: str, name: str) -> str:
        """Speak about somebody. People are not among the things it learned to name, so there the reply is filled in."""
        return self._speak(reply, name) if name in self._nouns else REPLIES[reply].format(n=name)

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
    @staticmethod
    def name(thing: str) -> str:
        """The word for a thing in `scene`; there they are the same."""
        return thing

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

    def _work_out(self, word: str) -> bool:
        """
        Take a new word to mean the quality that comes to mind with it, if there is exactly one, else
        the one that the dictionary gives. The brain says so, since a description can mislead;
        "scarlet means hot" would put it right. Once looked up, the word is its own.
        """
        if not (word.isascii() and word.isalpha()):
            return False
        qualities = [w for w in self.words.describe([word])[0] if w in _ATTR_TO_IDX] if self.words is not None else []
        meaning = qualities[0] if len(qualities) == 1 else None
        if meaning is None and self.dictionary is not None:
            meaning = self.dictionary.quality(word, _OPPOSITE)
        if meaning is None:
            return False
        self.listener.told(word, meaning)
        self.worked_out[word] = meaning
        return True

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
            new = [w for w, s in zip(words, sorts) if s == NEW][:1] or [w for w in words if w in self.worked_out][:1]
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
        self.worked_out.pop(word, None)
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

    def _point(self, words: Sequence[str], parts: Sequence[str], act: str) -> Optional[Tuple[List[str], ParsedPrompt]]:
        """The things to choose from, and what the sentence says about which one is meant; None if there is nothing."""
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
            return None
        if not cues and not negated and place is None:
            anchor = named or self.last
            place = POS_KEYS[min(scene.index(anchor), 3)] if anchor in scene else "pos_last"
        return scene, ParsedPrompt(
            raw_text=" ".join(words), tokens=list(words), scene_entities=list(scene), entity_explicit_attrs={},
            query_cues=cues, position_cue=place, action_mode=act, action_word="",
            negated_cues=negated, relation_cue=relation, query_tokens=list(words),
        )

    def _think(self, scene: Sequence[str], parsed: ParsedPrompt, max_words: int) -> ThoughtGenerationResult:
        res = self.model._think_and_generate_with_slots(parsed.raw_text, parsed, self._in_mind(scene), max_gen_tokens=max_words)
        self._ties += res.simultaneous_count
        return res

    def _answer(self, question: _Question, words: Sequence[str], parts: Sequence[str]) -> str:
        sense = self._sensed_by(question.quality) if question.kind in (CONFIRM, EITHER) else None
        pointed = self._point(words, parts, question.act or sense or "look_see")
        if pointed is None:
            return LOST
        scene, parsed = pointed
        res = self._think(scene, parsed, 13 if question.kind == DESCRIBE and self.speaker is None else 0)
        thing = self.last = scene[res.attended_slot]
        self.question, self.just_asked = question, question.kind != IDENTIFY
        if question.kind == DESCRIBE:
            if self.speaker is not None and res.thought_attributes:
                # The qualities belong to the thing whose name came to mind, now and then not the one in that place
                about = res.attended_entity if res.attended_entity in scene else thing
                told = self.changed.get(about) if question.act is None else None      # asked for nothing in particular
                return self._describe(about, question.act, told[-2:]) if told else self._describe(about, question.act or "look_see", res.thought_attributes[:2])
            return " ".join(res.generated_tokens)
        if question.kind == IDENTIFY:
            return self._speak("name", thing)
        quality = question.quality
        if question.kind == EITHER:
            slot = res.wm_slots[res.attended_slot]
            has = [self._has(thing, q, res, slot) for q in (quality, question.other)]
            felt = [slot.sensory_profile[_ATTR_TO_IDX[q]] if q in _ATTR_TO_IDX else self._feels(q, slot) for q in (quality, question.other)]
            return self._speak("is", thing, question.other if (has[1], felt[1]) > (has[0], felt[0]) else quality)
        if self._has(thing, quality, res, res.wm_slots[res.attended_slot]):
            return self._speak("no_but" if question.turned else "yes", thing, quality)
        if question.turned:
            return self._speak("yes_not", thing, quality)
        opposite = self._opposite(quality)
        return self._speak("no_but", thing, opposite) if opposite is not None else self._speak("no", thing, quality)

    @staticmethod
    def _opposite(quality: str) -> Optional[str]:
        q = _ATTR_TO_IDX.get(quality)       # None for a word that only its own feeling explains
        return ATTRIBUTE_WORDS[_OPP_MAP[q]] if q in _OPP_MAP else None

    def _has(self, thing: str, quality: str, res: Any, slot: Any) -> bool:
        """What comes to mind when sensing it that way decides; failing that, how strong the quality is."""
        if quality in self.lacks.get(thing, ()):
            return False
        if quality not in _ATTR_TO_IDX:     # there is no other word for it: only how it feels can tell
            return self._feels(quality, slot) > 0
        opposite = self._opposite(quality)
        changed = {*self.changed.get(thing, ())}
        thought = changed if changed & {quality, opposite} else {*res.thought_attributes}
        felt = slot.sensory_profile
        if quality in thought:
            return True
        if opposite is not None:
            return opposite not in thought and bool(felt[_ATTR_TO_IDX[quality]] > felt[_ATTR_TO_IDX[opposite]])
        return bool(felt[_ATTR_TO_IDX[quality]] > 0.5)

    def _feels(self, quality: str, slot: Any) -> float:
        """How well a word fits what the thing feels like; 0 if it can not tell."""
        felt = [getattr(slot, f"imagined_{s}") for s, _ in FELT]
        return 0.0 if any(f is None for f in felt) else self.meanings.fits_felt(quality, np.concatenate(felt))

    def _count(self, quality: str, kind: str) -> str:
        """Turn to each thing in view, judge it, and keep the tally."""
        if not self.scene:
            return LOST
        having = []
        for thing in self.scene:
            parsed = ParsedPrompt(
                raw_text=thing, tokens=[thing], scene_entities=[thing], entity_explicit_attrs={}, query_cues=[],
                position_cue="pos_0", action_mode=self._sensed_by(quality), action_word="", negated_cues=[],
                relation_cue=None, query_tokens=[thing],
            )
            res = self._think([thing], parsed, 0)
            if self._has(thing, quality, res, res.wm_slots[0]):
                having.append(thing)
        if kind == ALL:
            return self._speak("all" if len(having) == len(self.scene) else "not_all", self.scene[0], quality)
        return self._speak(f"count_{len(having)}", self.scene[0], quality)

    def _describe(self, thing: str, act: Optional[str], qualities: Sequence[str]) -> str:
        """In its own words, what a thing is like."""
        assert self.speaker is not None
        thing = self.name(thing)
        if act == "safety_check":
            return self.speaker.say(Message((Thing(thing),), (Fact(BE, 0, tuple(qualities)),), "no" if "hazard" in qualities else "yes"))
        way = SENSE_VERBS.get(act or "")
        return self.speaker.say(Message((Thing(thing),), (Fact(BE, 0, tuple(qualities), way if way and qualities[0] in SENSES[way] else None),)))

    def _sensed_by(self, quality: str) -> str:
        """What one does to find out about a quality."""
        if quality in _HEAD_OF:
            return _SENSED_BY[_HEAD_OF[quality]]
        ends = np.cumsum([n for _, n in FELT])
        return ("touch_feel", "taste_bite", "listen_hear")[int(np.searchsorted(ends, self.meanings.about(quality)[0], side="right"))]

    def _speak(self, reply: str, thing: str, quality: Optional[str] = None) -> str:
        if quality is not None and quality not in _ATTR_TO_IDX:     # it can hear such a word, but has not learned to say it
            return REPLIES[reply].format(n=self.name(thing), q=quality)
        if self.speaker is not None:
            is_so = Fact(BE, 0, (quality,) if quality else (), no=reply in ("no", "yes_not", "noted_not"))
            message = {
                "see": (NEW_THING, Fact(DO, 0, (), "see"), None), "name": (KNOWN, Fact(NAME), None), "gone": (KNOWN, Fact(GONE), "okay"),
                "yes": (KNOWN, is_so, "yes"), "no_but": (KNOWN, is_so, "no"), "no": (KNOWN, is_so, "no"), "noted": (KNOWN, is_so, "okay"),
                "is": (KNOWN, is_so, None), "yes_not": (KNOWN, is_so, "yes"), "noted_not": (KNOWN, is_so, "okay"),
            }.get(reply)
            if message is not None:      # it has no sentences of its own yet for how many there are and on which side
                how, fact, first = message
                return self.speaker.say(Message((Thing(self.name(thing), 1, how),), (fact,), first))
        q = _ATTR_TO_IDX[quality] if quality else 0
        words, _, (_, _, ties), _ = self.model._speak(PLAN[reply], self._nouns[thing], q, q)
        self._ties += ties
        return " ".join(words)

    # -- Judging sentences ------------------------------------------------------------
    # How far two sentences usually are apart in each respect, so that all count about the same
    _APART = {"places": 0.4, "order": 2.0, "together": 0.14, "described": 7.0}

    def judge(self, sentences: Sequence[str]) -> Optional[List[float]]:
        """
        How much each sentence sounds like something people say: whether its words stand in their usual
        places and come when expected, are usually said together, and are described alike. None if it
        knows about none of that.
        """
        heard = [[part for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower()) for part in split_word(w)] for s in sentences]
        ear = self.listener
        scores: List[np.ndarray] = []
        if ear.word_kinds is not None:
            # Half as much next to word order, which tells much the same with more care
            scores.append(np.array(ear.word_kinds.at_home(heard)) / self._APART["places"] / (1 if self.order is None else 2))
        if self.order is not None:
            scores.append(-self.order.wrongness([re.findall(r"[a-z0-9_]+(?:'[a-z]+)?|[.,?;!]", s.lower()) for s in sentences]) / self._APART["order"])
        if self.together is not None:
            scores.append(np.array([self.together.together(u) for u in heard]) / self._APART["together"])
        if self.words is not None:
            scores.append(np.array(described_alike(self.words, heard)) / self._APART["described"])
        return [float(x) for x in sum(scores)] if scores else None

    # -- Saving ---------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Save the brain at `path`, and next to it what it learned about conversations."""
        path = Path(path)
        self.model.save_checkpoint(path)
        ear = self.listener
        forms = {"forms": ear.forms.sorter.net.syn_weight} if ear.forms is not None else {}
        if ear.word_kinds is not None:
            ear.word_kinds.save(path.with_suffix(".kinds.npz"))
        np.savez_compressed(
            path.with_suffix(".talk.npz"), wants=ear.wants.net.syn_weight, plays=ear.plays.net.syn_weight, **forms,
            meta_json=json.dumps({
                "seed": ear.wants.seed - 1, "wants": ear.wants.state(), "plays": ear.plays.state(), "little": sorted(ear.little),
                "content": sorted(ear.content), "heard": ear.heard, "rephrasings": ear.rephrasings,
                **{k: [[x.kind, x.words, x.parts, x.act, x.known, x.doing] for x in kept] for k, kept in (("memories", ear.memories), ("mistaken", ear.mistaken))},
                "forms": ear.forms.state() if ear.forms is not None else None,
                "events": self.events.state() if self.events is not None else None,
                "outcomes": ear.outcomes.state() if ear.outcomes is not None else None,
                "other_names": ear.other_names, "worked_out": self.worked_out,
            }),
            **({"outcomes": ear.outcomes.circuit.net.syn_weight, "outcome_places": ear.outcomes.which_is_verb.net.syn_weight} if ear.outcomes else {}),
            **({"event_wants": self.events.wants.net.syn_weight, "event_plays": self.events.plays.net.syn_weight,
                "event_voice": self.events.voice.net.syn_weight} if self.events else {}),
            **ear.meanings.state(),
        )
        if self.words is not None:
            self.words.save(path.with_suffix(".words.npz"))
        if self.together is not None:
            self.together.save(path.with_suffix(".together.npz"))
        if self.order is not None:
            self.order.save(path.with_suffix(".order.npz"))
        if self.speaker is not None:
            self.speaker.save(path.with_suffix(".speech.npz"))

    @classmethod
    def load(cls, path: str | Path, use_cpp: bool = True, dictionary: Optional[Dictionary] = None) -> "Conversation":
        path = Path(path)
        model = SpikingCorticalTransformer.load_checkpoint(path, use_cpp=use_cpp)
        data = np.load(path.with_suffix(".talk.npz"), allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        ear = Listener(model, meta["seed"])
        ear.wants.restore(meta["wants"], data["wants"])
        ear.plays.restore(meta["plays"], data["plays"])
        ear.little, ear.content = set(meta["little"]), set(meta.get("content", ()))
        kinds = path.with_suffix(".kinds.npz")
        if kinds.exists():
            ear.word_kinds = WordKinds.load(kinds, use_cpp)
        ear.other_names = dict(meta.get("other_names", {}))
        if meta.get("forms"):
            ear.forms = WordForms.restore(meta["forms"], data["forms"], use_cpp=use_cpp)
        kept = {k: [Lesson(kind, tuple(w), tuple(p), *rest) for kind, w, p, *rest in meta.get(k, ())] for k in ("memories", "mistaken")}
        # Those saved before there were nights had much the same lessons, but did not keep any of them
        ear.heard = meta.get("heard", 6000)
        ear.memories = kept["memories"] or [ear._plain_lesson(x) for x in build_lessons(ear.ROOM, meta["seed"])]
        ear.mistaken = kept["mistaken"]
        ear.rephrasings = [_Rephrasing(tuple(f), tuple(c), tuple(x)) for f, c, x in meta.get("rephrasings", ())]
        ear.meanings = Meanings.restore(data)
        if meta.get("outcomes"):       # nor about what verbs do to things
            ear.outcomes = Outcomes(meta["outcomes"]["seed"], use_cpp)
            ear.outcomes.restore(meta["outcomes"], data["outcomes"], data["outcome_places"])
        events = None
        if meta.get("events"):         # not in brains saved before they learned about events
            events = EventListener(model.sensory_brain.noun_word_to_slot, meta["events"]["seed"], use_cpp)
            events.restore(meta["events"], data["event_wants"], data["event_plays"], data["event_voice"])
        words = path.with_suffix(".words.npz")
        speech, together, order = (path.with_suffix(f".{x}.npz") for x in ("speech", "together", "order"))
        talk = cls(
            model, ear, events, WordStore.load(words, use_cpp=use_cpp) if words.exists() else None,
            Speaker.load(speech, ear.meaning, use_cpp) if speech.exists() else None,
            Togetherness.load(together) if together.exists() else None,
            SentenceCircuit.load(order, use_cpp=use_cpp) if order.exists() else None, dictionary,
        )
        talk.worked_out = meta.get("worked_out", {})
        return talk


def revisit_relations(model: SpikingCorticalTransformer, seed: int, n: int = 160) -> List[str]:
    """
    Some brains leave their first lessons with a wrong idea of "next" or "other", which in scenes of
    two things can pass for "not". Each such word that keeps leading to the wrong thing is
    learned again from pointing, among more things. Returns the words learned again.
    """
    # The fixed-list refresher cannot teach an operation. It would reward a
    # position that often happens to be correct, such as the middle of three.
    if model.operations is not None:
        return []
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
                if model.learn_words(x, lr, frozenset(tokenize_text(x.question)) - {word}):
                    raise AssertionError(f"simultaneous spikes while revisiting {word}")
    return again


def learn_to_converse(
    model: SpikingCorticalTransformer, seed: int = 0, n_lessons: int = 24_000, word_kinds: Optional[WordKinds] = None, words: Optional[WordStore] = None,
    own_sentences: bool = False, together: Optional[Togetherness] = None,
    order: Optional[SentenceCircuit] = None, without: Sequence[str] = (), watches_verbs: bool = False,
) -> Conversation:
    """
    Teach a brain that already knows words and objects to hold a conversation. `word_kinds`, `together`,
    `order` and `words` are what it knows from listening to real speech and from a dictionary. With `own_sentences` it learns to
    build its replies itself. `without` leaves skills out, to see what each is worth: "word forms", "events".
    `watches_verbs`: also learn what verbs do to things (`outcomes`). Off, since it gained nothing in
    whole conversations; it needs lessons of its own, so a brain has to be raised with it.
    """
    revisit_relations(model, seed)
    listener = Listener(model, seed, word_kinds, learn_outcomes(seed, use_cpp=model.backend == "cpp") if watches_verbs else None)
    if "word forms" not in without:
        listener.forms = learn_word_forms(seed, use_cpp=model.backend == "cpp")
    if watches_verbs:
        n_lessons = n_lessons * 7 // 6
    lessons = build_lessons(n_lessons, seed, {k: v for k, v in (WATCHING if watches_verbs else LESSONS).items() if k != "doing" or listener.forms is not None})
    listener.learn(mix(lessons, lessons_on_many(n_lessons // 32, seed)) if listener.forms is not None else lessons)
    if listener.outcomes is not None:
        listener.outcomes.learn_places([(x.words, x.doing) for x in lessons_on_doing(3000, seed)], frozenset(CORE_CONCEPTS))
    for name, sentence in REPLIES.items():
        model.learn_reply(sentence, PLAN[name])
    events = None if "events" in without else learn_events(tuple(model.sensory_brain.noun_word_to_slot), seed, use_cpp=model.backend == "cpp")
    return Conversation(model, listener, events, words, learn_to_speak(model, seed) if own_sentences else None, together, order)
