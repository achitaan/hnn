"""
Talking with the `GroundedBrain` about what it sees, feels and watches, and about what it is told.

What a sentence wants and which part each word plays, it finds out like the talking brain of
PR 14: `Ear` is that brain's `Listener` with its two spiking circuits and most of its lessons, but the
words now mean what they evoke in the senses. It learns a few things more before it can talk:

  - words for places in a row and for numbers, from rows of things that somebody points at and counts
  - that "not" turns things around: with it, the other words do not fit what there is to see
  - whom a question about a film asks for, from hearing others ask and answer with a name
  - how sure to be before it says yes, from being told when it was wrong
  - to answer (`voice.py`)

`Talk` keeps what is in view, what was said about it and what it was told, and answers. What it is
told it imagines: the cells fire that usually fire with those words. So it can be asked about
that in the same way as about what it sees. What to do for each kind of sentence is a fixed list,
as in PR 14.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.conversation import NEW, Listener, _CLASS
from neurogenesis.conversation.lessons import (
    ACT, ADD, CONFIRM, DEFINE, DEFINED, DESCRIBE, IDENTIFY, LITTLE, MEANS, PHRASE, PICKS, REMOVE, SAID, SAME, SENSE_VERBS, TELL, THING as NOUN, Lesson,
)
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.grounding.brain import FIRST, ROLES, SECOND, GroundedBrain
from neurogenesis.grounding.judging import LEVELS, WordCells
from neurogenesis.grounding.meaning import Meanings
from neurogenesis.grounding.senses import MOVE, THING, WHERE, Cells
from neurogenesis.grounding.sentences import Teacher, does, doing, done, withheld
from neurogenesis.grounding.talking_lessons import (
    ALL_KINDS, ALL_PARTS, ASKED, COUNT, DENIES, DOING, EITHER, EVENT, EVERY, HAPPENS, KINDS, MORE_KINDS, ORDER_WORDS, REALLY, SO, WAY, WHERE_IS, WHO, _GOES, _PART, asked,
    did, talking_lessons, verb_slots,
)
from neurogenesis.grounding.voice import END, Message, Voice
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.world.everyday_world import ACTING, ADJECTIVES, GOING, PATHS, PLACES, STAYING, Scene, Thing

APART = "~"                      # marks a word that is not used in its more usual meaning
GROUP = "group"                  # the sense for how many there are and which of them is meant
NOT, NUMBER, ORDER = "not", "number", "order"
_STOPS = frozenset(".?!;")
_MARKS = {**_CLASS, WHERE: "<where>", MOVE: "<how>", NUMBER: "<number>", ORDER: "<place>"}
NUMBERS = ("one", "two", "three", "four")
MOST = 4                         # things that it counts at a glance


def group_cells(n: int, at: Optional[int] = None, known: Optional[int] = None) -> np.ndarray:
    """
    Which cells fire for a row of `n` things (or for `n` of them being meant) with the one `at` this
    place pointed at: for each number, each place from the front, the end, and for "not the one just talked of".
    """
    out = np.zeros(2 * MOST + 2, np.float32)
    if at is None:
        out[min(n, MOST) - 1] = 1
    else:
        out[MOST + min(at, MOST - 1)] = 1
        out[2 * MOST] = at == n - 1
        out[2 * MOST + 1] = known is not None and known != at
    return out


def spelled_out(text: str) -> str:
    """ "Isn't it" is "is not it", "it's" is "it is"."""
    text = text.lower().replace("\u2019", "'")
    for short, long in ((r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"n't\b", " not"), (r"\b(it|that|what|there|here|he|she|who|where|which)'s\b", r"\1 is")):
        text = re.sub(short, long, text)
    return text


class Council:
    """
    Three `Sorter`s that learn from the same lessons, each missing other cues now and then, and vote. What one
    of them makes of a wording that it never heard is partly luck; that two are wrong in the same way is rarer.
    """
    SIZE = 3

    def __init__(self, kinds: Sequence[str], seed: int, n_cues: int = 512):
        self.members = [Sorter(kinds, seed + 100 * k, n_cues=n_cues) for k in range(self.SIZE)]

    def practise(self, items, right, lr, allowed=None) -> None:
        for m in self.members:
            m.practise(items, right, lr, allowed)

    def sort(self, items, allowed=None) -> List[Tuple[Optional[str], float]]:
        """What most say; where each says something else, the one who was quickest."""
        out = []
        for votes in zip(*(m.sort(items, allowed) for m in self.members)):
            count = Counter(kind for kind, _ in votes)
            out.append(max(votes, key=lambda v: (count[v[0]], v[1])))
        return out


class Ear(Listener):
    """PR 14's `Listener` for words that mean what they evoke in the grounded brain."""

    def __init__(self, brain: GroundedBrain, seed: int = 0):
        self.brain, self.lexicon = brain, brain.lexicon
        self.rng = np.random.default_rng(seed + 3)
        self.wants = Council(ALL_KINDS, seed + 1, n_cues=2048)
        self.plays = Council(ALL_PARTS, seed + 2, n_cues=4096)
        self.little: Set[str] = set()
        self.acts: Dict[str, str] = {}               # words for looking, feeling, tasting and listening
        self.denying: Dict[str, List[float]] = {}    # how often a little word came with others that did not fit
        self.places: Set[str] = set()                # words in phrases for places
        self.ends: Set[str] = set()                  # the last words of such phrases
        self.before_names: Set[str] = set()          # words that names mostly come after ("the", "my")
        self.double: Set[str] = set()                # names that often are not names ("the cup is orange")
        self.doing: Set[str] = set()                 # forms of words for doing something that it only heard of what was over
        self.said_twice = False                      # whether two qualities seem to be said of a thing in this sentence
        self.names_it = True                         # whether this sentence has a phrase for a thing, or "it"
        self.asks = False                            # whether it ends as a question
        self.watching = False                        # whether it is looking at something that happens
        self.claimed = True                          # whether something was just said to be so
        self.told_of: List[str] = []                 # words for what somebody just told of, also unfamiliar ones
        self._sorts: Dict[str, Optional[str]] = {}

    # -- One word, two meanings ----------------------------------------------------------

    def notice(self, sentences: Sequence[Sequence[str]]) -> None:
        """Which words do names mostly come after?"""
        times: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        lone: Counter = Counter()
        for words in sentences:
            for w, then in zip(words, words[1:]):
                times[w][0] += 1
                times[w][1] += self._names(then) or self.sort_of(then) == "quality"
        self.before_names = {w for w, (n, named) in times.items() if n >= 10 and named > 0.5 * n and self.sort_of(w) is None}
        for words in sentences:
            for a, w, b in zip(words, words[1:], words[2:]):
                if self._names(w) and not self._names(a) and a not in self.before_names and self.sort_of(a) != "quality" and not b.isalnum():
                    lone[w] += 1
        self.double = {w for w, n in lone.items() if n >= 10}

    def _names(self, word: str) -> bool:
        return self.lexicon.ids.get(word, -1) in self.brain.usual_size

    def apart(self, words: Sequence[str]) -> List[str]:
        """
        Names that are not used as names here ("i saw the orange cup") get a mark, and so a meaning of their
        own: a name comes after "the" or a quality, and nothing else is named right after it.
        """
        out = list(words)
        for i, w in enumerate(words):
            if self._names(w) and i + 1 < len(words):
                before, after = out[i - 1] if i else "", words[i + 1]
                fits = before in self.before_names or before.endswith(APART) or before and not self._names(before) and self.sort_of(before) == "quality"
                other = self._names(after) and after in self.double and w not in self.double     # "the dog orange ?"
                asks_to = not before and len(words) > 3 and after.isalnum()       # "hand me the red one"
                if asks_to or before and not fits or self._names(after) and not other or after in ("one", "ones", "thing", "things"):
                    out[i] = w + APART
            # "Left" is a place in "on the left", but not in "somebody left the box"
            elif w in self.places and w not in self.ends and 0 < i < len(words) - 1 and words[i + 1] in self.before_names:
                if words[i - 1].isalnum() and words[i - 1] not in self.before_names:
                    out[i] = w + APART
        return out

    def meaning(self, word: str) -> Optional[str]:
        return self.acts.get(word) or (word if self.sort_of(word) not in (None, NEW) else None)

    def told(self, word: str, meaning: str) -> None:
        self._sorts.clear()
        self.little.discard(word)
        if meaning in SENSE_VERBS:
            self.acts[word] = meaning
        elif meaning in self.acts:
            self.acts[word] = self.acts[meaning]
        else:                  # from now on it evokes the same
            one, other = self.lexicon.hear([word])[0], self.lexicon.ids[meaning]
            for m in self.lexicon.senses.values():
                for name in m.OF_WORDS:
                    getattr(m, name)[one] = getattr(m, name)[other]

    def sort_of(self, word: str) -> Optional[str]:
        if word not in self._sorts:
            self._sorts[word] = self._sort(word)
        return self._sorts[word]

    def recalls(self, word: str) -> bool:
        """Whether it sounds like one of the words for what was told of: "gorping" like "gorped"."""
        return any(self.sounds_like(word, w) for w in self.told_of)

    @staticmethod
    def sounds_like(a: str, b: str) -> bool:
        n = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return n >= 3 or n == min(len(a), len(b)) >= 2

    def _sort(self, word: str) -> Optional[str]:
        i = self.lexicon.ids.get(word)
        if i is not None and i in self.brain.usual_size:
            return NOUN
        if word in self.acts:      # "what does it touch ?" is about what happens, if something does
            return MOVE if (self.watching or self.told_of) and i is not None and self.lexicon.kind(word) == MOVE else "act"
        n, misfits = self.denying.get(word, (0, 0.0))
        if n >= 5 and misfits > 0.6 * n:
            return NOT
        if word in self.little:
            return None
        if i is None:
            return MOVE if word.isalnum() and self.recalls(word) else NEW if word.isalnum() else None
        kind = self.lexicon.kind(word)
        if word in self.doing:
            return MOVE
        if kind in (WHERE, MOVE):      # both senses tell of films; what tells them apart is how they are used
            return WHERE if word in self.places else MOVE
        if kind == GROUP:
            m = self.lexicon.senses[GROUP]
            return NUMBER if m.together[i, :MOST].sum() > m.together[i, MOST:].sum() else ORDER
        return "quality" if kind == THING else kind

    _MAY_BE = {
        **Listener._MAY_BE,
        "act": Listener._MAY_BE["act"] | {WAY},
        NEW: Listener._MAY_BE[NEW] | {WAY},
        NOT: frozenset({DENIES, PICKS, LITTLE}), NUMBER: frozenset({PICKS, LITTLE, PHRASE}), ORDER: frozenset({PICKS, LITTLE, PHRASE}),
        WHERE: frozenset({WAY, PICKS, LITTLE, PHRASE}), MOVE: frozenset({WAY, LITTLE}),
        "quality": Listener._MAY_BE["quality"] | {LITTLE},
    }

    def _may_want(self, sorts: Sequence[Optional[str]], puzzled: bool) -> FrozenSet[str]:
        new = NEW in sorts
        thing, quality = new or NOUN in sorts, new or "quality" in sorts
        way = new or WHERE in sorts or MOVE in sorts
        named = sorts.count(NOUN)            # who asks for a thing or for what it does does not name both
        possible = {
            EITHER: sorts.count("quality") + sorts.count(NEW) > 1, EVERY: quality and not named, COUNT: quality and not named,
            WHO: way and named < 2, SO: way and thing, EVENT: way and thing, WHERE_IS: thing and named < 2, DOING: thing and named < 2,
        }
        content = [s for s in sorts if s is not None]
        possible[REALLY] = self.claimed and {*content} <= {NOT, WHERE, NEW}     # "is she right ?"
        if possible[REALLY] and content:
            possible.update({IDENTIFY: False, WHO: False})
        if named > 1 or named and not new and not way and ORDER not in sorts:   # who asks for a thing does not name it
            possible[IDENTIFY] = False
        if self.watching and not content and not self.told_of:     # nothing says which thing is meant, so it is about all of it
            possible.update({IDENTIFY: False, SAME: False, CONFIRM: False, DESCRIBE: False})
        if self.told_of and named < 2:       # after somebody told of something, "who did it ?" makes sense
            possible[WHO] = True
        wants = frozenset(k for k in (*Listener._may_want(sorts, puzzled).intersection(KINDS), *MORE_KINDS) if possible.get(k, True))
        if NOUN in sorts and "quality" in sorts[len(sorts) - sorts[::-1].index(NOUN):]:     # something is said or asked of it
            wants -= {DESCRIBE, ADD, REMOVE, SAME}
            if sorts[len(sorts) - sorts[::-1].index(NOUN):].count("quality") > 1:
                wants -= {CONFIRM}
        if self.asks:                        # nobody tells of something with a question
            wants -= {EVENT}
        if not self.names_it:
            wants -= {TELL}
        if self.said_twice:                  # whoever asks if a thing is so names one quality
            wants -= {CONFIRM}
        if self.told_of and way and named < 2 and "quality" not in sorts:   # such a question is about what was told
            wants &= {WHO, WHERE_IS, DOING, SO, HAPPENS, EVENT}
        if named > 1:                        # of two things something is told, not that one of them is gone
            wants -= {REMOVE}
            first = sorts.index(NOUN)
            if "quality" not in sorts and any(s in (WHERE, MOVE, NEW) for s in sorts[first:len(sorts) - sorts[::-1].index(NOUN)]):
                wants &= {EVENT, SO}
        return wants

    @staticmethod
    def _sentence_cues(shape: Sequence[str], short: Sequence[str]) -> List[Tuple[str, ...]]:
        """PR 14's cues, what stands between two qualities ("hot or cold"), and each little word with how the sentence begins and ends."""
        at = [i for i, w in enumerate(shape) if w == "<quality>"]
        between = shape[at[0] + 1:at[-1]] if len(at) > 1 else []
        little = [w for w in dict.fromkeys(short) if w[0] != "<" and w not in ".?,"]
        return Listener._sentence_cues(shape, short) + [("joins", w) for w in dict.fromkeys(between)] + [
            *(("ends", w, shape[-1]) for w in little), *(("begins", short[0], w) for w in little if w != short[0]), ("frame", short[0], shape[-1]),
            ("holds", *(short.count(m) for m in ("<one>", "<quality>", "<how>", "<where>")), shape[-1]),
        ]

    def _word_cues(self, shape: Sequence[str], i: int, kind: str) -> List[Tuple[str, ...]]:
        """PR 14's, and for "not" whether it comes after the thing and how the sentence ends: "it is not hot , right ?" is the opposite of "it is not hot , is it ?"."""
        cues = Listener._word_cues(shape, i, kind)
        if self.sort_of(shape[i]) == NOT:
            late = str("<thing>" in shape[:i])
            cues += [("late", shape[i], late), ("tag", shape[i], late, *shape[-3:]), ("tag", late, *shape[-3:])]
        return cues

    def _speaks_of_one(self, words: Sequence[str], sorts: Sequence[Optional[str]]) -> bool:
        return NOUN in sorts or not {"it", "this"}.isdisjoint(words) or NEW in sorts and "one" not in words

    BATCH = 8              # lessons between two nights, so to speak: what they teach is put in together

    def learn(self, lessons: Sequence[Lesson], rounds: int = 1) -> None:
        """Like PR 14's, but going through all lessons more than once, some at a time."""
        rng = self.rng
        for lesson in lessons:              # words for looking and feeling, from seeing what is done
            for w, p in zip(lesson.words, lesson.parts):
                if p == ACT and lesson.act and self.acts.get(w) != lesson.act:
                    self.told(w, lesson.act)
        for w in {w for lesson in lessons for w, p in zip(lesson.words, lesson.parts) if p == DENIES} - {*self.denying}:
            self.denying[w] = [5, 5.0]      # "false" does what "not" does
        self._sorts.clear()
        chance = {LITTLE: self.MISSED, PHRASE: self.MISSED, DEFINED: self.EXPLAINED}
        steps = rounds * (len(lessons) // self.BATCH + 1)
        rates = iter(np.geomspace(*self.LR, steps))
        for _ in range(rounds):
            for start in range(0, len(lessons), self.BATCH):
                lr = next(rates)
                batch = []
                for lesson in lessons[start:start + self.BATCH]:
                    lesson = self._interrupted(lesson)
                    new_thing = lesson.kind == TELL and lesson.words.count("and") == 1
                    sorts = [
                        NEW if w.isalnum() and rng.random() < (self.EXPLAINED if new_thing and p == NOUN else chance.get(p, self.UNKNOWN)) else self.sort_of(w)
                        for w, p in zip(lesson.words, lesson.parts)
                    ]
                    batch.append((lesson, sorts, self._shape(lesson.words, sorts)))
                words = [
                    (self._word_cues(shape, i, kind), p, self._MAY_BE[sorts[i]])
                    for lesson, sorts, shape in batch for kind in ("?", lesson.kind)
                    for i, p in enumerate(lesson.parts) if p in self._MAY_BE[sorts[i]]
                ]
                if words:
                    self.plays.practise([c for c, _, _ in words], [p for _, p, _ in words], lr, [may for _, _, may in words])
                cues = [self._sentence_cues(shape, self._in_short(shape, self._parts(shape, sorts, "?"))) for _, sorts, shape in batch]
                may = []
                for lesson, sorts, _ in batch:
                    self.names_it, self.asks = self._speaks_of_one(lesson.words, sorts), lesson.words[-1] == "?"
                    may.append(self._may_want(sorts, True) | {lesson.kind})
                self.wants.practise(cues, [lesson.kind for lesson, _, _ in batch], lr, may)

    def understand(self, words: Sequence[str], puzzled: bool = True) -> Tuple[str, List[str], List[Optional[str]]]:
        sorts = [self.sort_of(w) for w in words]
        self.names_it, self.asks = self._speaks_of_one(words, sorts), words[-1] == "?"
        self.said_twice = self._parts(self._shape(words, sorts), sorts, "?").count(SAID) > 1
        out = super().understand(words, puzzled)
        self.said_twice = False
        return out

    def _shape(self, words: Sequence[str], sorts: Sequence[Optional[str]]) -> List[str]:
        return [_MARKS.get(s, NEW if s == NEW else w) for w, s in zip(words, sorts)]


@dataclass(eq=False)
class Entity:
    seen: np.ndarray                                    # which cells fire for it, or are imagined to
    name: str
    told: List[str] = field(default_factory=list)


@dataclass(eq=False)
class Event:
    first: Entity
    second: Optional[Entity]
    fired: Dict[str, np.ndarray]                        # WHERE and MOVE
    told: bool = False
    words: Tuple[str, ...] = ()                         # how it was put


class Talk:
    CHECKED = 0.5            # how likely a word must be to be taken as true
    SURE = 0.9               # the same for saying it without being asked
    TURNED = 1.5             # by how much more evidence it is the other way round
    RIVAL = 0.8              # and what share of the evidence for the best word for it

    def __init__(self, brain: GroundedBrain, seed: int = 0):
        self.brain, self.lexicon, self.seed = brain, brain.lexicon, seed
        self.rng = np.random.default_rng(seed + 9)
        self.ear, self.voice = Ear(brain, seed), Voice(seed)
        self.asks_for = Sorter(ROLES, seed + 6)         # whom "who" is
        self.takes = Sorter(ROLES, seed + 7)            # and which part one that is named has
        self.phrases: Dict[str, int] = {}               # phrases for places, with their neurons
        self.counts: Dict[str, int] = {}                # the same for "two of them"
        self.ways: Set[str] = set()                     # those of them that tell where something goes
        self.usual: Dict[str, Tuple[str, str]] = {}     # the usual neighbours of words for what happens
        self.endings: Dict[str, str] = {}               # which ending a word counts as having ("caught" like "pushed")
        self.doubtful: Set[str] = set()                 # qualities that it has often seen where there were none
        self.start_over()

    # -- Learning to talk -------------------------------------------------------------

    def learn(self, n_lessons: int = 8000, films: int = 4000, guesses: int = 3000, mix_ups: int = 6000) -> "Talk":
        room = len(self.lexicon.senses[THING].heard)
        cells = Cells()
        cells.thresholds, cells.share = np.full(2 * MOST + 2, 0.5, np.float32), np.ones(2 * MOST + 2)
        self.lexicon.senses[GROUP] = Meanings(cells.share, room)
        self.brain.word_cells[GROUP] = WordCells(cells.n, self.seed + 4)
        lessons = talking_lessons(n_lessons, self.seed, self.brain.world.words)
        self.ear.notice([lesson.words for lesson in lessons])
        lessons = [replace(lesson, words=tuple(self.ear.apart(lesson.words))) for lesson in lessons]
        for lesson in lessons:
            self.lexicon.hear(list(lesson.words))
        self._second_meanings({w for lesson in lessons for w, p in zip(lesson.words, lesson.parts) if w.endswith(APART) and p in (SAID, PICKS)})
        self._rows(1500)
        self._denials(600)
        self._guesses(guesses)
        roles = [(w, p in (LITTLE, PHRASE)) for lesson in lessons for w, p in zip(lesson.words, lesson.parts)]
        self.ear.little = {w for w, small in roles if small} - {w for w, small in roles if not small}
        self._listen(films)
        self._mix_ups(mix_ups)
        self._yesterday(1200)
        self.ear.learn([replace(lesson, words=tuple(self.ear.apart(lesson.words))) for lesson in lessons])
        self.ear._sorts.clear()
        self._questions(films)
        self.voice.learn()
        self._describe(400)
        return self

    def _rows(self, n: int) -> None:
        """Somebody points at things in a row and counts them."""
        meanings, rng = self.lexicon.senses[GROUP], self.rng
        words = self.brain.world.words
        for i in range(n):
            size = int(rng.integers(2, MOST + 1))
            noun, q = str(rng.choice(words)), str(rng.choice(list(ADJECTIVES)))
            if rng.random() < 0.4:
                many = int(rng.integers(1, size + 1))
                said = str(rng.choice(["{n} of them are {q}", "i see {n} things", "there are {n} {q} ones", "{n} things are {q}", "look , {n} of them"]))
                sentence = said.format(n=NUMBERS[many - 1], q=q)
                here, others = group_cells(many), [group_cells(k) for k in range(1, MOST + 1) if k != many]
            else:
                known = int(rng.integers(size)) if rng.random() < 0.5 else None
                at = int(rng.integers(size))
                fits = [w for w, ok in zip(ORDER_WORDS, (at == 0, at == 1, at == 2, at == size - 1)) if ok]
                if known is not None and known != at:
                    fits.append("other")
                if not fits:
                    continue
                said = str(rng.choice(["the {p} one is a {n}", "look at the {p} one", "the {n} is the {p} one", "a {n} is {p} here", "now the {p} one"]))
                sentence = said.format(p=rng.choice(fits), n=noun)
                here, others = group_cells(size, at, known), [group_cells(size, k, known) for k in range(size) if k != at]
            ids = self.lexicon.hear(sentence.split())
            if " of them" in sentence:      # heard as one piece as well
                phrase = f"{NUMBERS[many - 1]} of them"
                self.counts[phrase] = int(self.lexicon.hear([phrase])[0])
                ids = np.append(ids, self.counts[phrase])
            if i > n / 3:
                meanings.compare(ids, here, np.array(others))
            meanings.learn(ids, here)

    def _second_meanings(self, words: Set[str], looks: int = 150) -> None:
        """Words like "orange" were heard for a thing and for a quality. Now it is shown what else they are said of."""
        world, meanings = self.brain.world, self.lexicon.senses[THING]
        for word in sorted(words):
            q, i = word[: -len(APART)], self.lexicon.hear([word])
            if q not in ADJECTIVES:
                continue
            for k in range(looks):
                noun = str(self.rng.choice([w for w in world.words if not withheld(q, w)]))
                fired = self.brain.sense(world.thing(noun, [q]))
                if k > looks / 3:
                    meanings.compare(i, fired, np.array([self.brain.sense(world.thing(but=[q])) for _ in range(self.brain.OTHERS)]))
                meanings.learn(i, fired)

    def _known_pair(self) -> Tuple[str, str]:
        """A quality and a thing whose combination is not withheld for testing."""
        while True:
            q, noun = str(self.rng.choice(list(ADJECTIVES))), str(self.rng.choice(self.brain.world.words))
            if not withheld(q, noun):
                return q, noun

    def _word(self, q: str) -> str:
        """A quality as it is kept in the lexicon, apart from a name that sounds the same."""
        return q + APART if q + APART in self.lexicon.ids else q

    def _denials(self, n: int) -> None:
        """What is said of a thing usually holds. With some little words it does not."""
        world, rng = self.brain.world, self.rng
        for i in range(n):
            q, noun = self._known_pair()
            denied = i % 2 == 0
            thing = world.thing(noun, but=[q]) if denied else world.thing(noun, [q])
            said = ["the {n} is not {q}", "this {n} is not {q}", "look , it is not {q}"] if denied else ["the {n} is {q}", "this {n} is {q}", "look , it is {q}"]
            words = str(rng.choice(said)).format(n=noun, q=q).split()
            if self.lexicon.kind(q) != THING:
                continue
            misfit = float(self.likely([q], self.brain.sense(thing))[0] < 0.5)
            for w in words:
                if self.lexicon.kind(w) is None:
                    count = self.ear.denying.setdefault(w, [0, 0.0])
                    count[0] += 1
                    count[1] += misfit

    def _guesses(self, n: int) -> None:
        """Somebody asks whether a thing is so, and says if the answer was wrong."""
        world, meanings = self.brain.world, self.lexicon.senses[THING]
        for i in range(n):
            q, noun = self._known_pair()
            thing = world.thing(noun, [q]) if i % 2 else world.thing(noun, but=[q])
            q = self._word(q)
            yes = self.likely([q], self.brain.sense(thing))[0] >= self.CHECKED
            if yes != bool(i % 2):
                meanings.correct(self.lexicon.ids[q], bool(yes), 0.1 / (1 + 4 * i / n))

    def _describe(self, n: int) -> None:
        """It says what stands out about things and hears which of its words were wrong. Words that often are, it no longer volunteers."""
        said: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        for _ in range(n):
            thing = self.brain.world.thing()
            for q in self._qualities(Entity(self.brain.sense(thing), thing.word), None, most=3):
                q = q.rstrip(APART)
                if withheld(q, thing.word):
                    continue
                said[q][0] += 1
                said[q][1] += q in ADJECTIVES and ADJECTIVES[q].holds(thing)
        self.doubtful = {self._word(q) for q, (times, right) in said.items() if times - right > 1 and right < 0.7 * times}

    def _marks(self, words: Sequence[str]) -> List[str]:
        return self.ear._shape(words, [self.ear.sort_of(w) for w in words])

    def _listen(self, n: int) -> None:
        """
        Hear more sentences about films, now also for how they are built: which phrases there are for
        places, and which forms of words go where.
        """
        teacher, sort = Teacher(self.brain.world), self.ear.sort_of
        lessons = [teacher.watch() for _ in range(n)]
        # A phrase for a place can begin a sentence ("on the box is ..."), and can come between two things after some other word
        first, later = Counter(), Counter()
        for lesson in lessons:
            words, ends = lesson.words, self._between(lesson.words)
            for start, end in ends:
                for k in range(start, end):
                    (first if start == 0 else later if k > start else Counter())[" ".join(words[k:end])] += 1
        self.phrases = {
            p: -1 for p in first if first[p] >= 3 and later[p] >= 3 and any(self.lexicon.kind(w) in (WHERE, MOVE) for w in p.split())
        }
        self.ear.places = {w for p in self.phrases for w in p.split() if self.lexicon.kind(w) in (WHERE, MOVE)}
        self.ear._sorts.clear()
        near: Dict[str, Counter] = defaultdict(Counter)
        follows: Dict[str, Counter] = defaultdict(Counter)
        for lesson in lessons:
            words, marks = list(lesson.words), [f"<{NOUN}>" if sort(w) == NOUN else m for w, m in zip(lesson.words, self._marks(lesson.words))]
            for start, end in self._between(lesson.words)[::-1]:
                k = next((k for k in range(start, end) if " ".join(words[k:end]) in self.phrases), None)
                if k is not None:
                    phrase = " ".join(words[k:end])
                    follows[phrase][words[k - 1] if k else ""] += 1
                    words[k:end], marks[k:end] = [phrase], ["<where>"]
                    ids = self.lexicon.hear([phrase])
                    self.phrases[phrase] = int(ids[0])
                    for sense, fired in self.brain.watch(lesson.scene).items():
                        self.lexicon.senses[sense].learn(ids, fired)
            self.voice.hear(words, marks)
            for before, w, m, after in zip(["", *marks], words, marks, [*marks[1:], END]):
                if m == "<how>":
                    near[w][before, after] += 1
        self.phrases = {p: i for p, i in self.phrases.items() if i >= 0}
        self.ear.places |= set(self.phrases)
        self.ear.ends = {p.split()[-1] for p in self.phrases}
        self.usual = {w: c.most_common(1)[0][0] for w, c in near.items()}
        # Words that end like no other are taken for the form that is heard in the same places
        places = defaultdict(Counter)
        for w, usual in self.usual.items():
            if self._ending(w):
                places[usual][self._ending(w)] += 1
        self.endings = {
            w: places[usual].most_common(1)[0][0] for w, usual in self.usual.items()
            if not self._ending(w) and places[usual] and near[w][usual] > 0.6 * sum(near[w].values())      # not "hit", which is heard in all places
        }
        # Ways to go are the phrases that follow words which can also stand without one ("walks into", but not "stands on")
        free = {w for w, c in near.items() if any(after != "<where>" for _, after in c)}
        self.ways = {p for p, words in follows.items() if sum(n for w, n in words.items() if w in free) >= 2}

    def _mix_ups(self, n: int) -> None:
        """
        Watch films, think of a word for what happens, and hear which one somebody else says. Only words
        with the same ending can stand for each other: "walks" is no wrong word for what "walking" is said of.
        What it mixed up lately, it is often shown again.
        """
        teacher, sense = Teacher(self.brain.world), self.lexicon.senses[MOVE]
        alike: Dict[str, List[int]] = defaultdict(list)
        for w in self.usual:
            if self.ear.sort_of(w) == MOVE:
                alike[self._ending(w)].append(self.lexicon.ids[w])
        names = list(self.lexicon.ids)
        ending = {i: e for e, ids in alike.items() for i in ids}
        before: List[np.ndarray] = []
        checked: Set[int] = set()
        again: List[str] = []
        for k in range(n):
            once_more = bool(again) and self.rng.random() < 0.7
            lesson = teacher.show(str(self.rng.choice(again))) if once_more else teacher.watch()
            said = [i for w in lesson.words if (i := self.lexicon.ids.get(w)) in ending]
            if len(said) != 1 or len(alike[ending[said[0]]]) < 2:
                continue
            i, fired = said[0], self.brain.watch(lesson.scene)[MOVE]
            other = sense.mix_up(i, np.array([j for j in alike[ending[i]] if j != i]), fired, 0.03 / (1 + 2 * k / n))
            if other is not None:
                again += [v for v in (*STAYING, *GOING, *ACTING) if v == lesson.scene.verb or names[other] in (does(v), doing(v), done(v))]
                again = again[-20:]
            if once_more:
                continue
            if k > n / 2 and len(before) == self.brain.OTHERS:      # its words answer differently now, so it checks them anew
                if i not in checked:
                    checked.add(i)
                    sense.fits[i], sense.other[i] = 0.0, 0.0
                sense.compare(np.array([i]), fired, np.array(before))
            before = [fired, *before][: self.brain.OTHERS]

    def _yesterday(self, n: int) -> None:
        """Somebody tells of a film just seen: "the dog threw the ball". Forms that are new to it get the meaning of what it saw."""
        world, rng = self.brain.world, self.rng
        new = [v for v in ACTING if did(v) not in self.usual]
        for i in range(n if new else 0):
            verb = new[i % len(new)]
            a, b = (str(x) for x in rng.choice(world.words, 2, replace=False))
            if withheld(verb, a) or withheld(verb + " done", b):
                continue
            ids = self.lexicon.hear([did(verb)])
            for sense, fired in self.brain.watch(world.scene(world.thing(a), world.thing(b), verb=verb)).items():
                self.lexicon.senses[sense].learn(ids, fired)
        self.endings.update({did(v): "ed" for v in new})
        self.ear.doing = {did(v) for v in new}
        self.ear._sorts.clear()

    def _between(self, words: Sequence[str]) -> List[Tuple[int, int]]:
        """Where the stretches of words before each phrase for a thing ("the red dog") begin and end."""
        out, start = [], 0
        for i, w in enumerate(words):
            if self.ear.sort_of(w) == NOUN:
                end = i
                while end > start and self.ear.sort_of(words[end - 1]) == "quality":
                    end -= 1
                if end > start and words[end - 1] in ("the", "a", "an"):
                    end -= 1
                if end > start:
                    out.append((start, end))
                start = i + 1
        return out

    def _questions(self, n: int) -> None:
        """
        Hear others ask who does what in a film and get a name for an answer: whom did they mean? And
        which part do the ones have that are named, there and in what is told of a film?
        """
        world, rng, ear = self.brain.world, self.rng, self.ear
        asks: List[Tuple[list, str]] = []
        takes: List[Tuple[list, str]] = []
        groups = [WHO, "who goes", "who is there", EVENT, EVENT, "who did it", "done to whom", "events", WHO]
        for i in range(n):
            group = groups[i % len(groups)]
            form = str(rng.choice(ASKED[group]))
            verb = str(rng.choice(GOING if group == "who goes" else ACTING))
            place = str(rng.choice(PATHS if group == "who goes" else PLACES))
            if form in ("who is {doing} ?",) and group == "who goes" or group == "events" and "side" not in form:
                continue
            a, b = (str(x) for x in rng.choice(world.words, 2, replace=False))
            if withheld(verb, a) or withheld(place, a) or withheld(place, b) or withheld(verb + " done", b):
                continue
            words, _ = asked(form, {"A": a, "B": b, "p": place, "side": "on the left", "side2": "on the right", **verb_slots(verb)})
            words = ear.apart(words)
            marks, at = self._outline(words)
            one, two = world.thing(a), world.thing(b)
            seen = np.array([self.brain.sense(one), self.brain.sense(two)])

            def part_of(noun: str) -> Optional[str]:
                fit = self.lexicon.senses[THING].answer(np.array([self.lexicon.ids[noun]]), seen)[0]
                return None if abs(fit[0] - fit[1]) <= self.brain.SURE else FIRST if fit[0] > fit[1] else SECOND

            named = [k for k, w in enumerate(words) if ear.sort_of(w) == NOUN]
            if group != "events":
                takes += [(self._place_cues(marks, at[k]), part) for k in named if (part := part_of(words[k]))]
            if group in (EVENT, "events"):
                continue
            answer = b if "whom" in group or "{A}" in form else a if "{B}" in form else b if "{done}" in form else a
            part = part_of(answer)
            if part:
                asks.append((self._asking_cues(marks), part))
        for sorter, lessons in ((self.asks_for, asks), (self.takes, takes)):
            for k in range(3):
                for start in range(0, len(lessons), 100):
                    batch = lessons[start:start + 100]
                    sorter.practise([c for c, _ in batch], [part for _, part in batch], lr=0.05 / (1 + k))

    def _told_words(self, words: Sequence[str]) -> List[str]:
        """The words of a sentence for where something is or what happens."""
        return [w for w in words if self.ear.sort_of(w) in (WHERE, MOVE)]

    def _outline(self, words: Sequence[str]) -> Tuple[List[str], List[int]]:
        """
        The sentence with each name as a name, each phrase for a place as one, and each word for doing something
        as nothing but its ending; and where each word of it went. Qualities say nothing here.
        """
        out: List[str] = []
        at = []
        for w in words:
            sort = self.ear.sort_of(w)
            if w in self.ear.before_names or sort in ("quality", NUMBER, ORDER):
                mark = "the"
            elif sort == NOUN:
                mark = "<thing>"
            elif sort == WHERE:
                mark = "<where>"
            elif sort in (MOVE, NEW):
                mark = f"<..{self._ending(w)}>"
            else:
                mark = w
            if mark not in (".", "?", ",") and not (out and out[-1] == mark and mark in ("the", "<where>")):
                out.append(mark)
            at.append(max(len(out) - 1, 0))
        return out, at

    def _ending(self, word: str) -> str:
        """ "ed" for "pushed", and also for "caught", which is heard in the same places."""
        if word in self.endings:
            return self.endings[word]
        ending = next((e for e in ("ing", "ed", "en", "s") if word.endswith(e) and len(word) > len(e) + 1), "")
        return "ed" if ending == "en" else ending

    @staticmethod
    def _place_cues(marks: Sequence[str], k: int) -> list:
        """What stands around a name, as in "is pushed by the box"."""
        before = ["<start>", "<start>", *(m for m in marks[:k] if m != "the")]
        after = [*(m for m in marks[k + 1:] if m != "the"), "<end>", "<end>"]
        (b2, b1), (a1, a2) = before[-2:], after[:2]
        nth = "later" if "<thing>" in before else "first"
        by = "by" in marks
        doing = next((m for m in before[::-1] if m.startswith("<..")), None)
        return [
            ("before", b1), ("before2", b2, b1), ("after", a1), ("after2", a1, a2), ("nth", nth), (nth, "by", by), (nth, "before", b1), (nth, "after", a1),
            (nth, "doing", doing, by), ("where", "<where>" in before, "<where>" in after),
        ]

    @staticmethod
    def _asking_cues(marks: Sequence[str]) -> list:
        """What stands right around the word for what is done. Used like a name ("did the pushing"), what counts is what is done with it."""
        marks = list(marks)
        at = next((i for i, m in enumerate(marks) if m.startswith("<..")), None)
        if at is None:
            bare = [m for m in marks if m != "the"]
            return [("place", "<where>" in marks), *(("has", m) for m in bare), *(("pair", a, b) for a, b in zip(bare, bare[1:]))]
        framed = ["<start>", "<start>", *marks, "<end>"]
        b2, b1, me, after = framed[at:at + 4]
        if b1 == "the":
            before = [m for m in framed[:at + 1] if m != "the"]
            return [("with it", before[-1]), ("with it", before[-2], before[-1])]
        alone = after != "the"          # "the one pushed" against "the one that pushed the box"
        return [("end", me, alone), ("before", b1, alone), (b1, me, alone), (b2, b1, me, alone), (me, "after", after)]

    # -- What is in view -----------------------------------------------------------------

    def start_over(self) -> None:
        self.ear.told_of, self.ear.watching, self.ear.claimed = [], False, False
        self.claim: Optional[Tuple[Entity, str, bool, np.ndarray, List[str]]] = None     # what was just said of a thing, and how that was before
        self.ear._sorts = {w: s for w, s in self.ear._sorts.items() if s not in (None, NEW, MOVE) and w in self.lexicon.ids}
        self.scene: List[Entity] = []
        self.events: List[Event] = []
        self.last: Optional[Entity] = None
        self.question: Optional[Tuple[str, List[str], List[str]]] = None
        self.puzzle: Optional[Tuple[str, List[str]]] = None
        self.met = False                                 # whether it just heard of a thing that it does not know

    def look(self, things: Sequence[Thing]) -> None:
        self.start_over()
        self.scene = [Entity(self.brain.sense(t), self.brain.name(t)) for t in things]
        self.last = self.scene[-1] if self.scene else None

    def watch(self, film: Scene) -> None:
        self.look([film.a, film.b])
        a, b = self.scene
        self.events = [Event(a, b, self.brain.watch(film)), Event(b, a, self.brain.watch(film, turned=True))]
        self.last, self.ear.watching = None, True
        self.ear._sorts.clear()

    def imagine(self, words: Sequence[str], sense: str, fired: Optional[np.ndarray] = None) -> np.ndarray:
        """What would fire for something of which these words are true, all else being as in `fired` or as usual."""
        meanings = self.lexicon.senses[sense]
        fired = (meanings.common > 0.5) if fired is None else fired.copy()
        for w in words:
            i = np.array([self.lexicon.ids[w]])
            on, off = meanings.synapses(i)
            matters = np.abs(on - off)[0]
            typical = meanings.together[i[0]] / max(meanings.heard[i[0]], 1.0)
            strong = matters > 0.15 * matters.max()
            fired[strong] = typical[strong] > 0.5
        return fired

    def likely(self, words: Sequence[str], fired: np.ndarray, sense: str = THING) -> np.ndarray:
        """How likely each word can be said of this, by how many of its cells fire."""
        cells = self.brain.word_cells[sense]
        out: List[float] = []
        for start in range(0, len(words), cells.WORDS):
            ids = np.array([self.lexicon.ids[w] for w in words[start:start + cells.WORDS]])
            cells.listen(self.lexicon.senses[sense], ids)
            active = cells.answer(fired)[: len(ids)].sum(axis=1)
            out += [float(np.exp(LEVELS[k - 1])) if k else 0.0 for k in active]
        return np.array(out)

    # -- Which one is meant ---------------------------------------------------------------

    def _pick(self, words: Sequence[str], parts: Sequence[str], sorts: Sequence[Optional[str]]) -> Optional[Entity]:
        """The thing that a sentence speaks of, by its name, its qualities, its place in the row or what was last talked about."""
        wanted: List[Tuple[str, str, bool]] = []     # word, sense, whether it is denied
        deny = beside = False
        for w, p, s in zip(words, parts, sorts):
            if s == NOT and p in (PICKS, DENIES):
                deny = p == PICKS
            elif p == NOUN and s == NOUN or p == PICKS and s in ("quality", ORDER):
                wanted.append((w, GROUP if s == ORDER else THING, deny))
                deny = False
        if deny and wanted:                  # "all but one are red , which one is not ?"
            wanted[-1] = (*wanted[-1][:2], True)
        noun = next((w for w, p, s in zip(words, parts, sorts) if p == NOUN and s == NOUN), None)
        if not wanted:
            return self.last or (self.scene[-1] if self.scene else None)
        scene = self.scene
        if noun is not None:
            told = next((e for e in scene if e.name == noun), None)
            if told is not None and len(wanted) == 1:
                return told
            if not scene or told is None and max(self.likely([noun], e.seen)[0] for e in scene) < self.CHECKED:
                return Entity(self.imagine([noun], THING, self._typical(noun)), noun)     # not in view, but it can think of it
        if not scene:
            return None
        known = next((k for k, e in enumerate(scene) if e is self.last), None)
        votes = []
        for w, sense, denied in wanted[: self.brain.choice.WORDS]:
            cells = self.brain.word_cells[sense]
            cells.listen(self.lexicon.senses[sense], np.array([self.lexicon.ids[w]]))
            seen = [e.seen if sense == THING else group_cells(len(scene), k, known) > 0.5 for k, e in enumerate(scene)]
            answer = np.array([cells.answer(s)[0] for s in seen])
            if denied:       # as likely as the word is unlikely
                said = np.array([np.exp(LEVELS[k - 1]) if k else 0.0 for k in answer.sum(axis=1)])
                answer = LEVELS[None] <= np.log(np.maximum(1 - said, 1e-3))[:, None]
            votes.append(answer)
        chosen = scene[self.brain.choice.choose(votes, len(scene))]
        if noun is not None and not any(denied for _, _, denied in wanted):
            chosen.name = noun               # whoever speaks of it knows what it is called
        return chosen

    def _typical(self, noun: str) -> np.ndarray:
        m, i = self.lexicon.senses[THING], self.lexicon.ids[noun]
        return m.together[i] / max(m.heard[i], 1.0) > 0.5

    def _relate(self, words: Sequence[str], seek: Optional[str] = None) -> Tuple[Optional[Event], bool]:
        """The event a sentence speaks of, seen with the right one of its things in mind first, and whether it is just so."""
        roles = self.brain.roles(words)
        sorts = [self.ear.sort_of(w) for w in words]       # knows better whether a word is for a place, by how it is used
        roles = [None if s in (None, NOT) else s if s in (WHERE, MOVE) and w in self.lexicon.ids else r for w, s, r in zip(words, sorts, roles)]
        if seek is not None:          # the one asked for is not the one that is named
            named = SECOND if seek == FIRST else FIRST
            roles = [named if r in ROLES else r for r in roles]
        events = [e for e in self.events if e.told] or self.events
        if not events or not any(roles):
            return None, False
        nothing = self.lexicon.senses[THING].common > 0.5
        views = [{FIRST: e.first.seen, SECOND: e.second.seen if e.second else nothing, **e.fired} for e in events]
        best = events[self.brain._choose(words, roles, views)]
        fits = True
        for role, sense in ((FIRST, THING), (SECOND, THING), (WHERE, WHERE), (MOVE, MOVE)):
            said = [w for w, r in zip(words, roles) if r == role]
            if said:
                view = views[events.index(best)][role]
                fits &= bool((self.likely(said, view, sense) >= self.CHECKED).all())
                if role == MOVE and fits:     # much alike films differ in what fits them best
                    meanings, all_ = self.lexicon.senses[MOVE], [self.lexicon.ids[w] for w in self.usual]
                    fit = meanings.evidence(np.array([self.lexicon.ids[w] for w in said]), view)[:, 0]
                    fits = bool(fit.min() >= self.RIVAL * meanings.evidence(np.array(all_), view).max())
                if role in ROLES and fits and len(said) == 1:      # calls it what the other one does
                    who = best.first if role == FIRST else best.second
                    if who is not None:
                        who.name = said[0]
                if role in (WHERE, MOVE) and fits and seek is None:       # or is it the other one who does it to this one?
                    ids = np.array([self.lexicon.ids[w] for w in said])
                    for other in (e for e in self.events if e.first is best.second and e.second is best.first and not e.told):
                        here, there = (self.lexicon.senses[sense].evidence(ids, e.fired[sense]).sum() for e in (best, other))
                        fits &= bool(there - here < self.TURNED)
        return best, fits

    # -- One utterance ------------------------------------------------------------------------

    def say(self, text: str) -> str:
        sentences: List[List[str]] = [[]]
        for token in tokenize_text(spelled_out(text).replace("!", ".")):
            sentences[-1].append(token)
            if token in _STOPS:
                sentences.append([])
        return " ".join(self._respond(s) for s in sentences if any(w not in _STOPS for w in s)).replace(APART, "")

    def _respond(self, words: List[str]) -> str:
        """Its answer. If the sentence named just one thing, that is what "it" is from now on, unless the answer named another."""
        before, claim = self.last, self.claim
        self.claim, self.ear.claimed = None, claim is not None or self.question is not None and self.question[0] == CONFIRM
        out = self._answer(words, claim)
        kind, _, sorts = self.understood
        if kind not in (WHO, IDENTIFY, REMOVE, HAPPENS) and sorts.count(NOUN) == 1 and (self.last is before or kind in (ADD, DESCRIBE)):
            words = self.ear.apart(words)
            self.last = next((e for e in self.scene if e.name == words[sorts.index(NOUN)]), None) or self._pick(words, [
                NOUN if s == NOUN else LITTLE for s in sorts], sorts) or self.last
        return out

    def _answer(self, words: List[str], claim: Optional[tuple] = None) -> str:
        speak = self.voice.say
        words = self.ear.apart(words)
        kind, parts, sorts = self.ear.understand(words, self.puzzle is not None)
        self.understood = kind, parts, sorts
        if kind in (CONFIRM, SO) and SAID not in parts and "quality" in sorts:     # then the last quality is the one asked about
            last = max(i for i, s in enumerate(sorts) if s == "quality")
            parts = [SAID if i == last else p for i, p in enumerate(parts)]
        if kind == IDENTIFY:                                      # "not" helps to pick there
            parts = [PICKS if p == DENIES else p for p in parts]
        said = [w for w, p, s in zip(words, parts, sorts) if p == SAID and s == "quality"]
        unknown = [w for w, s, p in zip(words, sorts, parts) if s == NEW and p != LITTLE]
        denied = parts.count(DENIES) % 2 == 1
        if kind == REALLY:                 # it is asked for its own view, so what was claimed is put aside
            if claim is None:
                return self._about(self.last, *self.question) if self.last and self.question else speak("lost", {})
            thing, quality, turned, thing.seen, thing.told = claim
            return self._about(thing, CONFIRM, [quality], ["not"] if turned else [])

        explained = [w for w, s in zip(words, sorts) if s in ("quality", "act")]
        if self.met and "quality" in sorts and NOUN not in sorts and words[-1] != "?":      # now it hears what that is
            kind = TELL
        self.met = False
        if kind == DEFINE or self.puzzle is not None and len(explained) == 1 and NOUN not in sorts:
            word = self.puzzle[0] if self.puzzle else next(iter(sorted(unknown, key=lambda w: parts[words.index(w)] != DEFINED)), None)
            if word is not None and explained:
                self.ear.told(word, explained[0])
                before, self.puzzle = self.puzzle, None
                thanks = speak("means", {"<word>": [word], "<q>": [explained[0]]})
                return f"{thanks} {self._respond(before[1])}" if before and before[1] else thanks
        self.puzzle = None
        if kind == TELL and explained:
            return self._told(words, parts, sorts, denied)
        ways = self._told_words(words) + [w for w in unknown if parts[words.index(w)] == WAY]
        if kind == EVENT and (sorts.count(NOUN) > 1 or ways) and NOUN in sorts:
            return self._happened(words, sorts)
        told = [e for e in self.events if e.told]
        if kind == WHO and told:
            found = self._who_of(told, words, ways)
            self.last = found or self.last
            return speak("name", {"<1>": [found.name]}) if found else speak("lost", {})
        needed = {IDENTIFY: PICKS, CONFIRM: SAID, EITHER: SAID}.get(kind, "")
        if any(s == "quality" and (p == needed or kind in (EVERY, COUNT)) for s, p in zip(sorts, parts)):
            unknown = []             # what matters in it is clear without that word
        if unknown:
            self.puzzle = (unknown[0], words)
            k = words.index(unknown[0])
            if kind == ADD or k and words[k - 1] in self.ear.before_names and NOUN not in sorts and not explained:   # a thing it never met
                self._meet(unknown[0], ())
                self.puzzle, self.met = None, True
            return speak("ask", {"<word>": [unknown[0]]})
        if kind == EVENT:
            return speak("lost", {})
        if kind == ADD:
            for w in (w for w, s in zip(words, sorts) if s == NOUN):
                if all(e.name != w for e in self.scene):
                    self.scene.append(Entity(self._typical(w), w))
                self.last = next(e for e in self.scene if e.name == w)
            return speak("see", {"<1>": [self.last.name]}) if self.last else speak("lost", {})
        if kind == REMOVE and NOUN in sorts:
            gone = min((w for w, s in zip(words, sorts) if s == NOUN), key=lambda w: all(e.name != w for e in self.scene))
            thing = next((e for e in self.scene if e.name == gone), None) or Entity(self._typical(gone), gone)
            self.scene = [e for e in self.scene if e.name != gone]
            self.last = thing         # still what one talks about
            return speak("gone", {"<1>": [gone]})
        if kind == SAME and self.question is not None:      # the last question again, about another thing
            thing = self._pick(words, parts, sorts)
            return self._about(thing, *self.question) if thing else speak("lost", {})
        if kind in (WHO, IDENTIFY) and self.events and (WHERE in sorts or MOVE in sorts):
            seek = self._seeks(words)
            event, _ = self._relate(words, seek)
            found = event and (event.first if seek != SECOND else event.second)
            self.last = found or self.last
            return speak("name", {"<1>": [found.name]}) if found else speak("lost", {})
        if kind == SO and self.events:
            return self._is_so(words, parts)
        if kind == WHERE_IS and self.events:
            return self._tell(self._pick(words, parts, sorts), where=True)
        if kind == DOING and self.events:
            return self._tell(self._pick(words, parts, sorts), where=False)
        if kind == HAPPENS and self.events:
            return self._tell(None)
        if kind in (EVERY, COUNT) and explained:
            return self._count(kind, explained[0])
        thing = self._pick(words, parts, sorts)
        if thing is None:
            return speak("lost", {})
        if kind in (IDENTIFY, WHO):
            self.last = thing
            self.question = (IDENTIFY, [], [])
            return speak("name", {"<1>": [thing.name]})
        acts = [self.ear.acts[w] for w, p, s in zip(words, parts, sorts) if s == "act"]
        if kind in (CONFIRM, SO, EITHER) and said:
            kind = kind if kind == EITHER else CONFIRM
            return self._about(thing, kind, said, ["not"] if denied and kind == CONFIRM else [])
        return self._about(thing, DESCRIBE, [], acts[:1])

    # -- Answers about one thing or several ----------------------------------------------------------

    def _about(self, thing: Entity, kind: str, said: List[str], how: List[str]) -> str:
        speak, self.last, self.question = self.voice.say, thing, (kind, said, how)
        if kind == IDENTIFY:
            return speak("name", {"<1>": [thing.name]})
        slots: Message = {"<1>": [thing.name]}
        if kind == EITHER:
            best = said[int(np.argmax(self.lexicon.senses[THING].answer(np.array([self.lexicon.ids[w] for w in said]), thing.seen)[:, 0]))]
            return speak("quality", {**slots, "<q>": [best]})
        if kind == CONFIRM:
            true = self.likely(said[:1], thing.seen)[0] >= self.CHECKED
            if how:
                return speak("yes not", {**slots, "<q>": said[:1]}) if not true else speak("no quality other", {**slots, "<q>": said[:1]})
            return speak("yes quality" if true else "no quality", {**slots, "<q>": said[:1]})
        qualities = self._qualities(thing, how[0] if how else None)
        if not qualities:
            return speak("lost", {})
        if how:
            verb = self._sense_verb(how[0])
            return speak("sensed", {**slots, "<act>": [verb], "<q>": qualities})
        return speak("quality", {**slots, "<q>": qualities})

    def _sense_verb(self, act: str) -> str:
        """ "tastes": the word for it that was heard between a thing and a quality."""
        return next((w for w, a in self.ear.acts.items() if a == act and w == SENSE_VERBS[act] + "s"), SENSE_VERBS[act] + "s")

    _ORGANS = {"look_see": 0, "touch_feel": 1, "taste_bite": 2, "listen_hear": 3}

    def _organ(self, words: Sequence[str]) -> np.ndarray:
        """Through which organ (eye, skin, tongue, ear) each word mostly gets its meaning."""
        s = self.brain.sense_thing
        felt = self.brain.world.senses(self.brain.world.thing())
        sizes = [len(s.eye.encode(felt["image"])), *(len(x.encode(felt[k])) for x, k in ((s.skin, "touch"), (s.tongue, "taste"), (s.ear, "sound")))]
        edges = np.cumsum([0, *sizes])
        on, off = self.lexicon.senses[THING].synapses(np.array([self.lexicon.ids[w] for w in words]))
        strength = np.abs(on - off).reshape(len(words), len(Cells.LEVELS), -1).sum(axis=1)
        return np.array([strength[:, a:b].sum(axis=1) for a, b in zip(edges, edges[1:])]).argmax(axis=0)

    def _qualities(self, thing: Entity, act: Optional[str], most: int = 2) -> List[str]:
        """What stands out about a thing, or about how it looks, feels, tastes or sounds: the surest words, none of them saying the same."""
        if not hasattr(self, "_known"):
            words = [w for w in list(self.lexicon.ids) if self.ear.sort_of(w) == "quality" and self.lexicon.senses[THING].heard[self.lexicon.ids[w]] > 20]
            on, off = self.lexicon.senses[THING].synapses(np.array([self.lexicon.ids[w] for w in words]))
            self._known = words, self._organ(words), np.corrcoef(on - off)
        words, organs, alike = self._known
        likely = self.likely(words, thing.seen)
        fit = self.lexicon.senses[THING].evidence(np.array([self.lexicon.ids[w] for w in words]), thing.seen)[:, 0]
        fits = [i for i in np.lexsort((-fit, -likely)) if likely[i] >= self.CHECKED and (act is None or organs[i] == self._ORGANS[act])]
        out: List[int] = []
        for i in (i for i in fits if words[i] not in self.doubtful):
            # When asked for one sense, the likeliest will do; anything more should be sure
            if likely[i] >= self.SURE or act and not out:
                if len(out) < most and all(alike[i, j] < 0.4 for j in out):
                    out.append(int(i))
        return [words[i] for i in out or (fits[:1] if act else [])]

    def _count(self, kind: str, q: str) -> str:
        speak = self.voice.say
        fits = [e for e in self.scene if self.likely([q], e.seen)[0] >= self.CHECKED]
        if kind == EVERY:
            if self.scene and len(fits) == len(self.scene):
                return speak("yes all", {"<q>": [q]})
            other = next((e for e in self.scene if e not in fits), None)
            return speak("no quality", {"<1>": [other.name], "<q>": [q]}) if other else speak("lost", {})
        if not fits:
            return speak("count none", {"<q>": [q]})
        numbers, ids = list(self.counts), np.array(list(self.counts.values()))
        word = numbers[int(np.argmax(self.lexicon.senses[GROUP].evidence(ids, group_cells(len(fits)) > 0.5)[:, 0]))]
        return speak("count", {"<n>": [word], "<q>": [q]}, one=len(fits) == 1)

    # -- What it is told -------------------------------------------------------------------------------

    def _told(self, words: Sequence[str], parts: Sequence[str], sorts: Sequence[Optional[str]], denied: bool) -> str:
        qualities = [w for w, s, p in zip(words, sorts, parts) if s == "quality" and p != PICKS] or [w for w, s in zip(words, sorts) if s == "quality"]
        new = next((w for w, s, p in zip(words, sorts, parts) if s == NEW and p == NOUN), None)
        if new is None and NOUN not in sorts:
            new = next((w for w, s in zip(words, sorts) if s == NEW), None)
        if new is not None:        # a kind of thing it never met
            thing = self._meet(new, qualities)
        else:
            thing = self._pick(words, parts, sorts)
            if thing is not None and qualities:
                self.claim = thing, qualities[0], denied, thing.seen, list(thing.told)
            if thing is None or denied:
                self.last = thing or self.last
                return self.voice.say("okay", {})
            if all(e is not thing for e in self.scene):
                self.scene.append(thing)
            thing.seen = self.imagine(qualities, THING, thing.seen)
            thing.told += qualities
        self.last = thing
        return self.voice.say("noted", {"<1>": [thing.name], "<q>": qualities[:1]})

    def _meet(self, name: str, qualities: Sequence[str]) -> Entity:
        """Hear of a kind of thing it never met."""
        thing = Entity(self.imagine(qualities, THING), name, list(qualities))
        i = self.lexicon.hear([name])
        self.lexicon.senses[THING].learn(i, thing.seen)
        self.brain.usual_size[int(i[0])] = (1, 3.0)
        self.ear._sorts.pop(name, None)
        self.scene.append(thing)
        self.last = thing
        return thing

    def _happened(self, words: Sequence[str], sorts: Sequence[Optional[str]]) -> str:
        """Imagine what it is told, and remember the words. Two such things may be told in one sentence."""
        def tells(part: Sequence[Optional[str]]) -> bool:
            return NOUN in part and any(s in part for s in (WHERE, MOVE, NEW))

        for k, w in enumerate(words):
            if w in ("and", ",") and words[k + 1] != "it" and tells(sorts[:k]) and tells(sorts[k + 1:]):
                self._happened(words[:k], sorts[:k])
                return self._happened(words[k + 1:], sorts[k + 1:])
        parts = self._parts_of(words)
        named = {
            role: next((e for e in self.scene if e.name == noun), None) or Entity(self._typical(noun), noun) for noun, role in parts.items()
        }
        said = [w for w, s in zip(words, sorts) if s in (WHERE, MOVE, NEW)]
        known = [w for w in said if w in self.lexicon.ids and self.ear.sort_of(w) in (WHERE, MOVE)]
        fired = {sense: self.imagine([w for w in known if self.lexicon.clarity(w)[sense] >= self.lexicon.CLEAR], sense) for sense in (WHERE, MOVE)}
        self.events.append(Event(named[FIRST], named.get(SECOND), fired, told=True, words=tuple(said)))
        self.ear.told_of += said
        self.ear._sorts = {w: s for w, s in self.ear._sorts.items() if s not in (NEW, "act")}
        return self.voice.say("okay", {})

    def _parts_of(self, words: Sequence[str], alone: bool = True) -> Dict[str, str]:
        """Which part each of the one or two that a sentence names has in what it tells. One `alone` is the one who does it."""
        marks, at = self._outline(words)
        where = {w: k for k, w in list(enumerate(words))[::-1] if self.ear.sort_of(w) == NOUN}
        nouns = sorted(where, key=where.get)[:2]
        if not nouns or alone and len(nouns) == 1:
            return {n: FIRST for n in nouns}
        cues = [self._place_cues(marks, at[where[n]]) for n in nouns]
        if len(nouns) == 1:
            return {nouns[0]: self.takes.sort(cues)[0][0] or FIRST}
        lead = np.subtract(*([e for _, e in self.takes.sort(cues, [frozenset({role})] * 2)] for role in ROLES))
        first = int(np.argmax(lead))
        return {nouns[first]: FIRST, nouns[1 - first]: SECOND}

    def _seeks(self, words: Sequence[str]) -> str:
        """Whom a question asks for: not the one that it names, or if it names nobody, the one that "who" stands for."""
        parts = self._parts_of(words, alone=False)
        if len(parts) == 1:
            return SECOND if FIRST in parts.values() else FIRST
        return self.asks_for.sort([self._asking_cues(self._outline(words)[0])])[0][0] or FIRST

    def _same(self, a: str, b: str) -> bool:
        """Whether two words are for the same doing or place: by their sound, or by what they evoke."""
        if a == b:
            return True
        ids = [self.lexicon.ids.get(w) for w in (a, b)]
        sorts = [self.ear.sort_of(w) for w in (a, b)]
        if sorts != [MOVE, MOVE]:
            return False
        if self.ear.sounds_like(a, b):
            return True
        if None in ids or not all(w in self.usual or w in self.endings for w in (a, b)):
            return False
        on, off = self.lexicon.senses[MOVE].synapses(np.array(ids))
        return float(np.corrcoef(on - off)[0, 1]) > 0.8

    def _who_of(self, told: Sequence[Event], words: Sequence[str], ways: Sequence[str]) -> Optional[Entity]:
        """The one asked for in what was told: in the last event that has the most of the question's words in it."""
        seek = self._seeks(words)
        named = [w for w in words if self.ear.sort_of(w) == NOUN]

        def fits(e: Event) -> Tuple[int, int]:
            given = e.second if seek == FIRST else e.first
            return sum(given is not None and given.name == n for n in named), sum(any(self._same(w, x) for x in e.words) for w in ways)

        best = max(told[::-1], key=fits)
        return best.first if seek == FIRST or best.second is None else best.second

    # -- What happens ------------------------------------------------------------------------------------

    def _best(self, words: Sequence[str], ids: Sequence[int], event: Event, senses: Sequence[str] = (WHERE, MOVE)) -> Tuple[str, float]:
        """The word or phrase that the film speaks for most, and how strongly. All are compared at once, computed directly."""
        fit = sum(self.lexicon.senses[s].evidence(np.array(ids), event.fired[s])[:, 0] for s in senses)
        best = int(np.argmax(fit))
        return words[best], float(fit[best])

    def _doing_words(self) -> Dict[str, str]:
        """The forms that follow "is", and for each of them what usually comes next: the other thing, a phrase for a place, or nothing."""
        after: Dict[str, Counter] = defaultdict(Counter)
        for (before, then), heard in self.voice.between.items():
            if before == "is":
                for w, n in heard.items():
                    if self.ear.sort_of(w) == MOVE:
                        after[w][then] += n
        return {
            w: "<2>" if c["the"] + c["<quality>"] > 0.5 * sum(c.values()) else "<where>" if c["<where>"] else END
            for w, c in after.items() if c.most_common(1)[0][0] != "by"
        }

    def _statement(self, event: Event, where: Optional[bool] = None) -> Tuple[str, Message, float]:
        """
        How to tell where the first thing is (`where`), what it does (`where` is False), or whichever
        of the two the film speaks for more, and how strongly it does.
        """
        slots: Message = {"<1>": [event.first.name], **({"<2>": [event.second.name]} if event.second else {})}
        places = [p for p in self.phrases if p not in self.ways]
        place, there = self._best(places, [self.phrases[p] for p in places], event)
        out = ("place", {**slots, "<where>": [place]}, there)
        doing = self._doing_words()
        if where or not doing:
            return out
        for ending in ("<2>", "<where>", END):
            words = [w for w, then in doing.items() if then == ending]
            if not words or ending == "<2>" and not event.second:
                continue
            word, fit = self._best(words, [self.lexicon.ids[w] for w in words], event, (WHERE, MOVE) if ending == "<2>" else (MOVE,))
            said = {**slots, "<how>": [word]}
            if ending == "<where>" and self.ways and event.second:
                ways = sorted(self.ways)
                way, there = self._best(ways, [self.phrases[p] for p in ways], event, (WHERE,))
                if there > 0:
                    said["<where>"], fit = [way], fit + there
            if ending == END or ending == "<where>" and "<where>" not in said:
                said.pop("<2>", None)
            if where is False and out[0] == "place" or fit > out[2]:
                out = ("doing", said, fit)
        return out

    def _tell(self, thing: Optional[Entity], where: Optional[bool] = None) -> str:
        events = [e for e in self.events if thing is None or e.first is thing or e.first.name == thing.name]
        if not events:
            return self.voice.say("lost", {})
        if thing is not None:
            events = [events[-1] if events[-1].told else events[0]]
        kind, slots, _ = max((self._statement(e, where) for e in events), key=lambda x: x[2])
        self.last = next(e.first for e in events if e.first.name == slots["<1>"][0])
        return self.voice.say(kind, slots)

    def _is_so(self, words: Sequence[str], parts: Sequence[str]) -> str:
        words = [w for w, p in zip(words, parts) if p != LITTLE or self.ear.sort_of(w) not in (WHERE, MOVE)]      # "am i right that ..."
        event, fits = self._relate(words)
        if event is None:
            return self.voice.say("lost", {})
        self.last = event.first
        about = [self.ear.sort_of(w) for w in words]
        other = [e for e in self.events if not fits and not e.told and e.first is event.second and e.second is event.first]
        kind, slots, _ = max((self._statement(e, where=True if MOVE not in about else False if fits else None) for e in (event, *other)), key=lambda x: x[2])
        if not fits:                  # what it would say itself of what it sees is so
            answer = {w for said in slots.values() for x in said for w in x.split()}
            asked = {w for w, s in zip(words, about) if s in (NOUN, MOVE, WHERE)}
            fits = kind == "doing" and slots["<1>"][0] == event.first.name and len(answer) == len(asked) and all(any(self._same(w, a) for a in answer) for w in asked)
        if event.told and not (event.second and event.first):
            return self.voice.say("yes" if fits else "no", {})
        return self.voice.say(f"{'yes' if fits else 'no'} {kind}", slots)

    # -- Undoing ------------------------------------------------------------------------------------------

    def remember(self) -> tuple:
        """All that a conversation can change about what words mean, for `forget_since`."""
        kept = {s: {name: getattr(m, name).copy() for name in (*m.OF_WORDS, "common")} | {"all": m.all} for s, m in self.lexicon.senses.items()}
        return dict(self.lexicon.ids), kept, dict(self.ear.acts), set(self.ear.little), dict(self.brain.usual_size)

    def forget_since(self, before: tuple) -> None:
        """Go back to what words meant at the time of `remember`, so that one test teaches nothing for the next."""
        self.start_over()
        ids, kept, acts, little, sizes = before
        if len(ids) == len(self.lexicon.ids) and acts == self.ear.acts:
            return
        self.lexicon.ids, self.ear.acts, self.ear.little, self.brain.usual_size = dict(ids), dict(acts), set(little), dict(sizes)
        for s, m in self.lexicon.senses.items():
            for name, x in kept[s].items():
                setattr(m, name, x if name == "all" else x.copy())
        self.ear._sorts.clear()
