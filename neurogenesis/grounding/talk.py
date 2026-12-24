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

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.conversation import NEW, Listener, _CLASS
from neurogenesis.conversation.lessons import (
    ACT, ADD, CONFIRM, DEFINE, DEFINED, DESCRIBE, IDENTIFY, LITTLE, MEANS, PHRASE, PICKS, REMOVE, SAID, SAME, SENSE_VERBS, TELL, THING as NOUN,
)
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.grounding.brain import FIRST, ROLES, SECOND, GroundedBrain
from neurogenesis.grounding.judging import LEVELS, WordCells
from neurogenesis.grounding.meaning import Meanings
from neurogenesis.grounding.senses import MOVE, THING, WHERE, Cells
from neurogenesis.grounding.sentences import Teacher, withheld
from neurogenesis.grounding.talking_lessons import (
    ALL_KINDS, ALL_PARTS, ASKED, COUNT, DENIES, DOING, EITHER, EVENT, EVERY, HAPPENS, ORDER_WORDS, SO, WAY, WHERE_IS, WHO, _GOES, _PART, asked,
    talking_lessons, verb_slots,
)
from neurogenesis.grounding.voice import END, Message, Voice
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.world.everyday_world import ACTING, ADJECTIVES, GOING, PATHS, PLACES, STAYING, Scene, Thing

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


class Ear(Listener):
    """PR 14's `Listener` for words that mean what they evoke in the grounded brain."""

    def __init__(self, brain: GroundedBrain, seed: int = 0):
        self.brain, self.lexicon = brain, brain.lexicon
        self.rng = np.random.default_rng(seed + 3)
        self.wants = Sorter(ALL_KINDS, seed + 1, n_cues=2048)
        self.plays = Sorter(ALL_PARTS, seed + 2, n_cues=4096)
        self.little: Set[str] = set()
        self.acts: Dict[str, str] = {}               # words for looking, feeling, tasting and listening
        self.denying: Dict[str, List[float]] = {}    # how often a little word came with others that did not fit
        self.places: Set[str] = set()                # words in phrases for places
        self._sorts: Dict[str, Optional[str]] = {}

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
                for kept in (m.heard, m.together, m.fits, m.other, m.wary):
                    kept[one] = kept[other]

    def sort_of(self, word: str) -> Optional[str]:
        if word not in self._sorts:
            self._sorts[word] = self._sort(word)
        return self._sorts[word]

    def _sort(self, word: str) -> Optional[str]:
        i = self.lexicon.ids.get(word)
        if i is not None and i in self.brain.usual_size:
            return NOUN
        if word in self.acts:
            return "act"
        n, misfits = self.denying.get(word, (0, 0.0))
        if n >= 5 and misfits > 0.6 * n:
            return NOT
        if word in self.little:
            return None
        if i is None:
            return NEW if word.isalnum() else None
        kind = self.lexicon.kind(word)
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

    @staticmethod
    def _may_want(sorts: Sequence[Optional[str]], puzzled: bool) -> FrozenSet[str]:
        new = NEW in sorts
        thing, quality = new or NOUN in sorts, new or "quality" in sorts
        way = new or WHERE in sorts or MOVE in sorts
        named = sorts.count(NOUN)            # who asks for a thing or for what it does does not name both
        possible = {
            EITHER: sorts.count("quality") + sorts.count(NEW) > 1, EVERY: quality and not named, COUNT: quality and not named,
            WHO: way and named < 2, SO: way and thing, EVENT: way and thing, WHERE_IS: thing and named < 2, DOING: thing and named < 2,
        }
        return Listener._may_want(sorts, puzzled) | frozenset(k for k in ALL_KINDS[8:] if possible.get(k, True))

    @staticmethod
    def _sentence_cues(shape: Sequence[str], short: Sequence[str]) -> List[Tuple[str, ...]]:
        """PR 14's cues, and what stands between two qualities ("hot or cold")."""
        at = [i for i, w in enumerate(shape) if w == "<quality>"]
        between = shape[at[0] + 1:at[-1]] if len(at) > 1 else []
        return Listener._sentence_cues(shape, short) + [("joins", w) for w in dict.fromkeys(between)]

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


class Talk:
    CHECKED = 0.5            # how likely a word must be to be taken as true
    SURE = 0.9               # the same for saying it without being asked
    RIVAL = 0.5              # and what share of the evidence for the best word for it

    def __init__(self, brain: GroundedBrain, seed: int = 0):
        self.brain, self.lexicon, self.seed = brain, brain.lexicon, seed
        self.rng = np.random.default_rng(seed + 9)
        self.ear, self.voice = Ear(brain, seed), Voice(seed)
        self.asks_for = Sorter(ROLES, seed + 6)
        self.phrases: Dict[str, int] = {}               # phrases for places, with their neurons
        self.counts: Dict[str, int] = {}                # the same for "two of them"
        self.ways: Set[str] = set()                     # those of them that tell where something goes
        self.usual: Dict[str, Tuple[str, str]] = {}     # the usual neighbours of words for what happens
        self.doubtful: Set[str] = set()                 # qualities that it has often seen where there were none
        self.start_over()

    # -- Learning to talk -------------------------------------------------------------

    def learn(self, n_lessons: int = 4000, films: int = 4000, guesses: int = 3000) -> "Talk":
        room = len(self.lexicon.senses[THING].heard)
        cells = Cells()
        cells.thresholds, cells.share = np.full(2 * MOST + 2, 0.5, np.float32), np.ones(2 * MOST + 2)
        self.lexicon.senses[GROUP] = Meanings(cells.share, room)
        self.brain.word_cells[GROUP] = WordCells(cells.n, self.seed + 4)
        lessons = talking_lessons(n_lessons, self.seed, self.brain.world.words)
        for lesson in lessons:
            self.lexicon.hear(list(lesson.words))
        self._rows(1500)
        self._denials(600)
        self._guesses(guesses)
        roles = [(w, p in (LITTLE, PHRASE)) for lesson in lessons for w, p in zip(lesson.words, lesson.parts)]
        self.ear.little = {w for w, small in roles if small} - {w for w, small in roles if not small}
        self._listen(films)
        self.ear.learn(lessons)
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

    def _known_pair(self) -> Tuple[str, str]:
        """A quality and a thing whose combination is not withheld for testing."""
        while True:
            q, noun = str(self.rng.choice(list(ADJECTIVES))), str(self.rng.choice(self.brain.world.words))
            if not withheld(q, noun):
                return q, noun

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
            yes = self.likely([q], self.brain.sense(thing))[0] >= self.CHECKED
            if yes != bool(i % 2):
                meanings.correct(self.lexicon.ids[q], bool(yes), 0.1 / (1 + 4 * i / n))

    def _describe(self, n: int) -> None:
        """It says what stands out about things and hears which of its words were wrong. Words that often are, it no longer volunteers."""
        said: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        for _ in range(n):
            thing = self.brain.world.thing()
            for q in self._qualities(Entity(self.brain.sense(thing), thing.word), None, most=3):
                if withheld(q, thing.word):
                    continue
                said[q][0] += 1
                said[q][1] += q in ADJECTIVES and ADJECTIVES[q].holds(thing)
        self.doubtful = {q for q, (times, right) in said.items() if times - right > 1 and right < 0.7 * times}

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
        self.usual = {w: c.most_common(1)[0][0] for w, c in near.items()}
        # Ways to go are the phrases that follow words which can also stand without one ("walks into", but not "stands on")
        free = {w for w, c in near.items() if any(after != "<where>" for _, after in c)}
        self.ways = {p for p, words in follows.items() if sum(n for w, n in words.items() if w in free) >= 2}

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
        """Hear others ask who does what in a film and get a name for an answer: whom did they mean?"""
        world, rng = self.brain.world, self.rng
        items, right, heard = [], [], []
        groups = [WHO, "who goes", "who is there"]
        for i in range(n):
            group = groups[i % 3]
            form = str(rng.choice(ASKED[group]))
            verb = str(rng.choice(GOING if group == "who goes" else ACTING))
            place = str(rng.choice(PATHS if group == "who goes" else PLACES))
            if form in ("who is {doing} ?",) and group == "who goes":
                continue
            a, b = (str(x) for x in rng.choice(world.words, 2, replace=False))
            if withheld(verb, a) or withheld(place, a) or withheld(place, b) or withheld(verb + " done", b):
                continue
            words, _ = asked(form, {"A": a, "B": b, "p": place, **verb_slots(verb)})
            answer = a if "{B}" in form else b if "{A}" in form else b if "{done}" in form else a
            one, two = world.thing(a), world.thing(b)
            seen = np.array([self.brain.sense(one), self.brain.sense(two)])
            fit = self.lexicon.senses[THING].answer(np.array([self.lexicon.ids[answer]]), seen)[0]
            if abs(fit[0] - fit[1]) > self.brain.SURE:
                items.append(self._asking_cues(words))
                right.append(FIRST if fit[0] > fit[1] else SECOND)
        for k in range(3):
            for s in range(0, len(items), 100):
                self.asks_for.practise(items[s:s + 100], right[s:s + 100], lr=0.05 / (1 + k))

    def _asking_cues(self, words: Sequence[str]) -> list:
        """Little words, kinds of content words, and what those for doing something are usually heard with ("pushed" with "by")."""
        shape = []
        for w, m in zip(words, self._marks(words)):
            if m == "<how>":
                shape.append("<how " + " ".join(self.usual.get(w, ("", ""))) + ">")
            elif m not in ("<quality>", "the", "a", "an", ".", "?", ","):
                shape.append(m)
        inner = [w for w in shape if w.startswith("<") or w in ("by", "gets", "got", "does", "did", "is", "was")]
        how = next((i for i, w in enumerate(inner) if w.startswith("<how")), len(inner))
        frame = [("how", *inner[how:how + 1]), ("thing", "<thing>" in inner[:how], "<thing>" in inner[how:]), ("by", "by" in inner)]
        framed = ["<start>", *inner, "<end>"]
        return [*(("has", w) for w in inner), *(("pair", a, b) for a, b in zip(framed, framed[1:])),
                *(("three", *x) for x in zip(framed, framed[1:], framed[2:])), ("all", *inner), *frame,
                (*frame[0], *frame[1]), (*frame[1], *frame[2]), (*frame[0], *frame[1], *frame[2])]

    # -- What is in view -----------------------------------------------------------------

    def start_over(self) -> None:
        self.scene: List[Entity] = []
        self.events: List[Event] = []
        self.last: Optional[Entity] = None
        self.question: Optional[Tuple[str, List[str], List[str]]] = None
        self.puzzle: Optional[Tuple[str, List[str]]] = None

    def look(self, things: Sequence[Thing]) -> None:
        self.start_over()
        self.scene = [Entity(self.brain.sense(t), self.brain.name(t)) for t in things]
        self.last = self.scene[-1] if self.scene else None

    def watch(self, film: Scene) -> None:
        self.look([film.a, film.b])
        a, b = self.scene
        self.events = [Event(a, b, self.brain.watch(film)), Event(b, a, self.brain.watch(film, turned=True))]
        self.last = None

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
        return scene[self.brain.choice.choose(votes, len(scene))]

    def _typical(self, noun: str) -> np.ndarray:
        m, i = self.lexicon.senses[THING], self.lexicon.ids[noun]
        return m.together[i] / max(m.heard[i], 1.0) > 0.5

    def _relate(self, words: Sequence[str], seek: Optional[str] = None) -> Tuple[Optional[Event], bool]:
        """The event a sentence speaks of, seen with the right one of its things in mind first, and whether it is just so."""
        roles = self.brain.roles(words)
        roles = [None if self.ear.sort_of(w) in (None, NOT) else r for w, r in zip(words, roles)]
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
        return best, fits

    # -- One utterance ------------------------------------------------------------------------

    def say(self, text: str) -> str:
        sentences: List[List[str]] = [[]]
        for token in tokenize_text(text.lower().replace("!", ".")):
            sentences[-1].append(token)
            if token in _STOPS:
                sentences.append([])
        return " ".join(self._respond(s) for s in sentences if any(w not in _STOPS for w in s))

    def _respond(self, words: List[str]) -> str:
        speak = self.voice.say
        kind, parts, sorts = self.ear.understand(words, self.puzzle is not None)
        self.understood = kind, parts, sorts
        if kind in (CONFIRM, SO) and SAID not in parts and "quality" in sorts:     # then the last quality is the one asked about
            last = max(i for i, s in enumerate(sorts) if s == "quality")
            parts = [SAID if i == last else p for i, p in enumerate(parts)]
        said = [w for w, p, s in zip(words, parts, sorts) if p == SAID and s == "quality"]
        unknown = [w for w, s, p in zip(words, sorts, parts) if s == NEW and p != LITTLE]
        denied = DENIES in parts

        explained = [w for w, s in zip(words, sorts) if s in ("quality", "act")]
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
        if unknown:
            self.puzzle = (unknown[0], words)
            return speak("ask", {"<word>": [unknown[0]]})
        if kind == EVENT:
            return self._happened(words, sorts)
        if kind == ADD:
            for w in (w for w, s in zip(words, sorts) if s == NOUN):
                if all(e.name != w for e in self.scene):
                    self.scene.append(Entity(self._typical(w), w))
                self.last = next(e for e in self.scene if e.name == w)
            return speak("see", {"<1>": [self.last.name]}) if self.last else speak("lost", {})
        if kind == REMOVE and NOUN in sorts:
            gone = min((w for w, s in zip(words, sorts) if s == NOUN), key=lambda w: all(e.name != w for e in self.scene))
            self.scene = [e for e in self.scene if e.name != gone]
            self.last = None
            return speak("gone", {"<1>": [gone]})
        if kind == SAME and self.question is not None:      # the last question again, about another thing
            thing = self._pick(words, parts, sorts)
            return self._about(thing, *self.question) if thing else speak("lost", {})
        if kind in (WHO, IDENTIFY) and self.events and (WHERE in sorts or MOVE in sorts):
            seek = self.asks_for.sort([self._asking_cues(words)])[0][0]
            event, _ = self._relate(words, seek)
            found = event and (event.first if seek != SECOND else event.second)
            self.last = found or self.last
            return speak("name", {"<1>": [found.name]}) if found else speak("lost", {})
        if kind == SO and self.events:
            return self._is_so(words)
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
            thing = Entity(self.imagine(qualities, THING), new, qualities)
            i = self.lexicon.hear([new])
            self.lexicon.senses[THING].learn(i, thing.seen)
            self.brain.usual_size[int(i[0])] = (1, 3.0)
            self.ear._sorts.pop(new, None)
            self.scene.append(thing)
        else:
            thing = self._pick(words, parts, sorts)
            if thing is None or denied:
                return self.voice.say("okay", {})
            if all(e is not thing for e in self.scene):
                self.scene.append(thing)
            thing.seen = self.imagine(qualities, THING, thing.seen)
            thing.told += qualities
        self.last = thing
        return self.voice.say("noted", {"<1>": [thing.name], "<q>": qualities[:1]})

    def _happened(self, words: Sequence[str], sorts: Sequence[Optional[str]]) -> str:
        """Imagine what it is told. Two such things may be told in one sentence with "and"."""
        for k, w in enumerate(words):
            if w == "and" and all(NOUN in part and (WHERE in part or MOVE in part) for part in (sorts[:k], sorts[k + 1:])):
                self._happened(words[:k], sorts[:k])
                return self._happened(words[k + 1:], sorts[k + 1:])
        roles = self.brain.roles(words)
        named: Dict[str, Optional[Entity]] = {FIRST: None, SECOND: None}
        nouns = [(w, r) for w, r, s in zip(words, roles, sorts) if s == NOUN]
        for i, (noun, role) in enumerate(nouns[:2]):
            if len(nouns) == 1:
                role = FIRST
            elif i and named[role] is not None:
                role = SECOND if role == FIRST else FIRST
            entity = next((e for e in self.scene if e.name == noun), None) or Entity(self._typical(noun), noun)
            named[role] = entity
        if named[FIRST] is None:
            return self.voice.say("lost", {})
        said = [w for w, s in zip(words, sorts) if s in (WHERE, MOVE)]
        fired = {sense: self.imagine([w for w in said if self.lexicon.clarity(w)[sense] >= self.lexicon.CLEAR], sense) for sense in (WHERE, MOVE)}
        self.events.append(Event(named[FIRST], named[SECOND], fired, told=True))
        return self.voice.say("okay", {})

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

    def _is_so(self, words: Sequence[str]) -> str:
        event, fits = self._relate(words)
        if event is None:
            return self.voice.say("lost", {})
        self.last = event.first
        about = [self.ear.sort_of(w) for w in words]
        kind, slots, _ = self._statement(event, where=True if MOVE not in about else False if fits else None)
        if event.told and not (event.second and event.first):
            return self.voice.say("yes" if fits else "no", {})
        return self.voice.say(f"{'yes' if fits else 'no'} {kind}", slots)

    # -- Undoing ------------------------------------------------------------------------------------------

    def remember(self) -> tuple:
        """All that a conversation can change about what words mean, for `forget_since`."""
        kept = {s: [x.copy() for x in (m.heard, m.together, m.common, m.fits, m.other, m.wary)] + [m.all] for s, m in self.lexicon.senses.items()}
        return dict(self.lexicon.ids), kept, dict(self.ear.acts), set(self.ear.little), dict(self.brain.usual_size)

    def forget_since(self, before: tuple) -> None:
        """Go back to what words meant at the time of `remember`, so that one test teaches nothing for the next."""
        self.start_over()
        ids, kept, acts, little, sizes = before
        if len(ids) == len(self.lexicon.ids) and acts == self.ear.acts:
            return
        self.lexicon.ids, self.ear.acts, self.ear.little, self.brain.usual_size = dict(ids), dict(acts), set(little), dict(sizes)
        for s, m in self.lexicon.senses.items():
            *arrays, m.all = kept[s]
            m.heard, m.together, m.common, m.fits, m.other, m.wary = (x.copy() for x in arrays)
        self.ear._sorts.clear()
