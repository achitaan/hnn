"""
What somebody most likely wants, from any words in it that say something, in whatever order they come.

The older circuits (`Listener`, `Switchboard`) go by which words stand next to which, as in the sentences they were taught.
That is precise, but people hardly ever use just those. `Gist` listens the other way round: every
word counts wherever it stands, and with it what the brain knows about the word from its dictionary ("rinse":
wash, water), so that a word no lesson had can still say something.

What it learns from:

  real instructions   what people told each other to do in a household, and what then became of the thing
                      (`language.instructions`). Nobody says which words mean what
  its first lessons   the sentences that the other circuits learned from, with what they want
  talk                real things said to children that ask nothing of it, some of them around the lessons,
                      because people do not come straight to the point
  being answered      whatever it had to ask about ("do you want me to cool the pillow ?")

The answer is a spiking `Sorter`'s. How far the winner is ahead tells how sure it is (`Hunch.lead`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.conversation import Listener, spelled_out
from neurogenesis.conversation.goals import LESSONS as WISH_LESSONS, say as say_wish, ways_to_say
from neurogenesis.conversation.lessons import ADD, DESCRIBE, IDENTIFY, SAME, KINDS as LESSON_KINDS, build_lessons
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.language.instructions import NOTHING, TAKE, heard
from neurogenesis.language.word_store import WordStore
from neurogenesis.mind.lessons import HAPPEN, HOW, MAKE, WHY, WISH, build
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.world.home_world import Goal
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS

Heard = Tuple[str, List[str]]      # what is wanted, and the words

_STOPS = frozenset(".?!;,")
_SAID = {"quality": "<quality>", "thing": "<thing>"}
UNHEARD = "<new>"


def _roots(word: str) -> List[str]:
    """What may be left of it without an ending: "heating" is about heat, "rinsed" about rinse."""
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) > 2:
            root = word[:-len(ending)]
            return [root, root + "e"] if ending != "s" else [root]
    return []


@dataclass(frozen=True)
class Hunch:
    wants: str              # one of `Gist.kinds`
    lead: float             # over the runner-up, in synapses of full strength
    instead: str            # the runner-up


def words_of(text: str) -> List[str]:
    return tokenize_text(spelled_out(text).replace("!", "."))


class _Loose(Sorter):
    ROOMY = True            # long sentences have many cues


def weigh(sorter: Sorter, cues: Sequence[Tuple[str, ...]], possible: FrozenSet[str], otherwise: str) -> Hunch:
    """What the circuit takes it for, and how far that is ahead: the others race again without the winner, then both by themselves."""
    best = sorter.sort([cues], [possible])[0][0] or otherwise
    rest = possible - {best}
    if not rest:
        return Hunch(best, float("inf"), best)
    second = sorter.sort([cues], [rest])[0][0] or otherwise
    (_, first), (_, later) = sorter.sort([cues] * 2, [frozenset({best}), frozenset({second})])
    return Hunch(best, (first - later) * (1.1 * (len(cues) + 1) + sorter.MARGIN), second)


def by_the_order_of_words(ear: Listener, words: Sequence[str]) -> Tuple[Hunch, float]:
    """What the older circuit (`Listener`) takes it for, and how much of it, word next to word, it has heard before."""
    words = [ear.heard_as(w) for w in words]
    sorts = ear.sorts_of(words)
    shape = ear._shape(words, sorts)
    cues = ear._sentence_cues(shape, ear._in_short(shape, ear._parts(shape, sorts, "?")))
    known = [c in ear.wants.cues for c in cues if c[0] in ("pair", "three")]
    possible = ear._may_want(sorts, False, words[-1] == "?", "it" in words, ear._does(words, sorts))
    return weigh(ear.wants, cues, possible, DESCRIBE), float(np.mean(known))


class Trust:
    """
    A tally of how often each of the two ways to listen was right where they disagreed, by how much surer one was, and of what. Counted,
    not spiking. With few cases just like this one, it goes by all that are like it in the first respects.
    """
    WEIGHT = 4.0         # cases that the more general tally counts for

    def __init__(self) -> None:
        self.tally: Dict[Tuple[str, ...], List[int]] = {}      # how often the first way was right, the second, and of how many

    def note(self, case: Tuple[str, ...], first: bool, second: bool) -> None:
        for n in range(len(case) + 1):
            kept = self.tally.setdefault(case[:n], [0, 0, 0])
            kept[:] = [kept[0] + first, kept[1] + second, kept[2] + 1]

    def of(self, case: Tuple[str, ...]) -> Tuple[float, float]:
        first = second = 0.5
        for n in range(len(case) + 1):
            one, other, all_ = self.tally.get(case[:n], (0, 0, 0))
            first, second = (one + self.WEIGHT * first) / (all_ + self.WEIGHT), (other + self.WEIGHT * second) / (all_ + self.WEIGHT)
        return first, second


def level(value: float, steps: Sequence[float]) -> str:
    return str(sum(value >= s for s in steps))


class Gist:
    LR = (0.10, 0.01)
    FAMILIAR, CLEAR = 0.6, 1.5     # when to believe the older circuit about something overheard
    TALKED_AROUND = 0.2     # how often something else is said around a lesson
    UNKNOWN = 0.05          # how often each word is missed, so that others are learned too
    LIVED_LR = 0.05         # for what it learns from being answered ...
    LIVED_TIMES = 5         # ... which it goes over so many times, each time together with ...
    REHEARSED = 3           # ... so many of its old lessons
    HEARD = 3               # in so many lessons a word must have been to be known by itself
    NEW_WORD = 0.15         # how often a quality in a lesson is taken for a word it never heard
    ODD = 0.1               # how often a lesson is imagined in a situation that it does not suit
    ROOM = 1000             # lessons it can keep in mind for that

    def __init__(self, ear: Listener, words: Optional[WordStore], kinds: Sequence[str], seed: int = 0):
        self.ear, self.words, self.kinds, self.seed = ear, words, tuple(kinds), seed
        self.wants = _Loose(self.kinds, seed + 11, n_cues=8192, use_cpp=ear.model.backend == "cpp")
        self.rng = np.random.default_rng(seed + 250_000)
        self._described: Dict[str, Tuple[str, ...]] = {}
        self.common: Set[str] = set()       # words heard so often that a dictionary adds nothing
        self.memories: List[Heard] = []
        self.talk: List[List[str]] = []     # short things that people say around what they want
        self.heard: Set[str] = set()        # words that some lessons had, so that it can go by the word itself
        self.trust = Trust()

    # -- What there is to go by ------------------------------------------------------
    def _look_up(self, words: Sequence[str]) -> None:
        new = [w for w in dict.fromkeys(words) if w not in self._described and w.isascii() and w.isalpha()]
        if new and self.words is not None:
            for w, d in zip(new, self.words.describe(new)):
                self._described[w] = tuple(sorted(d))

    def shape(self, words: Sequence[str]) -> List[str]:
        """The sentence with every known thing and quality as just that, and every word it hardly ever heard as a new one."""
        said = [_SAID.get(self.ear.sort_of(w) or "", self.ear.heard_as(w)) for w in words]
        return [UNHEARD if self.heard and w.isalnum() and w not in self.heard else w for w in said]

    def cues(self, words: Sequence[str], shape: Optional[Sequence[str]] = None, lost: FrozenSet[int] = frozenset(),
             around: Optional[bool] = None) -> List[Tuple[str, ...]]:
        """`around`: whether the thing in the sentence, or something as it says, is there; None if it speaks of nothing like that."""
        shape = self.shape(words) if shape is None else shape
        named = [w if s == UNHEARD else s for w, s in zip(words, shape)]
        self._look_up([s for s in named if s not in self.common])
        said = [w for i, w in enumerate(shape) if i not in lost]
        plain = [w for w in said if w not in _STOPS]
        cues: List[Tuple[str, ...]] = [("has", w) for w in plain]
        cues += [("like", d) for i, w in enumerate(named) if i not in lost and w not in _STOPS and w not in self.common for d in (w, *_roots(w), *self._described.get(w, ()))]
        cues += [("like", x) for i, (w, s) in enumerate(zip(words, shape)) if s == "<quality>" and i not in lost for x in (w, self.ear.meaning(w) or w)]
        cues += [("pair", a, b) for a, b in zip(["<start>", *said], [*said, "<end>"])]
        cues += [("does", "touch, taste, look or listen") for i, w in enumerate(words) if i not in lost and self.ear.sort_of(w) == "act"]
        cues += [("near", a, b) for i, a in enumerate(plain) for b in plain[i + 2:i + 4]]
        cues += [("first", *plain[:1]), ("ends", *shape[-1:]), ("holds", *(str(x in plain) for x in ("<thing>", "it", "<quality>", UNHEARD)), *shape[-1:])]
        if around is not None:
            what = "the thing is" if "<thing>" in shape else "something like that is"
            cues += [("around", what, str(around)), *(("around", str(around), w) for w in plain)]
        return list(dict.fromkeys(cues))

    # -- Learning ----------------------------------------------------------------------
    def _talked_around(self, words: Sequence[str]) -> List[str]:
        """With something else said before or after it."""
        if not self.talk or self.rng.random() > self.TALKED_AROUND:
            return list(words)
        extra = self.talk[int(self.rng.integers(len(self.talk)))]
        joint = [[","], ["."], []][int(self.rng.integers(3))]
        if self.rng.random() < 0.6:
            return [*extra, *joint, *words]
        return [*words, *extra, "."]

    def lessons(self, goals: Sequence[Goal], n: int, events: Sequence[str], talk: Sequence[List[str]] = ()) -> List[Heard]:
        """About `n` for each of its kinds. `talk`: things people say that ask nothing."""
        rng = self.rng
        out = [(lesson.kind, list(lesson.words)) for lesson in build_lessons(len(LESSON_KINDS) * n, self.seed + 5)]
        slots = {"n": CORE_CONCEPTS, "q": ATTRIBUTE_WORDS, "e": sorted(events)}
        if events:
            for call in (HOW, WHY, MAKE):
                out += [(call, words) for words in build(call, n, slots, rng)]
            out += [(next(w for w in words if w in events), words) for words in build(HAPPEN, n // 2, slots, rng)]
        for _ in range(n if goals else 0):
            goal = goals[rng.integers(len(goals))]
            ways = ways_to_say(goal)
            wordings = WISH_LESSONS[ways[rng.integers(len(ways))]]
            out.append((WISH, list(say_wish(goal, wordings[rng.integers(len(wordings))], rng).words)))
            # What is said about "something cold" can be said about "the apple" just as well
            wording = str(rng.choice(WISH_LESSONS["unspoken"]))
            named = f"{('the', 'a', 'my', 'some')[int(rng.integers(4))]} {CORE_CONCEPTS[int(rng.integers(len(CORE_CONCEPTS)))]}"
            for phrase in ("something {q}", "a {q} thing", "one that is {q}"):
                wording = wording.replace(phrase, named)
            out.append((WISH, wording.split()))
        told: Dict[str, List[str]] = {}
        for what, text in heard("train"):
            if what in self.kinds:
                told.setdefault(what, []).append(text)
        for what, texts in told.items():
            for i in rng.permutation(len(texts))[:n]:
                thing = CORE_CONCEPTS[int(rng.integers(len(CORE_CONCEPTS)))]
                out.append((what, words_of(texts[i].replace("{a}", thing))))
        return out + [(NOTHING, talk[int(i)]) for i in rng.integers(len(talk), size=n if len(talk) else 0)]

    def overhear(self, utterances: Sequence[List[str]]) -> List[Heard]:
        """
        What people really say about qualities, with what the older circuit takes it for, where it is sure and
        most of the sentence is familiar to it. The rest of such a sentence is what there is to learn.
        """
        out = []
        for words in utterances:
            words = self.ear.plain(words)
            if sum(self.ear.sort_of(w) == "quality" for w in words) == 1:
                hunch, familiar = by_the_order_of_words(self.ear, words)
                if familiar >= self.FAMILIAR and hunch.lead > self.CLEAR:
                    out.append((hunch.wants, words))
        return out

    def imagined(self, wants: str, words: Sequence[str]) -> Tuple[str, Optional[bool]]:
        """
        In what situation somebody may have said this: whether what they speak of is there. People mostly tell of a new
        thing, or want one, when it is not there yet, ask which one is red when something is, and speak of things that are
        there otherwise. Told to take a thing that is not there, one has to get it first.
        """
        sorts = {self.ear.sort_of(w) for w in words}
        odd = self.rng.random() < self.ODD
        if "thing" in sorts:
            around = self.rng.random() < 0.5 if wants == TAKE else (wants not in (ADD, WISH)) != odd
        elif "quality" in sorts and wants in (WISH, IDENTIFY, SAME):
            around = (wants != WISH) != odd
        elif "quality" in sorts:
            around = self.rng.random() < 0.5
        else:
            return wants, None
        return WISH if wants == TAKE and "thing" in sorts and not around else wants, bool(around)

    def wording(self, words: Sequence[str], events: Sequence[str] = ()) -> str:
        """What two lessons share that differ only in what they are about."""
        return " ".join("<event>" if w in events else w for w in self.shape(words))

    def learn(self, lessons: Sequence[Heard], lr: Tuple[float, float] = LR) -> None:
        often: Dict[str, int] = {}
        for _, words in lessons:
            for w in set(words):
                often[w] = often.get(w, 0) + 1
        self.talk = [words for wants, words in lessons if wants == NOTHING and len(words) <= 5]
        self.common |= {w for w, k in often.items() if k > 0.01 * len(lessons)}
        self.heard |= {w for w, k in often.items() if k >= self.HEARD}
        order = self.rng.permutation(len(lessons))
        for i, now in zip(order, np.geomspace(*lr, len(order))):
            wants, words = lessons[int(i)]
            self._practise(wants, words if wants == NOTHING else self._talked_around(words), now)
        self.memories = [*self.memories, *(lessons[int(i)] for i in order)]
        self.memories = [self.memories[int(i)] for i in self.rng.permutation(len(self.memories))[:self.ROOM]]

    def _practise(self, wants: str, words: Sequence[str], lr: float, around: Optional[bool] = None) -> None:
        """`around` is made up if it is not given."""
        if around is None:
            wants, around = self.imagined(wants, words)
        lost = frozenset(int(j) for j in np.flatnonzero(self.rng.random(len(words)) < self.UNKNOWN))
        shape = [UNHEARD if w == "<quality>" and self.rng.random() < self.NEW_WORD else w for w in self.shape(words)]
        self.wants.practise([self.cues(words, shape, lost, around)], [wants], lr)

    def be_told(self, wants: str, words: Sequence[str], around: Optional[bool] = None) -> None:
        """Somebody made clear what they wanted with these words."""
        for _ in range(self.LIVED_TIMES):
            self._practise(wants, words, self.LIVED_LR, around)
            for i in self.rng.integers(len(self.memories), size=self.REHEARSED if self.memories else 0):
                self._practise(*self.memories[int(i)], self.LIVED_LR)
        self.memories = [*self.memories, (wants, list(words))][-self.ROOM:]

    # -- Understanding -------------------------------------------------------------------
    def hunch(self, words: Sequence[str], possible: Optional[FrozenSet[str]] = None, around: Optional[bool] = None) -> Hunch:
        return weigh(self.wants, self.cues(words, around=around), frozenset(self.kinds if possible is None else possible & {*self.kinds}), NOTHING)

    # -- Saving ---------------------------------------------------------------------------
    def state(self) -> Dict[str, object]:
        return {"seed": self.seed, "kinds": self.kinds, "wants": self.wants.state(), "common": sorted(self.common), "heard": sorted(self.heard), "memories": self.memories,
                "trust": [[*k, *v] for k, v in self.trust.tally.items()]}

    @classmethod
    def restore(cls, ear: Listener, words: Optional[WordStore], state: Dict[str, object], weights: np.ndarray) -> "Gist":
        gist = cls(ear, words, state["kinds"], state["seed"])
        gist.wants.restore(state["wants"], weights)
        gist.common, gist.heard, gist.memories = {*state["common"]}, {*state["heard"]}, [(k, list(w)) for k, w in state["memories"]]
        gist.trust.tally = {tuple(k): v for *k, first, second, all_ in state["trust"] for v in [[first, second, all_]]}
        return gist
