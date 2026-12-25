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
from neurogenesis.conversation.lessons import DESCRIBE, build_lessons
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.language.instructions import NOTHING, heard
from neurogenesis.language.word_store import WordStore
from neurogenesis.mind.lessons import HAPPEN, HOW, MAKE, WHY, WISH, build
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.world.home_world import Goal
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS

Heard = Tuple[str, List[str]]      # what is wanted, and the words

_STOPS = frozenset(".?!;,")
_SAID = {"quality": "<quality>", "thing": "<thing>"}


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
    A tally of how often each of the two ways to listen was right, by what it said and how sure and familiar
    it was. Counted, not spiking. With few cases of just this sort, it goes by all alike ones.
    """
    WEIGHT = 4.0         # cases that the more general tally counts for

    def __init__(self) -> None:
        self.tally: Dict[Tuple[str, ...], List[int]] = {}

    def note(self, case: Tuple[str, ...], right: bool) -> None:
        for n in range(1, len(case) + 1):
            kept = self.tally.setdefault(case[:n], [0, 0])
            kept[0] += right
            kept[1] += 1

    def of(self, case: Tuple[str, ...]) -> float:
        trust = 0.5
        for key in (case[:1], case[:2], case):
            right, all_ = self.tally.get(key, (0, 0))
            trust = (right + self.WEIGHT * trust) / (all_ + self.WEIGHT)
        return trust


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
    ROOM = 1000             # lessons it can keep in mind for that

    def __init__(self, ear: Listener, words: Optional[WordStore], kinds: Sequence[str], seed: int = 0):
        self.ear, self.words, self.kinds, self.seed = ear, words, tuple(kinds), seed
        self.wants = _Loose(self.kinds, seed + 11, n_cues=8192, use_cpp=ear.model.backend == "cpp")
        self.rng = np.random.default_rng(seed + 250_000)
        self._described: Dict[str, Tuple[str, ...]] = {}
        self.common: Set[str] = set()       # words heard so often that a dictionary adds nothing
        self.memories: List[Heard] = []
        self.trust = Trust()

    # -- What there is to go by ------------------------------------------------------
    def _look_up(self, words: Sequence[str]) -> None:
        new = [w for w in dict.fromkeys(words) if w not in self._described and w.isascii() and w.isalpha()]
        if new and self.words is not None:
            for w, d in zip(new, self.words.describe(new)):
                self._described[w] = tuple(sorted(d))

    def shape(self, words: Sequence[str]) -> List[str]:
        """The sentence with every known thing and quality as just that."""
        return [_SAID.get(self.ear.sort_of(w) or "", w) for w in words]

    def cues(self, words: Sequence[str], shape: Optional[Sequence[str]] = None, lost: FrozenSet[int] = frozenset()) -> List[Tuple[str, ...]]:
        shape = self.shape(words) if shape is None else shape
        self._look_up([s for s in shape if s not in self.common])
        said = [w for i, w in enumerate(shape) if i not in lost]
        plain = [w for w in said if w not in _STOPS]
        cues: List[Tuple[str, ...]] = [("has", w) for w in plain]
        cues += [("like", d) for w in plain if w not in self.common for d in (w, *_roots(w), *self._described.get(w, ()))]
        cues += [("like", x) for i, (w, s) in enumerate(zip(words, shape)) if s == "<quality>" and i not in lost for x in (w, self.ear.meaning(w) or w)]
        cues += [("pair", a, b) for a, b in zip(["<start>", *said], [*said, "<end>"])]
        cues += [("near", a, b) for i, a in enumerate(plain) for b in plain[i + 2:i + 4]]
        cues += [("first", *plain[:1]), ("ends", *shape[-1:]), ("holds", *(str(x in plain) for x in ("<thing>", "it", "<quality>")), *shape[-1:])]
        return list(dict.fromkeys(cues))

    # -- Learning ----------------------------------------------------------------------
    def _talked_around(self, words: List[str], talk: Sequence[List[str]]) -> List[str]:
        if not talk or self.rng.random() > self.TALKED_AROUND:
            return words
        extra = talk[int(self.rng.integers(len(talk)))]
        joint = [[","], ["."], []][int(self.rng.integers(3))]
        if self.rng.random() < 0.6:
            return [*extra, *joint, *words]
        return [*words, *extra, "."]

    def lessons(self, goals: Sequence[Goal], n: int, events: Sequence[str], talk: Sequence[List[str]] = ()) -> List[Heard]:
        """About `n` for each of its kinds. `talk`: things people say that ask nothing."""
        rng = self.rng
        short = [t for t in talk if len(t) <= 5]
        out = [(lesson.kind, self._talked_around(list(lesson.words), short)) for lesson in build_lessons(6 * n, self.seed + 5)]
        slots = {"n": CORE_CONCEPTS, "q": ATTRIBUTE_WORDS, "e": sorted(events)}
        if events:
            for call in (HOW, WHY, MAKE):
                out += [(call, self._talked_around(words, short)) for words in build(call, n, slots, rng)]
            out += [(next(w for w in words if w in events), self._talked_around(words, short)) for words in build(HAPPEN, n // 2, slots, rng)]
        for _ in range(n if goals else 0):
            goal = goals[rng.integers(len(goals))]
            ways = ways_to_say(goal)
            wordings = WISH_LESSONS[ways[rng.integers(len(ways))]]
            out.append((WISH, self._talked_around(list(say_wish(goal, wordings[rng.integers(len(wordings))], rng).words), short)))
            # What is said about "something cold" can be said about "the apple" just as well
            wording = str(rng.choice(WISH_LESSONS["unspoken"]))
            named = f"{('the', 'a', 'my', 'some')[int(rng.integers(4))]} {CORE_CONCEPTS[int(rng.integers(len(CORE_CONCEPTS)))]}"
            for phrase in ("something {q}", "a {q} thing", "one that is {q}"):
                wording = wording.replace(phrase, named)
            out.append((WISH, self._talked_around(wording.split(), short)))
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

    def learn(self, lessons: Sequence[Heard]) -> None:
        often: Dict[str, int] = {}
        for _, words in lessons:
            for w in set(words):
                often[w] = often.get(w, 0) + 1
        self.common = {w for w, k in often.items() if k > 0.01 * len(lessons)}
        order = self.rng.permutation(len(lessons))
        for i, lr in zip(order, np.geomspace(*self.LR, len(order))):
            self._practise(*lessons[int(i)], lr)
        self.memories = [lessons[int(i)] for i in order[:self.ROOM]]

    def _practise(self, wants: str, words: Sequence[str], lr: float) -> None:
        lost = frozenset(int(j) for j in np.flatnonzero(self.rng.random(len(words)) < self.UNKNOWN))
        self.wants.practise([self.cues(words, lost=lost)], [wants], lr)

    def be_told(self, wants: str, words: Sequence[str]) -> None:
        """Somebody made clear what they wanted with these words."""
        for _ in range(self.LIVED_TIMES):
            self._practise(wants, words, self.LIVED_LR)
            for i in self.rng.integers(len(self.memories), size=self.REHEARSED if self.memories else 0):
                self._practise(*self.memories[int(i)], self.LIVED_LR)
        self.memories = [*self.memories, (wants, list(words))][-self.ROOM:]

    # -- Understanding -------------------------------------------------------------------
    def hunch(self, words: Sequence[str], possible: Optional[FrozenSet[str]] = None) -> Hunch:
        return weigh(self.wants, self.cues(words), frozenset(self.kinds if possible is None else possible & {*self.kinds}), NOTHING)

    # -- Saving ---------------------------------------------------------------------------
    def state(self) -> Dict[str, object]:
        return {"seed": self.seed, "kinds": self.kinds, "wants": self.wants.state(), "common": sorted(self.common), "memories": self.memories,
                "trust": [[*k, *v] for k, v in self.trust.tally.items()]}

    @classmethod
    def restore(cls, ear: Listener, words: Optional[WordStore], state: Dict[str, object], weights: np.ndarray) -> "Gist":
        gist = cls(ear, words, state["kinds"], state["seed"])
        gist.wants.restore(state["wants"], weights)
        gist.common, gist.memories = {*state["common"]}, [(k, list(w)) for k, w in state["memories"]]
        gist.trust.tally = {tuple(k): v for *k, right, all_ in state["trust"] for v in [[right, all_]]}
        return gist
