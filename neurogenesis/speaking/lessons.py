"""
What a grown-up says about what both can see, for learning to build sentences.

Each lesson is something meant (`Message`) and one way of saying it. Nothing marks which word does
what; `Speaker` finds that out from the words it already knows. Some kinds of message are never
said (`withheld`), to test whether the brain can say something it never heard anything like.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.speaking.meaning import ADVICE, BE, DO, GIVEN, GONE, HERE, KNOWN, MORE, NAME, NEW, Fact, Message, Thing
from neurogenesis.transformer.spiking_transformer import _ATTR_TO_IDX, _OPP_MAP
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS

SENSES: Dict[str, Tuple[str, ...]] = {
    "look": ("red", "yellow", "green", "blue", "brown", "white", "bright", "round"),
    "feel": ("hot", "cold", "soft", "hard", "smooth", "rough", "sharp", "wet", "dry"),
    "taste": ("sweet", "sour", "salty", "bitter", "spicy", "savory"),
    "sound": ("loud", "quiet", "crunchy"),
}
ACTS = ("touch", "hold", "bite", "taste", "look", "listen")
MASS = frozenset({"honey", "coffee", "bread", "chocolate", "ice", "water", "snow", "wood", "soup"})   # "some honey", never "a honey"
_PAST = {"feel": "felt", "hold": "held", "bite": "bit", "see": "saw"}
_PARTICLE = {"look": " at", "listen": " to"}
_NUMBERS = {2: "two", 3: "three", 4: "four"}
_LONG = frozenset({"bitter", "savory", "edible", "hazard"})
_WORD_FOR = {"hazard": "dangerous"}


def spell(stem: str, ending: str) -> str:
    """How a word with an ending is written. Spelling only: which ending belongs there is learned."""
    vowels = "aeiou"
    if ending == "s":
        return stem[:-1] + "ies" if stem.endswith("y") and stem[-2] not in vowels else stem + ("es" if stem.endswith(("s", "x", "z", "ch", "sh")) else "s")
    if ending and ending[0] in vowels:
        if stem.endswith("e"):
            return stem[:-1] + ending
        if stem.endswith("y") and stem[-2] not in vowels:
            return stem[:-1] + "i" + ending
        if len(stem) == 3 and stem[-1] not in vowels + "wxy" and stem[-2] in vowels and stem[-3] not in vowels:
            return stem + stem[-1] + ending
    return stem + ending


class GrownUp:
    """Says the same thing in different ways."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def pick(self, *ways: str) -> str:
        return ways[int(self.rng.integers(len(ways)))]

    # -- Pieces ---------------------------------------------------------------
    @staticmethod
    def _noun(t: Thing) -> str:
        return spell(t.word, "s") if t.count > 1 else t.word

    def _the(self, t: Thing, quality: str = "") -> str:
        """The thing as subject or object, by how it is known."""
        if t.how == GIVEN and not quality:
            return "they" if t.count > 1 else "it"
        words = f"{quality} {self._noun(t)}".strip()
        if t.how == KNOWN or t.how == GIVEN:
            return f"the {words}"
        if t.count > 1:
            return f"{_NUMBERS[t.count]} {words}"
        return f"some {words}" if t.word in MASS else f"{'an' if words[0] in 'aeiou' else 'a'} {words}"

    @staticmethod
    def _them(t: Thing) -> str:
        return "them" if t.count > 1 else "it"

    @staticmethod
    def _did(verb: str) -> str:
        return _PAST.get(verb) or spell(verb, "ed")

    @staticmethod
    def _be(many: bool, f: Fact) -> str:
        return (("were" if many else "was") if f.before else ("are" if many else "is")) + (" not" if f.no else "")

    @staticmethod
    def _quality(q: str) -> str:
        return _WORD_FOR.get(q, q)

    def _is(self, f: Fact, many: bool) -> str:
        """What is said of a thing: "feels cold and hard", "was not hot"."""
        what = " and ".join(self._quality(q) for q in f.qualities)
        if f.way is None:
            return f"{self._be(many, f)} {what}"
        if f.no:
            return f"{'did' if f.before else 'do' if many else 'does'} not {f.way} {what}"
        return f"{self._did(f.way) if f.before else f.way if many else spell(f.way, 's')} {what}"

    def _act(self, f: Fact) -> str:
        """"i touched", "i did not look at"."""
        verb = str(f.way)
        after = _PARTICLE.get(verb, "")
        if f.no:
            return f"i {'did' if f.before else 'do'} not {verb}{after}"
        return f"i {self._did(verb) if f.before else verb}{after}"

    # -- Whole sentences --------------------------------------------------------
    def say(self, m: Message) -> str:
        start = f"{m.reply} , " if m.reply else ""
        return f"{start}{self._one(m) if len(m.facts) == 1 else self._two(m)} ."

    def _one(self, m: Message) -> str:
        f = m.facts[0]
        a = m.things[f.about]
        many = a.count > 1
        if f.kind == BE:
            return f"{self._the(a)} {self._is(f, many)}"
        if f.kind == DO:
            return f"{self._act(f)} {self._them(a) if a.how == GIVEN else self._the(a)}"
        if f.kind == HERE:
            beside = f" {self.pick('next to', 'beside')} {self._the(m.things[f.other])}" if f.other is not None else ""
            return f"there {self._be(many, f)} {self._the(a)}{beside}"
        if f.kind == MORE:
            q = f.qualities[0]
            more = f"more {self._quality(q)}" if q in _LONG else spell(q, "er")
            return f"{self._the(a)} {self._be(many, f)} {more} than {self._the(m.things[f.other])}"
        if f.kind == NAME:
            return f"{'they are' if many else 'it is'} {self._the(a)}"
        if f.kind == GONE:
            return f"{self._the(a)} {'are' if many else 'is'} gone"
        raise ValueError(f.kind)

    def _two(self, m: Message) -> str:
        x, y = m.facts
        a, b = m.things[x.about], m.things[y.about]
        many, given = a.count > 1, Thing(a.word, a.count, GIVEN)
        if x.kind == HERE and y.kind == BE:
            return self.pick(
                f"there {self._be(many, x)} {self._the(a, self._quality(y.qualities[0]))}",
                f"there {self._be(many, x)} {self._the(a)} and {self._the(given)} {self._is(y, many)}",
            )
        if x.kind == DO:
            did = f"{self._did(str(x.way)) if x.before else x.way}{_PARTICLE.get(str(x.way), '')}"
            return self.pick(
                f"i {did} {self._the(a)} and {self._the(given)} {self._is(y, many)}",
                f"when i {did} {self._the(a)} , {self._the(given)} {self._is(y, many)}",
                f"the {self._noun(a)} that i {did} {self._is(y, many)}",
            )
        if x.kind == ADVICE:
            verb = f"{x.way}{_PARTICLE.get(str(x.way), '')}"
            can = "do not" if x.no else "you can"
            return self.pick(
                f"{can} {verb} {self._the(a)} because {self._the(given)} {self._is(y, many)}",
                f"{self._the(a)} {self._is(y, many)} , so {can} {verb} {self._them(a)}",
            )
        if x.kind == BE and m.tie == "same":
            return f"{self._the(a)} and {self._the(b)} {self._is(x, True)}"
        if x.kind == BE and m.tie == "unlike" and x.no != y.no and x.way is None:
            last = Fact(BE, no=y.no, before=y.before)
            return self.pick(
                f"{self._the(a)} {self._is(x, many)} but {self._the(b)} {self._be(b.count > 1, last)}",
                f"{self._the(a)} {self._is(x, many)} but {self._the(b)} {self._is(y, b.count > 1)}",
            )
        if x.kind == BE:
            link = "but" if m.tie == "unlike" else "and"
            return f"{self._the(a)} {self._is(x, many)} {link} {self._the(b)} {self._is(y, b.count > 1)}"
        raise ValueError((x.kind, y.kind))


# ---------------------------------------------------------------------------
# Things one could mean
# ---------------------------------------------------------------------------
_KINDS = (
    "be", "be", "be", "do", "do", "here", "here", "more", "more", "seen", "done", "done", "done", "advice", "advice",
    "both", "both", "both", "reply", "reply", "small",
)


def make_up_message(rng: np.random.Generator, nouns: Sequence[str] = CORE_CONCEPTS, mass: frozenset = MASS) -> Message:
    """A random thing to say. It need not be true: what matters here is only how it is said."""
    def one(options: Sequence):
        return options[int(rng.integers(len(options)))]

    def some(p: float) -> bool:
        return bool(rng.random() < p)

    words = [str(w) for w in rng.choice(nouns, 2, replace=False)]

    def thing(i: int, *hows: str) -> Thing:
        count = 1 if words[i] in mass or some(0.55) else int(rng.integers(2, 5))
        return Thing(words[i], count, one(hows))

    def felt(n: int, spoken: bool = True) -> Tuple[Tuple[str, ...], Optional[str]]:
        way = one(tuple(SENSES))
        first = one(SENSES[way])
        fits = [q for q in SENSES[way] if q != first and _OPP_MAP.get(_ATTR_TO_IDX[q]) != _ATTR_TO_IDX[first]]
        if n == 1 and some(0.08):
            return (one(("edible", "hazard")),), None
        return ((first, one(fits)) if n == 2 and fits else (first,)), (way if spoken and some(0.5) else None)

    kind, before, no = one(_KINDS), some(0.5), some(0.4)
    if kind == "be":
        qs, way = felt(1 if no else int(rng.integers(1, 3)))
        return Message((thing(0, KNOWN, KNOWN, GIVEN),), (Fact(BE, 0, qs, way, None, no, before),))
    if kind == "do":
        way = one((*ACTS, "see"))
        return Message((thing(0, KNOWN, GIVEN) if no else thing(0, NEW, KNOWN, GIVEN),), (Fact(DO, 0, (), way, None, no, before),))
    if kind == "here":
        beside = some(0.6)
        things = (thing(0, NEW),) + ((thing(1, NEW, KNOWN),) if beside else ())
        return Message(things, (Fact(HERE, 0, other=1 if beside else None, before=before),))
    if kind == "more":
        q = one([q for q in ATTRIBUTE_WORDS if q not in ("hazard", "edible")])
        return Message((thing(0, KNOWN, GIVEN), thing(1, KNOWN)), (Fact(MORE, 0, (q,), None, 1, no, before),))
    if kind == "seen":
        return Message((thing(0, NEW),), (Fact(HERE, 0, before=before), Fact(BE, 0, felt(1, False)[0], before=before)))
    if kind == "done":
        qs, way = felt(1 if no else int(rng.integers(1, 3)))
        return Message((thing(0, KNOWN),), (Fact(DO, 0, (), one(ACTS), before=before), Fact(BE, 0, qs, way, None, no, before)))
    if kind == "advice":
        fine = some(0.5)     # what is hot, sharp or dangerous is best left alone, and the rest is not
        return Message((thing(0, KNOWN),), (
            Fact(ADVICE, 0, (), one(ACTS), no=not fine), Fact(BE, 0, (one(("hot", "sharp", "hazard")),), no=fine),
        ))
    if kind == "both":
        qs, way = felt(1)
        tie = one(("same", "opposite", "denied"))
        i = _ATTR_TO_IDX[qs[0]]
        other = (ATTRIBUTE_WORDS[_OPP_MAP[i]],) if tie == "opposite" and i in _OPP_MAP else qs
        if tie == "opposite" and other == qs:
            other = (one([q for q in SENSES[way or "look"] if q != qs[0]] or list(qs)),)
        first_no = no and tie != "opposite"
        return Message((thing(0, KNOWN), thing(1, KNOWN)), (
            Fact(BE, 0, qs, way, None, first_no, before), Fact(BE, 1, other, way, None, first_no != (tie == "denied"), before),
        ))
    if kind == "reply":
        qs, _ = felt(1 if no else int(rng.integers(1, 3)), False)
        return Message((thing(0, KNOWN),), (Fact(BE, 0, qs, None, None, no, False),), one(("yes", "no", "okay")))
    t = thing(0, KNOWN)
    small = one((NAME, GONE, "see"))
    if small == "see":
        return Message((thing(0, NEW),), (Fact(DO, 0, (), "see"),))
    return Message((t,), (Fact(small),), "okay" if small == GONE else None)


def _pairs(m: Message) -> Tuple[object, frozenset]:
    """The build of a message, and every two of its features together."""
    kinds = tuple(f.kind for f in m.facts)
    features = [("reply", m.reply), ("tie", m.tie)]
    for i, t in enumerate(m.things):
        features += [("many", i, t.count > 1), ("how", i, t.how)]
    for i, f in enumerate(m.facts):
        features += [("no", i, f.no), ("before", i, f.before), ("way", i, f.way is not None), ("qualities", i, len(f.qualities)), ("other", i, f.other)]
    return kinds, frozenset((kinds, len(m.things), a, b) for a, b in combinations(features, 2))


@lru_cache(maxsize=None)
def _kept_out(seed: int, share: float) -> FrozenSet[Tuple[object, ...]]:
    rng = np.random.default_rng(60_000)
    shapes: Dict[Tuple[object, ...], Tuple[object, frozenset]] = {}
    for _ in range(12_000):
        m = make_up_message(rng)
        shapes.setdefault(m.shape(), _pairs(m))
    heard = Counter(p for _, pairs in shapes.values() for p in pairs)
    out = set()
    order = sorted(shapes, key=repr)
    for i in np.random.default_rng(seed + 61_000).permutation(len(order)):
        pairs = shapes[order[i]][1]
        if len(out) < share * len(order) and all(heard[p] > 1 for p in pairs):
            heard.subtract(pairs)
            out.add(order[i])
    return frozenset(out)


def withheld(m: Message, seed: int, share: float = 0.25) -> bool:
    """
    Whether this kind of message is kept out of the lessons. Any two features of such a message
    (several things, before, not, ...) do occur together in some lesson, but never all of them.
    """
    return m.shape() in _kept_out(seed, share)


def build_lessons(n: int, seed: int, nouns: Sequence[str] = CORE_CONCEPTS, keep_out: bool = False) -> List[Tuple[Message, str]]:
    """Things meant, with what the grown-up says. With `keep_out`, a quarter of the kinds of message is never said (`withheld`)."""
    rng = np.random.default_rng(seed + 90_001)
    grown_up = GrownUp(rng)
    out: List[Tuple[Message, str]] = []
    while len(out) < n:
        m = make_up_message(rng, nouns)
        if not (keep_out and withheld(m, seed)):
            out.append((m, grown_up.say(m)))
    return out
