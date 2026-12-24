"""
Reads sentences back with strict rules of English, to judge what the brain says. The brain never sees this.

`read` returns what a sentence claims, or None if it is not a well-formed sentence: articles,
number, agreement, tense and clause structure must all be right. It knows more ways of saying
things than one lesson shows, but it is not all of English, so a good sentence outside it counts as bad.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Dict, FrozenSet, Iterator, List, Optional, Sequence, Tuple

from neurogenesis.speaking.lessons import MASS, spell
from neurogenesis.speaking.meaning import ADVICE, BE, DO, GIVEN, GONE, HERE, KNOWN, MORE, NAME, NEW, Message
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS

_QUALITIES = {**{q: q for q in ATTRIBUTE_WORDS if q != "hazard"}, "dangerous": "hazard"}
_LONG = ("bitter", "savory", "edible", "dangerous")
_MORE = {spell(w, "er"): q for w, q in _QUALITIES.items() if w not in _LONG}
_SENSE = {"feel": ("feels", "felt"), "taste": ("tastes", "tasted"), "look": ("looks", "looked"), "sound": ("sounds", "sounded")}
_ACT = {"touch": "touched", "hold": "held", "bite": "bit", "taste": "tasted", "look at": "looked at", "listen to": "listened to", "see": "saw"}
_NUMBER = {"two": 2, "three": 3, "four": 4}
_LINKS = ("next to", "beside")
Claim = Tuple[object, ...]


@dataclass(frozen=True)
class _Thing:
    noun: Optional[str]      # None for "it" and "they"
    many: bool
    how: str
    count: Optional[int] = None
    quality: Optional[str] = None


class _Reader:
    def __init__(self, words: Sequence[str], nouns: AbstractSet[str], mass: AbstractSet[str]):
        self.w, self.mass = list(words), mass
        self.one = {n: n for n in nouns}
        self.several = {spell(n, "s"): n for n in nouns if n not in mass}

    def at(self, i: int, phrase: str) -> Optional[int]:
        """Where it goes on after this phrase, or None if something else stands here."""
        parts = phrase.split()
        return i + len(parts) if self.w[i:i + len(parts)] == parts else None

    def word(self, i: int) -> str:
        return self.w[i] if i < len(self.w) else ""

    # -- Pieces: each yields (where it ends, what it means) ---------------------------
    def thing(self, i: int, as_object: bool = False) -> Iterator[Tuple[int, _Thing]]:
        w = self.word(i)
        if w == "it":
            yield i + 1, _Thing(None, False, GIVEN)
        if w == ("them" if as_object else "they"):
            yield i + 1, _Thing(None, True, GIVEN)
        if w not in ("the", "a", "an", "some", *_NUMBER):
            return
        for quality in (None, _QUALITIES.get(self.word(i + 1))):
            j = i + 1 + (quality is not None)
            n = self.word(j)
            sound = self.word(i + 1)[:1] in tuple("aeiou")
            if n in self.one and (w == "the" or w == "some" and n in self.mass or w == ("an" if sound else "a") and n not in self.mass):
                yield j + 1, _Thing(n, False, KNOWN if w == "the" else NEW, None if w == "the" else 1, quality)
            if n in self.several and (w == "the" or w in _NUMBER):
                yield j + 1, _Thing(self.several[n], True, KNOWN if w == "the" else NEW, _NUMBER.get(w), quality)
            if quality is None and self.word(i + 1) not in _QUALITIES:
                return

    def qualities(self, i: int) -> Iterator[Tuple[int, Tuple[str, ...]]]:
        q = _QUALITIES.get(self.word(i))
        if q:
            yield i + 1, (q,)
            q2 = _QUALITIES.get(self.word(i + 2))
            if self.word(i + 1) == "and" and q2 and q2 != q:
                yield i + 3, (q, q2)

    def be(self, i: int, many: bool) -> Iterator[Tuple[int, bool, bool]]:
        """(end, before, no)"""
        for word, before in ((("are" if many else "is"), False), (("were" if many else "was"), True)):
            if self.word(i) == word:
                yield i + 1, before, False
                if self.word(i + 1) == "not":
                    yield i + 2, before, True

    def said_of(self, i: int, many: bool) -> Iterator[Tuple[int, List[Claim]]]:
        """What is said of a thing: claims without the thing."""
        for j, before, no in self.be(i, many):
            for k, qs in self.qualities(j):
                yield k, [(BE, q, None, no, before) for q in qs]
            if self.word(j) == "gone" and not before and not no:
                yield j + 1, [(GONE,)]
            q, k = _MORE.get(self.word(j)), j + 1
            if self.word(j) == "more" and self.word(j + 1) in _LONG:
                q, k = _QUALITIES[self.word(j + 1)], j + 2
            if q and self.word(k) == "than":
                for e, other in self.thing(k + 1, True):
                    yield e, [(MORE, q, no, before, other)]
        for verb, (now, then) in _SENSE.items():
            for form, before in ((verb if many else now, False), (then, True)):
                if self.word(i) == form:
                    for k, qs in self.qualities(i + 1):
                        yield k, [(BE, q, verb, False, before) for q in qs]
            for aux, before in (("do not" if many else "does not", False), ("did not", True)):
                j = self.at(i, f"{aux} {verb}")
                if j is not None:
                    for k, qs in self.qualities(j):
                        yield k, [(BE, q, verb, True, before) for q in qs]

    def acting(self, i: int) -> Iterator[Tuple[int, Claim]]:
        """"i touched", without what."""
        if self.word(i) != "i":
            return
        for verb, then in _ACT.items():
            for phrase, no, before in ((verb, False, False), (then, False, True), (f"do not {verb}", True, False), (f"did not {verb}", True, True)):
                j = self.at(i + 1, phrase)
                if j is not None:
                    yield j, (DO, verb.split()[0], no, before)

    def clause(self, i: int) -> Iterator[Tuple[int, List[Tuple[_Thing, List[Claim]]]]]:
        for j, t in self.thing(i):
            for k, claims in self.said_of(j, t.many):
                yield k, [(t, claims)]
            for k, before, no in self.be(j, t.many):   # "it is the apple"
                for e, name in self.thing(k, True):
                    if t.how == GIVEN and name.how == KNOWN and name.many == t.many and not (before or no):
                        yield e, [(name, [(NAME,)])]
            k = self.at(j, "that")                    # "the apple that i touched feels cold"
            if k is not None and t.how == KNOWN:
                for e, did in self.acting(k):
                    for end, claims in self.said_of(e, t.many):
                        yield end, [(t, [did, *claims])]
            if self.word(j) == "and":                 # "the apple and the ice are cold"
                for k, t2 in self.thing(j + 1):
                    for e, claims in self.said_of(k, True):
                        if t.noun and t2.noun and claims[0][0] == BE:
                            yield e, [(t, claims), (t2, claims)]
        for j, did in self.acting(i):
            for k, t in self.thing(j, True):
                yield k, [(t, [did])]
        if self.word(i) == "there":
            for many in (False, True):
                for j, before, no in self.be(i + 1, many):
                    for k, t in self.thing(j, True):
                        if t.how != NEW or t.many != many or no:
                            continue
                        yield k, [(t, [(HERE, before, None)])]
                        for link in _LINKS:
                            e = self.at(k, link)
                            for end, other in self.thing(e, True) if e is not None else ():
                                yield end, [(t, [(HERE, before, other)])]

    def advice(self, i: int) -> Iterator[Tuple[int, List[Tuple[_Thing, List[Claim]]]]]:
        for start, no in (("do not", True), ("you can", False)):
            j = self.at(i, start)
            for verb in _ACT if j is not None else ():
                k = self.at(j, verb)
                for e, t in self.thing(k, True) if k is not None else ():
                    yield e, [(t, [(ADVICE, verb.split()[0], no)])]

    def sentence(self, i: int) -> Iterator[Tuple[int, List[Tuple[_Thing, List[Claim]]]]]:
        yield from self.clause(i)
        for j, x in self.clause(i):
            if self.word(j) in ("and", "but"):
                for k, y in self.clause(j + 1):
                    yield k, x + y
                for k, t in self.thing(j + 1):        # "but the bell is not"
                    for e, before, no in self.be(k, t.many):
                        said = [c for _, claims in x for c in claims if c[0] == BE]
                        if self.word(j) == "but" and len(said) == 1 and said[0][2] is None and no != said[0][3]:
                            yield e, x + [(t, [(BE, said[0][1], None, no, before)])]
            for k in [self.at(j, ", so")]:
                for e, y in self.advice(k) if k is not None else ():
                    yield e, x + y
        for j, x in self.advice(i):
            if self.word(j) == "because":
                for k, y in self.clause(j + 1):
                    yield k, x + y
        if self.word(i) == "when":
            for j, x in self.clause(i + 1):
                if self.word(j) == ",":
                    for k, y in self.clause(j + 1):
                        yield k, x + y


def _settle(found: List[Tuple[_Thing, List[Claim]]], given: Optional[Tuple[str, bool]]) -> Optional[FrozenSet[Claim]]:
    """The claims with the things filled in. None when "it" can stand for nothing."""
    out = set()
    named: List[_Thing] = []

    def who(t: _Thing) -> Optional[Tuple[str, bool]]:
        if t.noun is None:
            back = next(((n.noun, n.many) for n in reversed(named) if n.many == t.many), None)
            return back or (given if given is not None and given[1] == t.many else None)
        return t.noun, t.many

    for t, claims in found:
        x = who(t)
        if x is None:
            return None
        if t.noun is not None:
            named.append(t)
        if t.count is not None and claims[0][0] in (HERE, DO):
            out.add(("count", x[0], t.count))
        if t.quality is not None:
            before = next((c[1] for c in claims if c[0] == HERE), False)
            out.add((BE, x, t.quality, None, False, before))
        for c in claims:
            c = list(c)
            if c[0] in (MORE, HERE) and isinstance(c[-1], _Thing):
                other = who(c[-1])
                if other is None or c[-1].quality is not None:
                    return None
                if c[-1].count is not None:
                    out.add(("count", other[0], c[-1].count))
                c[-1] = other
            out.add((c[0], x, *c[1:]))
    return frozenset(out)


def read(
    sentence: str, nouns: AbstractSet[str], given: Optional[Tuple[str, bool]] = None, mass: AbstractSet[str] = MASS,
) -> List[FrozenSet[Claim]]:
    """Everything a sentence could claim; empty if it is not well formed. `given`: what "it" is, and whether it is many."""
    words = sentence.split()
    reader = _Reader(words, nouns, mass)
    start: List[Claim] = []
    i = 0
    if len(words) > 1 and words[0] in ("yes", "no", "okay") and words[1] == ",":
        start, i = [("reply", words[0])], 2
    if not words or words[-1] != ".":
        return []
    out = []
    for j, found in reader.sentence(i):
        if j == len(words) - 1:
            claims = _settle(found, given)
            if claims is not None:
                out.append(claims | frozenset(start))
    return out


def meant(m: Message) -> FrozenSet[Claim]:
    """What a message claims, in the same form."""
    out = set()
    who = [(t.word, t.count > 1) for t in m.things]
    for t in m.things:
        if t.how == NEW:
            out.add(("count", t.word, t.count))
    for f in m.facts:
        x, other = who[f.about], who[f.other] if f.other is not None else None
        if f.kind == BE:
            out |= {(BE, x, q, f.way, f.no, f.before) for q in f.qualities}
        elif f.kind == MORE:
            out.add((MORE, x, f.qualities[0], f.no, f.before, other))
        elif f.kind == DO:
            out.add((DO, x, f.way, f.no, f.before))
        elif f.kind == HERE:
            out.add((HERE, x, f.before, other))
        elif f.kind == ADVICE:
            out.add((ADVICE, x, f.way, f.no))
        else:
            out.add((f.kind, x))
    if m.reply:
        out.add(("reply", m.reply))
    return frozenset(out)


def agree(claims: FrozenSet[Claim], message: FrozenSet[Claim]) -> bool:
    """Whether a sentence says what was meant. "is" for "feels" says a little less, and is let pass."""
    def plain(c: Claim) -> Claim:
        return (*c[:3], None, *c[4:]) if c[0] == BE else c
    if {plain(c) for c in claims} != {plain(c) for c in message}:
        return False
    ways: Dict[Claim, object] = {plain(c): c[3] for c in message if c[0] == BE}
    return all(c[3] is None or c[3] == ways[plain(c)] for c in claims if c[0] == BE)


def judge(sentence: str, m: Message, nouns: AbstractSet[str], mass: AbstractSet[str] = MASS) -> Tuple[bool, bool]:
    """(well formed, says exactly what was meant)"""
    given = next(((t.word, t.count > 1) for t in m.things if t.how == GIVEN), None)
    readings = read(sentence, nouns, given, mass)
    return bool(readings), any(agree(r, meant(m)) for r in readings)
