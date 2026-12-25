"""
Reads a sentence with several parts back, by strict rules, to mark what the brain says. The brain never sees this.

`read` returns what each part claims and how the parts are joined, or nothing if any article, ending, helper,
comma or joining word is wrong, if a clause has no subject where it needs one, or if "it" could mean two things.
Good English that these rules do not know counts as wrong. `says` compares a reading with what was meant.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import AbstractSet, Dict, FrozenSet, Iterable, Iterator, List, Optional, Sequence, Tuple

from neurogenesis.speaking.account import AS_OBJECT, CONTRAST, ME, PARTICLE, PEOPLE, REASON, RESULT, SETTING, YOU, Account, form_of
from neurogenesis.speaking.lessons import MASS, spell
from neurogenesis.speaking.meaning import ADVICE, BE, DO, GIVEN, GONE, HERE, MORE, NAME, NEW
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS

_QUALITIES = {**{q: q for q in ATTRIBUTE_WORDS if q != "hazard"}, "dangerous": "hazard"}
_LONG = ("bitter", "savory", "edible", "dangerous")
_MORE = {spell(w, "er"): q for w, q in _QUALITIES.items() if w not in _LONG}
_SENSES = ("feel", "taste", "look", "sound")
_NUMBER = {"two": 2, "three": 3, "four": 4}
_TELLING = (("you", "told", "me", "that"), ("you", "said", "that"))
Named = Tuple[str, bool]             # a name, and whether it is several; (ME, False) and (YOU, False) for the two who talk
Claim = Tuple[object, ...]


@dataclass(frozen=True)
class _So:
    """Where reading has got to: what was mentioned, and who the last clause was about."""
    mentioned: Tuple[Named, ...] = ()
    subject: Optional[Tuple[Named, ...]] = None

    def with_(self, x: Named) -> "_So":
        return replace(self, mentioned=(*(m for m in self.mentioned if m != x), x))


@dataclass(frozen=True)
class Part:
    link: Optional[str]              # to the part before, or SETTING if it sets the scene for the next one
    claims: FrozenSet[Claim]


class _Reader:
    def __init__(self, words: Sequence[str], nouns: AbstractSet[str], verbs: Iterable[str], mass: AbstractSet[str]):
        self.w, self.mass = tuple(words), mass
        self.one = {n: n for n in nouns}
        self.several = {form_of(n, "many"): n for n in nouns if n not in mass}
        self.verbs: Dict[str, Tuple[str, str]] = {v: (form_of(v, "now"), form_of(v, "before")) for v in verbs}

    def at(self, i: int, *phrase: str) -> bool:
        return self.w[i:i + len(phrase)] == phrase

    # -- Things: (where it ends, state, who, claims) ------------------------------------------
    def name(self, i: int, so: _So, quality: bool = False) -> Iterator[Tuple[int, _So, Named, List[Claim], Optional[str]]]:
        first = self.w[i] if i < len(self.w) else ""
        if first not in ("the", "a", "an", "some", *_NUMBER):
            return
        for q in (None, _QUALITIES.get(self.w[i + 1]) if quality and i + 1 < len(self.w) else None):
            j = i + 1 + (q is not None)
            noun = self.w[j] if j < len(self.w) else ""
            vowel = (self.w[i + 1] if i + 1 < len(self.w) else "")[:1] in tuple("aeiou")
            found: List[Tuple[Named, Optional[int]]] = []
            if noun in self.one and (first == "the" or first == "some" and noun in self.mass or first == ("an" if vowel else "a") and noun not in self.mass):
                found.append(((noun, False), None if first == "the" else 1))
            if noun in self.several and (first == "the" or first in _NUMBER):
                found.append(((self.several[noun], True), _NUMBER.get(first)))
            for x, count in found:
                if count is None or x not in so.mentioned:          # "a bell" can not be the bell that was just mentioned
                    yield j + 1, so.with_(x), x, [("count", x[0], count)] if count else [], q
            if not quality:
                return

    def back(self, i: int, so: _So, as_object: bool) -> Iterator[Tuple[int, _So, Named]]:
        """A word that points back, if there is just one thing it can mean."""
        word = self.w[i] if i < len(self.w) else ""
        could = [x for x in so.mentioned if (p := "they" if x[1] else PEOPLE.get(x[0], "it")) and word == (AS_OBJECT[p] if as_object else p)]
        if len(could) == 1:
            yield i + 1, so.with_(could[0]), could[0]

    def several_names(self, i: int, so: _So) -> Iterator[Tuple[int, _So, Tuple[Named, ...], List[Claim]]]:
        """"the apple", "the apple and the ice", "the apple , the ice and the bell"."""
        for j, s, x, c, _ in self.name(i, so):
            yield j, s, (x,), c
            yield from self._more_names(j, s, (x,), c)

    def _more_names(self, j: int, so: _So, xs: Tuple[Named, ...], c: List[Claim]) -> Iterator[Tuple[int, _So, Tuple[Named, ...], List[Claim]]]:
        if self.at(j, "and"):
            for k, s, x, d, _ in self.name(j + 1, so):
                if x not in xs:
                    yield k, s, (*xs, x), c + d
        if self.at(j, ","):
            for k, s, x, d, _ in self.name(j + 1, so):
                if x not in xs:
                    yield from self._more_names(k, s, (*xs, x), c + d)

    def subject(self, i: int, so: _So) -> Iterator[Tuple[int, _So, Tuple[Named, ...], List[Claim]]]:
        if self.at(i, ME) or self.at(i, YOU):
            yield i + 1, so, ((self.w[i], False),), []
        for j, s, x in self.back(i, so, False):
            yield j, s, (x,), []
        for j, s, xs, c in self.several_names(i, so):
            if not c:
                yield j, s, xs, c

    def object(self, i: int, so: _So) -> Iterator[Tuple[int, _So, Named, List[Claim]]]:
        for j, s, x in self.back(i, so, True):
            yield j, s, x, []
        for j, s, x, c, _ in self.name(i, so):
            yield j, s, x, c

    # -- What is said of them ----------------------------------------------------------------------
    def be(self, i: int, many: bool) -> Iterator[Tuple[int, bool, bool]]:
        """(end, before, no)"""
        for word, before in (("are" if many else "is", False), ("were" if many else "was", True)):
            if self.at(i, word):
                yield i + 1, before, False
                if self.at(i + 1, "not"):
                    yield i + 2, before, True

    def verb(self, i: int, person: str, verbs: Iterable[str], particles: bool = True) -> Iterator[Tuple[int, str, bool, bool]]:
        """(end, verb, before, no)"""
        for v in verbs:
            now, then = self.verbs.get(v) or (form_of(v, "now"), form_of(v, "before"))
            after = (PARTICLE[v],) if particles and v in PARTICLE else ()
            ways = {(now if person == "one" else v, *after): (False, False), (then, *after): (True, False),
                    ("does" if person == "one" else "do", "not", v, *after): (False, True), ("did", "not", v, *after): (True, True)}
            if v == then:         # "you cut it" can be either
                yield from ((i + 1 + len(after), v, before, False) for before in (False, True) if self.at(i, v, *after) and (before or person != "one"))
                ways.pop((then, *after), None)
            for phrase, (before, no) in ways.items():
                if self.at(i, *phrase):
                    yield i + len(phrase), v, before, no

    def qualities(self, i: int) -> Iterator[Tuple[int, Tuple[str, ...]]]:
        q = _QUALITIES.get(self.w[i]) if i < len(self.w) else None
        if q:
            yield i + 1, (q,)
            yield from self._more_qualities(i + 1, (q,))

    def _more_qualities(self, i: int, qs: Tuple[str, ...]) -> Iterator[Tuple[int, Tuple[str, ...]]]:
        q = _QUALITIES.get(self.w[i + 1]) if i + 1 < len(self.w) else None
        if q and q not in qs:
            if self.at(i, "and"):
                yield i + 2, (*qs, q)
            if self.at(i, ","):
                yield from self._more_qualities(i + 2, (*qs, q))

    def said_of(self, i: int, xs: Tuple[Named, ...], so: _So, told: bool) -> Iterator[Tuple[int, _So, List[Claim]]]:
        """What a clause says once it is clear who it is about."""
        talker = xs[0][0] if xs[0][0] in (ME, YOU) else None
        many = len(xs) > 1 or xs[0][1]
        person = talker or ("many" if many else "one")
        so = replace(so, subject=xs)
        if talker is None:
            for j, before, no in self.be(i, many):
                for k, qs in self.qualities(j):
                    yield k, so, [(BE, x, q, None, no, before, told) for x in xs for q in qs]
                if self.at(j, "gone") and not before and not no:
                    yield j + 1, so, [(GONE, x) for x in xs]
                q, k = _MORE.get(self.w[j]) if j < len(self.w) else None, j + 1
                if self.at(j, "more") and self.w[j + 1] in _LONG:
                    q, k = _QUALITIES[self.w[j + 1]], j + 2
                if q and self.at(k, "than") and len(xs) == 1:
                    for e, s, y, c, _ in self.name(k + 1, so):
                        if not c:
                            yield e, s, [(MORE, xs[0], q, y, no, before, told)]
            for j, way, before, no in self.verb(i, person, _SENSES, False):
                for k, qs in self.qualities(j):
                    yield k, so, [(BE, x, q, way, no, before, told) for x in xs for q in qs]
        if len(xs) == 1:
            for j, v, before, no in self.verb(i, person, self.verbs):
                for k, s, y, c in self.object(j, so):
                    if y != xs[0]:
                        yield k, s, [(DO, xs[0], v, y, no, before, told), *c]

    def clause(self, i: int, so: _So, told: bool, dropped: bool) -> Iterator[Tuple[int, _So, List[Claim]]]:
        """`dropped`: it may do without saying again who it is about."""
        for j, s, xs, _ in self.subject(i, so):
            yield from self.said_of(j, xs, s, told)
        if dropped and so.subject and not told:
            yield from self.said_of(i, so.subject, so, told)
        if told:
            return
        if self.at(i, "there"):
            for many in (False, True):
                for j, before, no in self.be(i + 1, many):
                    if no:
                        continue
                    for k, s, x, c, q in self.name(j, so, True):
                        if x[1] != many or not c:
                            continue
                        claims = [(HERE, x, before), *c, *([(BE, x, q, None, False, before, False)] if q else [])]
                        s = replace(s, subject=None)
                        yield k, s, claims
                        for e in [k + 2] if self.at(k, "next", "to") else [k + 1] if self.at(k, "beside") else []:
                            for end, s2, y, d, _ in self.name(e, s):
                                yield end, s2, [*claims, ("beside", x, y), *d]
                        if not q:
                            for e, s2, xs, d in self._more_names(k, s, (x,), c):
                                if len(d) == len(xs):
                                    yield e, s2, [*((HERE, y, before) for y in xs), *d]
        for start, no in ((("do", "not"), True), (("you", "can"), False)):
            for v in self.verbs if self.at(i, *start) else ():
                j = i + 2 + (2 if v in PARTICLE else 1)
                if self.w[i + 2:j] == ((v, PARTICLE[v]) if v in PARTICLE else (v,)):
                    for k, s, x, c in self.object(j, so):
                        if not c:
                            yield k, replace(s, subject=None), [(ADVICE, v, x, no)]
        for many, start in ((False, ("it", "is")), (True, ("they", "are"))):
            if self.at(i, *start):
                for j, s, x, c, _ in self.name(i + 2, so):
                    if not c and x[1] == many:
                        yield j, replace(s, subject=None), [(NAME, x)]

    # -- Whole sentences ------------------------------------------------------------------------------
    def parts(self, i: int, so: _So, link: Optional[str], told: bool, dropped: bool, may_be_told: bool, listed: bool) -> Iterator[List[Part]]:
        """All ways to read the rest. `told`: the clause here is after "that". `listed`: inside "A , B , and C"."""
        if may_be_told:
            for t in _TELLING:
                if self.at(i, *t):
                    yield from self.parts(i + len(t), so, link, True, False, False, listed)
        if not told and link != REASON:
            if self.at(i, "when"):
                for j, s, c in self.clause(i + 1, so, False, False):
                    if self.at(j, ","):
                        yield from self._then(j + 1, s, Part(SETTING, frozenset(c)), listed)
            for j, s, x, c, _ in self.name(i, so):           # "the apple that i bit tasted sweet"
                if self.at(j, "that") and not c:
                    for k, s2, who, _ in self.subject(j + 1, s):
                        if len(who) == 1 and who[0] != x:
                            for e, v, before, no in self.verb(k, who[0][0] if who[0][0] in (ME, YOU) else "many" if who[0][1] else "one", self.verbs):
                                first = Part(SETTING, frozenset([(DO, who[0], v, x, no, before, False)]))
                                s3 = replace(s2, subject=(x,))
                                yield from self._then(e, s3, first, listed, relative=True)
                                if self.at(e, "and"):        # "the apple that i bit and the ice were cold"
                                    for f, s4, y, d, _ in self.name(e + 1, s3):
                                        if not d and y != x:
                                            for end, s5, c5 in self.said_of(f, (x, y), s4, False):
                                                yield from ([first, *rest] for rest in self.rest(end, s5, c5, None, False, listed))
        for j, s, c in self.clause(i, so, told, dropped):
            if any(x[0] == BE and not x[5] for x in c) and self.at(j, "now"):
                yield from self.rest(j + 1, s, c, link, told, listed)
            yield from self.rest(j, s, c, link, told, listed)

    def _then(self, i: int, so: _So, first: Part, listed: bool, relative: bool = False) -> Iterator[List[Part]]:
        clauses = self.said_of(i, so.subject, so, False) if relative else self.clause(i, so, False, False)
        for j, s, c in clauses:
            for rest in self.rest(j, s, c, None, False, listed):
                yield [first, *rest]

    def rest(self, i: int, so: _So, claims: List[Claim], link: Optional[str], told: bool, listed: bool) -> Iterator[List[Part]]:
        """The part that was just read, and all that comes after it."""
        this = Part(link, frozenset(claims))
        if i == len(self.w):
            if not listed:
                yield [this]
            return
        ways: List[Tuple[int, Optional[str], bool, bool]] = []       # where it goes on, link, whether a comma stands there, whether the list goes on
        if self.at(i, ",", "and"):
            ways.append((i + 2, None, True, False))
        elif self.at(i, ",", "but") and not listed:
            ways.append((i + 2, CONTRAST, True, False))
        elif self.at(i, ",", "so") and not listed:
            ways.append((i + 2, RESULT, True, False))
        elif self.at(i, ","):
            ways.append((i + 1, None, True, True))
        elif self.at(i, "and"):
            ways.append((i + 1, None, False, False))
        elif self.at(i, "but") and not listed:
            ways.append((i + 1, CONTRAST, False, False))
        elif self.at(i, "because"):
            ways.append((i + 1, REASON, False, listed))
        for j, how, comma, more in ways:
            if told and how is None:
                if self.at(j, "that"):       # what else was told; without "that" it is not clear who says it
                    yield from ([this, *r] for r in self.parts(j + 1, so, how, True, False, False, more))
                continue
            yield from ([this, *r] for r in self.parts(j, so, how, False, not comma and how in (None, CONTRAST), how in (None, CONTRAST), more))


def read(sentence: str, nouns: AbstractSet[str], verbs: Iterable[str], given: Sequence[Named] = (), mass: AbstractSet[str] = MASS) -> List[Tuple[Optional[str], List[Part]]]:
    """Every (reply, parts) the sentence can be read as; empty if it is not well formed. `given`: what was talked about before."""
    words = sentence.split()
    reply = None
    if words[1:2] == [","] and words[0] in ("yes", "no", "okay"):
        reply, words = words[0], words[2:]
    if len(words) < 2 or words[-1] != "." or "." in words[:-1]:
        return []
    reader = _Reader(words[:-1], nouns, verbs, mass)
    return [(reply, parts) for parts in reader.parts(0, _So(tuple(given)), None, False, False, True, False)]


def meant(a: Account) -> List[Part]:
    """What an account claims, in the same form."""
    out = []
    named = [(t.word, t.count > 1) for t in a.things]

    def who(x) -> Named:
        return (x, False) if isinstance(x, str) else named[x]

    for c in a.clauses:
        xs = [who(c.who), *(who(x) for x in c.also)]
        claims: List[Claim] = [("count", a.things[x].word, a.things[x].count) for x in (c.who, *c.also, c.what) if isinstance(x, int) and a.things[x].how == NEW]
        if c.kind == BE:
            claims += [(BE, x, q, c.does, c.no, c.before, c.told) for x in xs for q in c.qualities]
        elif c.kind == DO:
            claims.append((DO, xs[0], c.does, who(c.what), c.no, c.before, c.told))
        elif c.kind == HERE:
            claims += [(HERE, x, c.before) for x in xs] + ([("beside", xs[0], who(c.what))] if c.what is not None else [])
        elif c.kind == MORE:
            claims.append((MORE, xs[0], c.qualities[0], who(c.what), c.no, c.before, c.told))
        elif c.kind == ADVICE:
            claims.append((ADVICE, c.does, who(c.what), c.no))
        else:
            claims.append((c.kind, xs[0]))
        out.append(Part(c.link, frozenset(claims)))
    return out


def says(read_as: Tuple[Optional[str], List[Part]], a: Account) -> bool:
    """Whether that is just what was meant: all of it, nothing else, and joined for the right reasons."""
    reply, parts = read_as
    want = meant(a)

    def core(claims: Iterable[Claim]) -> FrozenSet[Claim]:
        return frozenset(c for c in claims if c[0] != "count")

    if reply != a.reply or {c for p in parts for c in p.claims} != {c for p in want for c in p.claims}:
        return False
    strong = (CONTRAST, REASON, RESULT)
    if sorted((p.link, sorted(map(repr, core(p.claims)))) for p in parts if p.link in strong) != sorted((p.link, sorted(map(repr, core(p.claims)))) for p in want if p.link in strong):
        return False
    # "and" will do where one thing only sets the scene for another, but "when" will not do for "and"
    scenes = {core(p.claims) for p in want if p.link == SETTING}
    return all(core(p.claims) in scenes for p in parts if p.link == SETTING)


def judge(sentence: str, a: Account, nouns: AbstractSet[str], verbs: Iterable[str], mass: AbstractSet[str] = MASS) -> Tuple[bool, bool]:
    """(well formed, says exactly what was meant)"""
    readings = read(sentence, nouns, verbs, [(t.word, t.count > 1) for t in a.things if t.how == GIVEN], mass)
    return bool(readings), any(says(r, a) for r in readings)
