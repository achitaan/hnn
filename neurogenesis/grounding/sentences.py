"""
Sentences about the `EverydayWorld`, for growing up with it (`Teacher`) and for testing.

One quarter of all pairs of words, such as "striped" with "cow" or "push" with "ladder", are
`withheld`: no lesson ever contains them, so that tests can ask about them.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.world.everyday_world import (
    ACTING, ADJECTIVES, GOING, PATHS, PLACES, STAYING, EverydayWorld, Scene, Thing, places_alike,
)

_PAST = {
    "throw": "thrown", "eat": "eaten", "bite": "bitten", "break": "broken", "catch": "caught", "hold": "held", "hit": "hit",
}
_ING = {"run": "running", "spin": "spinning", "hug": "hugging", "drop": "dropping", "hit": "hitting", "shake": "shaking"}
SELF = "hand"      # what the brain sees of itself when it does something


def does(verb: str) -> str:
    if verb.endswith("y") and verb[-2] not in "aeiou":
        return verb[:-1] + "ies"
    return verb + ("es" if verb.endswith(("s", "sh", "ch")) else "s")


def doing(verb: str) -> str:
    return _ING.get(verb) or (verb[:-1] if verb.endswith("e") else verb) + "ing"


def done(verb: str) -> str:
    if verb in _PAST:
        return _PAST[verb]
    if verb.endswith("y") and verb[-2] not in "aeiou":
        return verb[:-1] + "ied"
    if verb in ("hug", "drop"):
        return verb + verb[-1] + "ed"
    return verb + ("d" if verb.endswith("e") else "ed")


@lru_cache(maxsize=None)
def withheld(one: str, other: str) -> bool:
    return zlib.crc32(f"{one} {other}".encode()) % 4 == 0


def an(phrase: str) -> str:
    return ("an " if phrase[0] in "aeiou" else "a ") + phrase


# {A} and {B} are "the red dog", {aA} is "a red dog"
POINTING = ("{aA}", "{A}", "this is {aA}", "look , {aA}", "here is {aA}", "i see {aA}", "that is {aA}")
POINTING_AT_QUALITY = ("{A} is {q}", "look , {A} is {q}", "this {n} is {q}", "{q}")
PLACED = (
    "{A} is {p} {B}", "there is {aA} {p} {B}", "{p} {B} is {A}", "put {A} {p} {B}", "i put {A} {p} {B}", "{A} {p} {B}",
    "{A} stands {p} {B}", "{p} {B} there is {aA}", "is {A} {p} {B}",
)
GOING_FORMS = (
    "{A} {does} {p} {B}", "{A} is {doing} {p} {B}", "{p} {B} {does} {A}", "{A} {doing} {p} {B}", "there is {aA} {doing} {p} {B}",
    "is {A} {doing} {p} {B}",
)
STAYING_FORMS = ("{A} {does}", "{A} is {doing}", "{A} {doing}", "there is {aA} {doing}", "is {A} {doing}")
ACTING_FORMS = (
    "{A} {does} {B}", "{A} is {doing} {B}", "{B} is {done} by {A}", "{A} {doing} {B}", "{B} {done} by {A}",
    "there is {aA} {doing} {B}", "is {A} {doing} {B}", "is {B} {done} by {A}",
)
COMMANDS = ("{do} {B}",)
PLACES_SAID = tuple(f for f in PLACED if "put" not in f)
# What a sentence may begin with, whatever it is about
OPENERS = ("", "", "", "", "look ,", "see ,", "now", "oh ,", "and", "i see", "here", "well ,", "please look ,", "then")

# Wordings that no lesson uses. Tune on DEV; FINAL is only for reporting. SECOND was the final set of the first version.
DEV_FORMS = {
    "place": ("can you see {A} {p} {B} ?", "what about {aA} {p} {B} ?"),
    "going": ("can you see {A} {doing} {p} {B} ?", "now {A} {does} {p} {B}"),
    "staying": ("can you see {A} {doing} ?", "now {A} {does}"),
    "acting": ("can you see {A} {doing} {B} ?", "now {B} is {done} by {A}"),
}
SECOND_FORMS = {
    "place": ("show me {A} that is {p} {B} .", "where is {A} {p} {B} ?", "{A} was {p} {B} today ."),
    "going": ("show me {A} that is {doing} {p} {B} .", "today {A} was {doing} {p} {B} .", "why is {A} {doing} {p} {B} ?"),
    "staying": ("show me {A} that is {doing} .", "today {A} was {doing} .", "why is {A} {doing} ?"),
    "acting": (
        "show me {A} that is {doing} {B} .", "it is {A} that {does} {B} .", "today {B} was {done} by {A} .",
        "why is {A} {doing} {B} ?", "{B} which is {done} by {A} .",
    ),
}
FINAL_FORMS = {
    "place": ("i found {A} {p} {B} .", "do you remember {A} that was {p} {B} ?", "who left {A} {p} {B} ?"),
    "going": ("i like how {A} {does} {p} {B} .", "did you notice {A} {doing} {p} {B} ?", "there goes {A} , {doing} {p} {B} ."),
    "staying": ("i like how {A} {does} .", "did you notice {A} {doing} ?", "listen , {A} is {doing} again ."),
    "acting": (
        "i like how {A} {does} {B} .", "did you notice {A} {doing} {B} ?", "who saw that {B} was {done} by {A} ?",
        "poor {B} , {done} by {A} again .", "somebody said that {A} is {doing} {B} .",
    ),
}


def opened(form: str, rng: np.random.Generator) -> str:
    return f"{OPENERS[int(rng.integers(len(OPENERS)))]} {form}"


def phrase(word: str, qualities: Sequence[str] = ()) -> str:
    return " ".join([*qualities, word])


def fill(form: str, *, a: str = "", b: str = "", verb: str = "", p: str = "", q: str = "", n: str = "") -> List[str]:
    out = form
    for slot, text in (
        ("{aA}", an(a) if a else ""), ("{A}", "the " + a), ("{B}", "the " + b), ("{p}", p), ("{q}", q), ("{n}", n), ("{do}", verb),
        ("{does}", does(verb) if verb else ""), ("{doing}", doing(verb) if verb else ""), ("{done}", done(verb) if verb else ""),
    ):
        out = out.replace(slot, text)
    return out.split()


@dataclass
class Lesson:
    words: List[str]
    thing: Optional[Thing] = None      # one thing that is pointed at
    scene: Optional[Scene] = None      # or a film, in which the first thing is pointed at
    name: bool = False                 # nothing but a name was said


class Teacher:
    """Says something true about what there is to see, without ever using a withheld pair."""

    def __init__(self, world: EverydayWorld):
        self.world, self.rng = world, world.rng

    def _pick(self, options):
        return options[int(self.rng.integers(len(options)))]

    def _true_of(self, thing: Thing) -> List[str]:
        return [q for q, a in ADJECTIVES.items() if a.holds(thing) and not withheld(q, thing.word)]

    def _describe(self, thing: Thing, share: float) -> str:
        """Names a thing, sometimes with one or two of its qualities; those that come from what was done to it are left out."""
        true = self._true_of(thing)
        n = min(int(self.rng.random() < share) + int(self.rng.random() < share / 4), len(true))
        chosen: List[str] = []
        for q in self.rng.permutation(true):
            if len(chosen) < n and ADJECTIVES[q].about not in {ADJECTIVES[c].about for c in chosen}:
                chosen.append(str(q))
        return phrase(thing.word, chosen)

    def name(self) -> Lesson:
        thing = self.world.thing()
        return Lesson(fill(self._pick(POINTING), a=thing.word), thing, name=True)

    def point(self) -> Lesson:
        q = str(self.rng.choice(list(ADJECTIVES)))
        word = str(self.rng.choice([w for w in self.world.words if not withheld(q, w)]))
        thing = self.world.thing(word, [q])
        if self.rng.random() < 0.5:
            return Lesson(fill(self._pick(POINTING), a=phrase(word, [q])), thing)
        return Lesson(fill(self._pick(POINTING_AT_QUALITY), a=word, n=word, q=q), thing)

    def _who(self, *used: str) -> str:
        return str(self.rng.choice([w for w in self.world.words if not any(withheld(u, w) for u in used)]))

    def _two(self, first: Sequence[str], second: Sequence[str]) -> Tuple[Thing, Thing]:
        a = self._who(*first)
        while (b := self._who(*second)) == a:
            pass
        return self.world.thing(a), self.world.thing(b)

    def watch(self) -> Lesson:
        r, world, share = self.rng, self.world, 0.3
        kind = r.choice(["place", "going", "staying", "acting", "command"], p=[0.3, 0.22, 0.14, 0.24, 0.1])
        if kind == "place":
            p = self._pick(PLACES)
            a, b = self._two([p], [p])
            words = fill(opened(self._pick(PLACED), r), a=self._describe(a, share), b=self._describe(b, share), p=p)
            return Lesson(words, scene=world.scene(a, b, place=p))
        if kind == "going":
            p, verb = self._pick(PATHS), self._pick(GOING)
            while withheld(verb, p):
                p, verb = self._pick(PATHS), self._pick(GOING)
            return self._going(verb, p)
        if kind == "staying":
            return self._staying(self._pick(STAYING + GOING))
        verb = self._pick(ACTING)
        if kind == "command":
            b = world.thing(self._who(verb + " done"))
            words = fill(opened(self._pick(COMMANDS), r), b=self._describe(b, share), verb=verb)
            return Lesson(words, scene=world.scene(world.thing(SELF, altered=0), b, verb=verb))
        return self._acting(verb)

    def show(self, verb: str) -> Lesson:
        """Another film in which this happens."""
        if verb in ACTING:
            return self._acting(verb)
        if verb in GOING and self.rng.random() < 0.6:
            return self._going(verb, self._pick([p for p in PATHS if not withheld(verb, p)]))
        return self._staying(verb)

    def _going(self, verb: str, p: str, share: float = 0.3) -> Lesson:
        a, b = self._two([p, verb], [p])
        form = opened(self._pick(GOING_FORMS), self.rng)
        words = fill(form, a=self._describe(a, share), b=self._describe(b, share), p=p, verb=verb)
        return Lesson(words, scene=self.world.scene(a, b, verb=verb, path=p))

    def _staying(self, verb: str, share: float = 0.3) -> Lesson:
        a, b = self._two([verb], [])
        words = fill(opened(self._pick(STAYING_FORMS), self.rng), a=self._describe(a, share), verb=verb)
        return Lesson(words, scene=self.world.scene(a, b, verb=verb))

    def _acting(self, verb: str, share: float = 0.3) -> Lesson:
        a, b = self._two([verb], [verb + " done"])
        words = fill(opened(self._pick(ACTING_FORMS), self.rng), a=self._describe(a, share), b=self._describe(b, share), verb=verb)
        return Lesson(words, scene=self.world.scene(a, b, verb=verb))


# -- Tests ---------------------------------------------------------------------------


@dataclass
class Question:
    """Which of the pictures or films does the sentence speak of? The first of `choices` is right."""
    kind: str
    words: List[str]
    choices: list              # Things or Scenes


QUESTIONS = ("quality", "place", "whose quality", "going", "staying", "acting", "acted on", "long")


class Examiner:
    """
    Every wrong choice differs from the right one in a single respect, such as who does it to whom.
    `new`: every pair of words that matters was withheld from the lessons; otherwise none was.
    `forms`: wordings to use in place of those of the lessons. `first`: the first thing is one of these.
    """

    def __init__(self, world: EverydayWorld, new: bool, forms=None, first: Sequence[str] = ()):
        self.first = first
        self.world, self.rng, self.new, self.forms = world, world.rng, new, forms
        self._pick = Teacher(world)._pick

    def _who(self, used: Sequence[str], but: Sequence[str] = ()) -> str:
        fits = [w for w in self.world.words if w not in but and w not in self.first and all(withheld(u, w) == self.new for u in used)]
        return str(self.rng.choice(fits)) if fits else ""

    def _form(self, kind: str, usual: Sequence[str]) -> str:
        return self._pick(self.forms[kind] if self.forms else usual)

    def _other(self, q: str) -> str:
        """Another quality that does not follow from this one."""
        options = [o for o in ADJECTIVES if o != q and not self._both(o, q)]
        return str(self.rng.choice(options))

    @staticmethod
    def _both(p: str, q: str) -> bool:
        sizes = ({"big", "large", "huge"}, {"small", "little", "tiny"})
        return any({p, q} <= s for s in sizes)

    def _copy(self, thing: Thing) -> Thing:
        """The same thing as it looks at another moment."""
        return replace(thing, values=dict(thing.values), seen_as=int(self.rng.integers(2**31)))

    def ask(self, kind: str) -> Question:
        while True:
            out = self._ask(kind)
            if out is not None:
                return out

    def _ask(self, kind: str) -> Optional[Question]:
        world, r = self.world, self.rng
        make, scene = world.thing, world.scene
        if kind == "quality":
            q = self._pick(list(ADJECTIVES))
            a = self._who([q])
            c = self._who([], [a])
            words = fill(self._pick(POINTING), a=phrase(a, [q]))
            return Question(kind, words, [make(a, [q]), make(c, [q]), make(a, but=[q]), make(c, but=[q])])
        if kind in ("place", "whose quality"):
            p = self._pick(PLACES)
            a = self._pick(self.first) if self.first else self._who([p])
            b, c = self._who([p], [a]), self._who([], [a])
            if not (a and b) or c == b:
                return None
            if kind == "whose quality":
                q = self._pick(list(ADJECTIVES))
                o = self._other(q)
                if withheld(q, a) != self.new or withheld(o, b) != self.new:
                    return None
                words = fill(self._form("place", PLACES_SAID), a=phrase(a, [q]), b=phrase(b, [o]), p=p)
                pairs = [([q], [o]), ([o], [q]), ([q], [q]), ([o], [o])]
                choices = [
                    scene(make(a, x, [y for y in (q, o) if y not in x]), make(b, z, [y for y in (q, o) if y not in z]), place=p)
                    for x, z in pairs
                ]
                return Question(kind, words, choices)
            one, two = make(a), make(b)
            wrong = self._pick([x for x in PLACES if not places_alike(x, p)])
            symmetric = p in ("next to", "beside", "near", "far from")
            swapped = scene(make(c), self._copy(two), place=p) if symmetric else scene(self._copy(two), self._copy(one), place=p)
            words = fill(self._form("place", PLACES_SAID), a=a, b=b, p=p)
            return Question(kind, words, [
                scene(one, two, place=p), swapped, scene(self._copy(one), self._copy(two), place=wrong),
                scene(self._copy(one), make(c), place=p),
            ])
        if kind == "going":
            p, verb = self._pick(PATHS), self._pick(GOING)
            if withheld(verb, p) != self.new:
                return None
            a = self._who([p, verb])
            b, c = self._who([p], [a]), self._who([], [a])
            if not (a and b) or c == b:
                return None
            other, manner = self._pick([x for x in PATHS if x != p]), self._pick([x for x in GOING if x != verb])
            one, two = make(a), make(b)
            words = fill(self._form("going", GOING_FORMS), a=a, b=b, p=p, verb=verb)
            return Question(kind, words, [
                scene(one, two, verb=verb, path=p), scene(self._copy(one), self._copy(two), verb=verb, path=other),
                scene(self._copy(one), self._copy(two), verb=manner, path=p), scene(self._copy(two), self._copy(one), verb=verb, path=p),
            ])
        if kind == "staying":
            verb = self._pick(STAYING + GOING)
            a = self._who([verb])
            b = self._who([], [a])
            other = self._pick([x for x in STAYING + GOING if x != verb])
            one, two = make(a), make(b)
            words = fill(self._form("staying", STAYING_FORMS), a=a, verb=verb)
            return Question(kind, words, [
                scene(one, two, verb=verb), scene(self._copy(one), self._copy(two), verb=other),
                scene(self._copy(two), self._copy(one), verb=verb), scene(self._copy(two), self._copy(one), verb=other),
            ])
        verb = self._pick(ACTING)
        a = self._who([verb])
        b, c = self._who([verb + " done"], [a]), self._who([], [a])
        if not (a and b) or c == b:
            return None
        other = self._pick([x for x in ACTING if x != verb])
        forms = [f for f in (self.forms["acting"] if self.forms else ACTING_FORMS) if ("{done}" in f) == (kind == "acted on")]
        if kind == "long":
            forms = self.forms["acting"] if self.forms else ACTING_FORMS
            q = self._pick(list(ADJECTIVES))
            o = self._other(q)
            if withheld(q, a) != self.new or withheld(o, b) != self.new:
                return None
            one, two = (lambda: make(a, [q])), (lambda: make(b, [o]))
            words = fill(self._pick(forms), a=phrase(a, [q]), b=phrase(b, [o]), verb=verb)
            fourth = scene(one(), make(b, but=[o]), verb=verb)
        else:
            first, second = make(a), make(b)
            one, two = (lambda: self._copy(first)), (lambda: self._copy(second))
            words = fill(self._pick(forms), a=a, b=b, verb=verb)
            fourth = scene(make(c), two(), verb=verb) if r.random() < 0.5 else scene(one(), make(c), verb=verb)
        return Question(kind, words, [
            scene(one(), two(), verb=verb), scene(two(), one(), verb=verb), scene(one(), two(), verb=other), fourth,
        ])

