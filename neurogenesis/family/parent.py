"""
A parent who talks with the brain at home.

`Parent.answers` listens to what the brain says, works out which of the things going on it meant,
and says that correctly: "you goed ? yes , you went ." Questions asked properly are answered. `Child` learns in one of several ways, all
with the same number of sentences from the parent, so that they can be compared:

  listens     the parent talks about something; the brain guesses what, by the words it knows
  shown       the same, but the parent also points at it, so that there is nothing to guess
  corrected   the brain says something itself; the parent rephrases it, or confirms or answers it,
              which also tells the brain that its own sentence was right
  asks        corrected, but the brain picks what it is least sure how to say
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.family.english import Happening, Home, is_kept_back, say_it
from neurogenesis.family.speaker import Speaker

WAYS = ("listens", "shown", "corrected", "asks")


def _variation(h: Happening, rng: np.random.Generator) -> Happening:
    """Something much like it: at another time, asked or denied instead, or with one instead of several."""
    options = [replace(h, when=w) for w in ("past", "now", "always", "later") if w != h.when and (h.does or w != "always")]
    if h.form != "ask_what":
        options += [replace(h, form=f) for f in ("say", "deny", "ask") if f != h.form]
    for name in ("who", "what"):
        m = getattr(h, name)
        if m is not None and not m.is_pronoun and not (name == "what" and h.form == "ask_what"):
            options.append(replace(h, **{name: replace(m, known=not m.known)}))
            if not m.mass:
                options.append(replace(h, **{name: replace(m, many=not m.many)}))
    options = [o for o in options if not is_kept_back(o)]
    return options[int(rng.integers(len(options)))]


def going_on(home: Home, rng: np.random.Generator, alike: bool, n: int = 3) -> List[Happening]:
    """What one could talk about now: different things, or (`alike`) things that are easily confused."""
    first = home.happens()
    things = [first] + [_variation(first, rng) if alike else home.happens() for _ in range(n - 1)]
    return [things[i] for i in rng.permutation(n)]


@dataclass(frozen=True)
class Exchange:
    """One sentence from the parent, and what led to it."""
    going_on: Tuple[Happening, ...]
    meant: Happening                     # by the parent
    words: Tuple[str, ...]               # what the parent says
    child: Optional[Tuple[str, ...]] = None   # what the brain had said
    wanted: Optional[Happening] = None   # and what it had wanted to say
    confirmed: bool = False              # whether the parent found nothing to rephrase

    def __str__(self) -> str:
        said = " ".join(self.words)
        if self.child is None:
            return f"parent: {said}"
        assert self.wanted is not None
        if self.confirmed:
            return f"brain: {' '.join(self.child)}\nparent: {'no' if self.meant.form == 'deny' != self.wanted.form else 'yes'} , {said}"
        echo = " ".join(_other_way_round(self.child))
        return f"brain: {' '.join(self.child)}\nparent: {echo} ? {'you mean ,' if self.words[-1] == '?' else 'yes ,'} {said}"


def _other_way_round(words: Sequence[str]) -> List[str]:
    return [{"i": "you", "you": "i"}.get(w, w) for w in words if w not in (".", "?")]


class Parent:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def understands(self, child: Sequence[str], things: Sequence[Happening]) -> Happening:
        """What the brain most likely meant: the thing whose proper wording is most like what it said."""
        def alike(h: Happening) -> float:
            right = say_it(h, "brain")
            a = {*child, *zip(child, child[1:])}
            b = {*right, *zip(right, right[1:])}
            return 2 * len(a & b) / (len(a) + len(b)) + 0.01 * self.rng.random()
        return max(things, key=alike)

    def answers(self, child: Sequence[str], wanted: Happening, things: Sequence[Happening]) -> Exchange:
        meant = self.understands(child, things)
        confirmed = tuple(child) == say_it(meant, "brain")
        if confirmed and meant.form in ("ask", "ask_what"):
            # Asked properly, so it gets an answer
            answer = replace(meant, form="deny" if meant.form == "ask" and self.rng.random() < 0.5 else "say")
            meant = meant if is_kept_back(answer) else answer
        return Exchange(tuple(things), meant, say_it(meant), tuple(child), wanted, confirmed)


class Child:
    """A brain learning to speak in one of the `WAYS`."""

    def __init__(self, seed: int, way: str, alike: bool = False):
        self.speaker = Speaker(seed)
        self.way, self.alike = way, alike
        self.home, self.rng = Home(seed), np.random.default_rng(seed + 21)
        self.parent = Parent(np.random.default_rng(seed + 22))

    def exchange(self) -> Exchange:
        """One sentence from the parent, and what the brain learns from it."""
        things = going_on(self.home, self.rng, self.alike)
        if self.way in ("listens", "shown"):
            meant = things[int(self.rng.integers(len(things)))]
            x = Exchange(tuple(things), meant, say_it(meant))
            self.overhear(x, sure=self.way == "shown")
            return x
        if self.way == "asks":
            wanted = max(things, key=lambda h: self.speaker.hesitation(h) + 0.5 * self.rng.random())
        else:
            wanted = things[int(self.rng.integers(len(things)))]
        x = self.parent.answers(self.speaker.say(wanted), wanted, things)
        # The brain takes it to be about what it meant; it can tell an answer from its question said again
        self.speaker.hear(x.words, wanted if x.words[-1] == "?" or wanted.form not in ("ask", "ask_what") else
                          replace(wanted, form="deny" if "not" in x.words else "say"))
        if x.confirmed:     # "yes", or an answer, tells the brain that it said it well
            self.speaker.hear(x.child, wanted, "brain")
        return x

    def overhear(self, x: Exchange, sure: bool) -> None:
        """Learn from a sentence that is no answer to anything the brain said."""
        self.speaker.hear(x.words, x.meant if sure else self.speaker.guess(x.words, x.going_on, self.rng)[0])
