"""
What a sentence is about, before there are any words for it.

A `Message` holds up to two things and one or two facts about them, as the brain has them in mind:
which quality, felt how, true or not, now or before, one thing or several. It says nothing about
word order or little words; those are what `Speaker` has to learn.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from neurogenesis.transformer.spiking_transformer import _ATTR_TO_IDX, _OPP_MAP

# Kinds of fact: something has qualities, I do something with it, it is there, it has more of a
# quality than something else, one should or can do something with it, what it is, it has left
BE, DO, HERE, MORE, ADVICE, NAME, GONE = FACTS = ("be", "do", "here", "more", "advice", "name", "gone")
# How a thing is known: not mentioned before, already known, or talked about just now
NEW, KNOWN, GIVEN = ("new", "known", "given")


@dataclass(frozen=True)
class Thing:
    word: str
    count: int = 1
    how: str = KNOWN


@dataclass(frozen=True)
class Fact:
    kind: str
    about: int = 0                       # which thing
    qualities: Tuple[str, ...] = ()
    way: Optional[str] = None            # the act, or the sense it was noticed with
    other: Optional[int] = None          # the thing it is beside, or is compared with
    no: bool = False
    before: bool = False


@dataclass(frozen=True)
class Message:
    things: Tuple[Thing, ...]
    facts: Tuple[Fact, ...]
    reply: Optional[str] = None          # "yes", "no" or "okay" when it answers someone

    @property
    def qualities(self) -> List[str]:
        """All qualities in it, each once, in order."""
        return list(dict.fromkeys(q for f in self.facts for q in f.qualities))

    @property
    def tie(self) -> str:
        """How two facts of the same kind go together."""
        if len(self.facts) < 2 or self.facts[0].kind != self.facts[1].kind:
            return "none"
        x, y = self.facts
        if x.qualities == y.qualities:
            return "same" if x.no == y.no else "unlike"
        i, j = (_ATTR_TO_IDX[f.qualities[0]] for f in (x, y))
        return "unlike" if _OPP_MAP.get(i) == j and x.no == y.no else "apart"

    def shape(self) -> Tuple[object, ...]:
        """The kind of message, whatever things, qualities and acts it is about."""
        number = tuple(("many" if t.count > 1 else "one", t.how) for t in self.things)
        facts = tuple((f.kind, f.about, len(f.qualities), f.way is not None, f.other, f.no, f.before) for f in self.facts)
        return (number, facts, self.reply, self.tie)
