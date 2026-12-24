"""
Things happening, and sentences about them, for learning verbs.

What happens to whom and which sentences say so come from VerbNet, a dictionary of English verbs
made by linguists (`verbs.json`, see `tools/make_verb_table.py`): 73 verbs that toddlers use, in 45
classes with a common meaning. What VerbNet does not tell is made up here: a way of moving for every
verb, so that running does not look like walking, how badly things are seen, and what else is
going on at the same time.

Usually several things happen at once among the same people and things, and nobody points. A gift
can be seen as giving and as getting: `other_side` is the same happening with the other one in
the leading part.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.world.sensory_world import CORE_CONCEPTS, EmbodiedWorld

VERBS: Dict[str, dict] = json.loads(Path(__file__).with_name("verbs.json").read_text())
CLASS_OF: Dict[str, str] = {v: d["class"] for v, d in VERBS.items()}
PERSONS: Tuple[str, ...] = ("girl", "boy", "woman", "man", "baby", "doctor")
PRONOUNS: Dict[str, FrozenSet[str]] = {
    "she": frozenset({"girl", "woman", "doctor"}), "he": frozenset({"boy", "man", "doctor"}), "it": frozenset(),
}
OBJECT_FORM = {"she": "her", "he": "him", "it": "it"}
N_MANNERS, MANNERS_PER_VERB = 24, 3
BEFORE = {   # what is said around the event; the verb keeps its plain form
    "lesson": ("look , {} .", "now {} .", "you see {} .", "oh , {} ."),
    "test": ("today {} .", "wait , {} ."),
}
# Seen from its other side, a happening has another one in the leading part
_OTHER_SIDE = (("had", "gets"), ("gets", "had"))


@dataclass
class Participant:
    word: str                            # for a thing, the brain has to recognise it from `picture`
    person: bool
    seen: Set[str] = field(default_factory=set)
    picture: Optional[np.ndarray] = field(default=None, repr=False)
    taken_for: Optional[str] = None      # what the brain took it for, once it has looked


@dataclass
class Happening:
    who: List[Participant]
    manner: FrozenSet[int]
    verb: str = ""                       # for the examiner only

    def named(self, word: str) -> Optional[Participant]:
        return next((p for p in self.who if p.word == word), None)


@dataclass
class Scene:
    """One sentence, and all that is going on when it is said. `about` is for the examiner only."""
    words: Tuple[str, ...]
    happenings: List[Happening]
    about: int
    subject: str


class VerbWorld:
    OVERLOOKED = 0.15        # share of what could be seen of someone that is missed
    IMAGINED = 0.3           # mistaken impressions per happening
    PRONOUN = 0.25
    UNRELATED = 2            # other things going on

    def __init__(self, seed: int):
        self.senses = EmbodiedWorld(seed)
        self.rng = np.random.default_rng(seed + 170_000)
        self.manner = {
            v: frozenset(int(m) for m in self.rng.choice(N_MANNERS, MANNERS_PER_VERB, replace=False)) for v in VERBS
        }

    def _pick(self, options: Sequence):
        return options[int(self.rng.integers(len(options)))]

    # -- Happenings ----------------------------------------------------------------
    def happen(self, verb: str, frame: Optional[dict] = None, cast: Sequence[Participant] = ()) -> Tuple[Happening, Dict[str, str]]:
        """Someone does it, as far as possible the ones in `cast`. Also returns who has which role."""
        frame = frame or self._pick(VERBS[verb]["frames"])
        noun_phrases = [p for p in frame["sentence"] if p != "VERB"]
        free = [replace(p, seen=set()) for p in cast]
        self.rng.shuffle(free)
        who, roles = [], {}
        for role, seen in frame["seen"].items():
            # "slid John the book" needs somebody who can take it
            taker = role == "Destination" and [None, role] in noun_phrases[1:-1]
            person = taker or role in VERBS[verb]["persons"]
            if role in ("Destination", "Theme") and not taker and self.rng.random() < 0.2:
                person = not person and [None, role] not in noun_phrases[:1]
            one = next((p for p in free if p.person == person), None)
            if one is None:
                taken = {p.word for p in (*who, *free)}
                one = Participant(self._pick([w for w in (PERSONS if person else CORE_CONCEPTS) if w not in taken]), person)
            else:
                free = [p for p in free if p is not one]
            who.append(replace(one, seen=set(seen)))
            roles[role] = one.word
        return Happening(who, self.manner[verb], verb), roles

    @staticmethod
    def other_side(h: Happening) -> Optional[Happening]:
        """The same, with the one who was at the other end in the leading part; None if there is none."""
        lead = next((p for p in h.who if "acts" in p.seen), None)
        if lead is None:
            return None
        for mine, theirs in _OTHER_SIDE:
            other = next((p for p in h.who if theirs in p.seen and p is not lead and p.person), None)
            if mine in lead.seen and other is not None:
                break
        else:
            return None
        who = [
            replace(p, seen=p.seen - {"acts"} if p is lead else p.seen | {"acts"} if p is other else set(p.seen)) for p in h.who
        ]
        return Happening(who, h.manner, "")

    def glimpse(self, h: Happening) -> Happening:
        """What is noticed of it. Things get a picture, people are told apart as they are."""
        rng = self.rng
        who = [
            replace(
                p, seen={s for s in sorted(p.seen) if rng.random() >= self.OVERLOOKED},
                taken_for=None,
                picture=None if p.person else self.senses.sample(p.word, rng=rng).image,
            ) for p in h.who
        ]
        for _ in range(rng.poisson(self.IMAGINED)):
            self._pick(who).seen.add(self._pick(SIGHTS))
        manner = {m for m in sorted(h.manner) if rng.random() >= self.OVERLOOKED}
        if rng.random() < self.IMAGINED:
            manner.add(int(rng.integers(N_MANNERS)))
        rng.shuffle(who)
        return Happening(who, frozenset(manner), h.verb)

    # -- Sentences -----------------------------------------------------------------
    def say(self, verb: str, frame: dict, roles: Dict[str, str], word: str, around: str = "lesson", pronouns: bool = True) -> Tuple[str, ...]:
        out: List[str] = []
        for i, part in enumerate(frame["sentence"]):
            if part == "VERB":
                out.append(word)
                continue
            preps, role = part
            if preps:
                out.append(self._pick(preps))
            noun = roles[role]
            standing_in = [p for p, whom in PRONOUNS.items() if noun in whom or (p == "it" and noun not in PERSONS)]
            if pronouns and standing_in and self.rng.random() < self.PRONOUN:
                pronoun = self._pick(standing_in)
                out.append(pronoun if i == 0 else OBJECT_FORM[pronoun])
            else:
                out += ["the", noun]
        out.insert(out.index(word), "will")
        return tuple(self._pick(BEFORE[around]).format(" ".join(out)).split())

    def scene(self, verb: str, word: str, others: Sequence[str] = tuple(VERBS), *, alone: bool = False, around: str = "lesson") -> Scene:
        """Somebody says a sentence with `word` for `verb`, amid other things that go on (unless `alone`)."""
        frame = self._pick(VERBS[verb]["frames"])
        real, roles = self.happen(verb, frame)
        going_on = [real]
        if not alone:
            twin = self.other_side(real)
            going_on += [twin] if twin is not None else []
            while len(going_on) < 1 + self.UNRELATED + (twin is not None):
                other = self._pick([v for v in others if CLASS_OF[v] != CLASS_OF[verb]])
                going_on.append(self.happen(other, cast=real.who)[0])
        order = self.rng.permutation(len(going_on))
        return Scene(
            self.say(verb, frame, roles, word, around), [self.glimpse(going_on[i]) for i in order],
            int(np.flatnonzero(order == 0)[0]), roles[frame["sentence"][0][1]],
        )


SIGHTS: Tuple[str, ...] = tuple(sorted({s for d in VERBS.values() for f in d["frames"] for seen in f["seen"].values() for s in seen}))
