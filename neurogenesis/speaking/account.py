"""
Several things to say at once, and what a grown-up makes of them in one sentence.

An `Account` is what is meant, without words: things, and `Clause`s about them that hang together (one gives
the reason for another, or stands against it, or was only told by somebody). `make_up_account` makes up
accounts for lessons and tests, and `Storyteller` says them in correct English, now this way and now that.
Only lessons use `Storyteller`; `teller.Teller` has to find out from its sentences how to say an account.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from neurogenesis.conversation.events import DOABLE
from neurogenesis.family.english import past
from neurogenesis.speaking.lessons import _LONG, _NUMBERS, _WORD_FOR, ACTS, MASS, SENSES, spell
from neurogenesis.speaking.meaning import ADVICE, BE, DO, GIVEN, GONE, HERE, KNOWN, MORE, NAME, NEW, Message, Thing
from neurogenesis.transformer.spiking_transformer import _ATTR_TO_IDX, _OPP_MAP
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS
from neurogenesis.world.verbs import forms

ME, YOU = "i", "you"
Who = Union[int, str]                # which thing, or ME or YOU
# How a clause hangs together with the one before. SETTING says that it is when the next one was so ("when i bit it , ...")
CONTRAST, REASON, RESULT, SETTING = LINKS = ("contrast", "reason", "result", "setting")
# People, and the word that points back at each
PEOPLE: Dict[str, str] = {"girl": "she", "boy": "he", "woman": "she", "man": "he"}
AS_OBJECT = {"he": "him", "she": "her", "they": "them", "it": "it"}
DEEDS = ("heat", "cool", "soak", "drop")         # what is done to things at home (`world.events`)
PARTICLE = {"look": "at", "listen": "to"}
# Verbs and names that no lesson uses, to test whether it can say what it never heard said
NEW_VERBS = ("carry", "kick", "push", "wipe", "cook", "tickle", "climb", "kiss")
VERBS = tuple(v for v in DOABLE if v not in NEW_VERBS and v not in ACTS)
NEW_NAMES = ("orange", "peach", "feather", "ember", "ubavo", "blick", "imona", "tove", "kiki", "dax", "elipo", "wug")


@dataclass(frozen=True)
class Clause:
    """
    BE     `who` (and `also`) has `qualities`, noticed by a sense if `does` is one ("feel")
    DO     `who` does it to `what`
    HERE   `who` (and `also`) is there, beside `what` if that is given
    MORE   `who` has more of a quality than `what`
    ADVICE one can do it to `what`, or with `no` should not
    """
    kind: str
    who: Who
    also: Tuple[int, ...] = ()
    does: Optional[str] = None
    what: Optional[int] = None
    qualities: Tuple[str, ...] = ()
    no: bool = False
    before: bool = False
    told: bool = False                   # known only because the person said so
    link: Optional[str] = None


@dataclass(frozen=True)
class Account:
    things: Tuple[Thing, ...]
    clauses: Tuple[Clause, ...]
    reply: Optional[str] = None


def from_message(m: Message) -> Account:
    """The same thing meant, in the form for longer sentences."""
    clauses: List[Clause] = []
    for f in m.facts:
        c = Clause(f.kind, f.about, (), f.way, f.other, f.qualities, f.no, f.before)
        if f.kind in (DO, ADVICE):
            c = replace(c, who=ME if f.kind == DO else YOU, what=f.about)
        clauses.append(c)
    if len(clauses) == 2:
        x, y = clauses
        if x.kind == BE == y.kind and m.tie == "same":
            clauses = [replace(x, also=(y.who,))]
        elif x.kind == DO:
            clauses[0] = replace(x, link=SETTING)
        else:
            clauses[1] = replace(y, link=REASON if x.kind == ADVICE else CONTRAST if m.tie == "unlike" else None)
    return Account(m.things, tuple(clauses), m.reply)


def points_back(t: Thing) -> str:
    """The word that can stand for a thing: "it", "they", "he" or "she"."""
    return "they" if t.count > 1 else PEOPLE.get(t.word, "it")


def early_quality(clauses: Sequence[Clause], k: int) -> bool:
    """Whether the next clause only says what the thing just mentioned is like, so that it can go before its name: "a red apple"."""
    if k + 1 >= len(clauses):
        return False
    x, y = clauses[k], clauses[k + 1]
    return (x.kind == HERE and not x.also and y.kind == BE and y.link is None and y.who == x.who and not y.also
            and y.does is None and not y.no and not y.told and y.before == x.before)


class Storyteller:
    """Says an account in one sentence of correct English."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def some(self, p: float) -> bool:
        return bool(self.rng.random() < p)

    def say(self, a: Account) -> str:
        self._leads_on = False         # whether "when ... ," or "the apple that i bit" was said, after which nothing joins
        self.a, self.mentioned, self.subject = a, [i for i, t in enumerate(a.things) if t.how == GIVEN], None
        words = [a.reply, ","] if a.reply else []
        k, told, that = 0, False, False
        while k < len(a.clauses):
            c = a.clauses[k]
            joined = self._joined_by(k)
            words += joined
            self._leads_on = False
            if c.told:
                words += ["that"] if told else (["you", "told", "me", "that"] if self.some(0.6) else ["you", "said", "that"])
            told = c.told
            if c.link == SETTING and k + 1 < len(a.clauses):
                nxt = a.clauses[k + 1]
                way = "when" if c.what is None or c.what != nxt.who or nxt.also or self.a.things[c.what].how != KNOWN or c.what in self.mentioned or not self.some(0.35) else "that"
                if way == "that":           # "the apple that i bit tasted sweet"
                    words += self._name(c.what) + ["that"] + self._subject(c, False) + self._does(c)
                    self.subject, that, self._leads_on = (nxt.who, nxt.also), True, True
                    k += 1
                    continue
                if self.some(0.6):
                    words += ["when", *self._clause(c, k, False), ","]
                    self._leads_on = True
                    k += 1
                    continue
            early = early_quality(a.clauses, k) and self.some(0.5)
            words += self._clause(c, k, that, early, "," not in joined)
            that = False
            if c.link == RESULT and not c.before and c.kind == BE:
                words.append("now")
            if early:
                rest = a.clauses[k + 1].qualities[1:]
                if not rest:
                    k += 1
                else:
                    self.a = a = replace(a, clauses=(*a.clauses[:k + 1], replace(a.clauses[k + 1], qualities=rest), *a.clauses[k + 2:]))
            k += 1
        return " ".join([*words, "."])

    def _joined_by(self, k: int) -> List[str]:
        cs = self.a.clauses
        c, before = cs[k], cs[k - 1] if k else None
        if before is None:
            return []
        if before.link == SETTING:
            return [] if self._leads_on else ["and"]
        if c.link == CONTRAST:
            return [",", "but"] if len(cs) > 2 else ["but"]
        if c.link == REASON:
            return ["because"]
        if c.link == RESULT:
            return [",", "so"]
        first = k - 1
        while first > 0 and cs[first].link is None:
            first -= 1
        last = k
        while last + 1 < len(cs) and cs[last + 1].link in (None, SETTING) and cs[last].link != SETTING:
            last += 1
        if last - first < 2:
            return ["and"]
        return [","] if k < last else [",", "and"]

    # -- Things ---------------------------------------------------------------------
    def _name(self, i: int, quality: str = "") -> List[str]:
        t = self.a.things[i]
        again, self.mentioned = i in self.mentioned, [*(x for x in self.mentioned if x != i), i]
        noun = form_of(t.word, "many") if t.count > 1 else t.word
        words = ([quality] if quality else []) + [noun]
        if again or t.how != NEW:
            return ["the", *words]
        if t.count > 1:
            return [_NUMBERS[t.count], *words]
        return ["some" if t.word in MASS else "an" if words[0][0] in "aeiou" else "a", *words]

    def _back(self, i: int) -> Optional[str]:
        """The word that points back at a thing, if it can only mean this one."""
        word = points_back(self.a.things[i])
        return word if i in self.mentioned and not any(j != i and points_back(self.a.things[j]) == word for j in self.mentioned) else None

    def _subject(self, c: Clause, dropped: bool) -> List[str]:
        same, self.subject = self.subject == (c.who, c.also), (c.who, c.also)
        if dropped:
            return []
        if isinstance(c.who, str):
            return [c.who]
        if not c.also:
            back = self._back(c.who)
            if back and (same or self.some(0.8)):
                self.mentioned = [*(x for x in self.mentioned if x != c.who), c.who]
                return [back]
            return self._name(c.who)
        return self._several((c.who, *c.also))

    def _several(self, things: Sequence[int]) -> List[str]:
        words: List[str] = []
        for n, i in enumerate(things):
            words += ([] if n == 0 else ["and"] if n == len(things) - 1 else [","]) + self._name(i)
        return words

    def _object(self, i: int) -> List[str]:
        back = self._back(i)
        if back and self.some(0.85):
            self.mentioned = [*(x for x in self.mentioned if x != i), i]
            return [AS_OBJECT[back]]
        return self._name(i)

    # -- What is said of them -----------------------------------------------------------
    def _person(self, c: Clause) -> str:
        if isinstance(c.who, str):
            return c.who
        return "many" if self.a.things[c.who].count > 1 or c.also and c.kind != HERE else "one"

    def _does(self, c: Clause) -> List[str]:
        """The verb with its helpers: "touched", "does not look at"."""
        person, verb = self._person(c), str(c.does)
        particle = [PARTICLE[verb]] if verb in PARTICLE and c.kind != BE else []
        if c.no:
            return ["did" if c.before else "does" if person == "one" else "do", "not", verb, *particle]
        return [form_of(verb, "before") if c.before else form_of(verb, "now") if person == "one" else verb, *particle]

    def _be(self, c: Clause) -> List[str]:
        person = self._person(c)
        many = person in ("many", YOU)
        return [("were" if many else "was") if c.before else "are" if many else "is", *(["not"] if c.no else [])]

    @staticmethod
    def _list(qualities: Sequence[str]) -> List[str]:
        words: List[str] = []
        for n, q in enumerate(qualities):
            words += ([] if n == 0 else ["and"] if n == len(qualities) - 1 else [","]) + [_WORD_FOR.get(q, q)]
        return words

    def _clause(self, c: Clause, k: int, dropped: bool, early: bool = False, may: bool = False) -> List[str]:
        """`dropped`: who it is about was just said. `early`: the first quality of the next clause goes before the name. `may`: it could be left out if it is the same as before."""
        if c.kind == ADVICE:
            self.subject = None
            return [*(["do", "not"] if c.no else ["you", "can"]), str(c.does), *([PARTICLE[c.does]] if c.does in PARTICLE else []), *self._object(int(c.what))]
        if c.kind == HERE:
            be, self.subject = self._be(c), None
            if early:
                q = self.a.clauses[k + 1].qualities[0]
                things = self._name(int(c.who), _WORD_FOR.get(q, q))
            else:
                things = self._several((int(c.who), *c.also))
            return ["there", *be, *things, *([*(["next", "to"] if self.some(0.5) else ["beside"]), *self._name(c.what)] if c.what is not None else [])]
        if c.kind == NAME:
            return [*("they are" if self.a.things[int(c.who)].count > 1 else "it is").split(), *self._name(int(c.who))]
        same = self.subject == (c.who, c.also)
        before = self.a.clauses[k - 1] if k else None
        dropped = dropped or may and before is not None and may_drop(before, c) and same and self.some(0.4)
        who = self._subject(c, dropped)
        if c.kind == DO:
            return [*who, *self._does(c), *self._object(int(c.what))]
        if c.kind == GONE:
            return [*who, *self._be(c), "gone"]
        if c.kind == MORE:
            q = c.qualities[0]
            more = ["more", _WORD_FOR.get(q, q)] if q in _LONG else [spell(q, "er")]
            return [*who, *self._be(c), *more, "than", *self._name(int(c.what))]
        return [*who, *(self._be(c) if c.does is None else self._does(c)), *self._list(c.qualities)]


def may_drop(before: Clause, c: Clause) -> bool:
    """Whether a clause need not say again who it is about: "the apple is red and tastes sweet"."""
    kinds = (BE, DO, MORE)
    return (before.who, before.also) == (c.who, c.also) and before.kind in kinds and c.kind in kinds and c.link in (None, CONTRAST) and before.link != SETTING and before.told == c.told and not c.told


def form_of(word: str, meaning: str) -> str:
    """How English says it. Only for lessons and marking."""
    if meaning == "many":
        return {"man": "men", "woman": "women"}.get(word) or spell(word, "s")
    if word in DOABLE:
        return forms(word)["past" if meaning == "before" else "s"]
    if meaning == "now":
        return spell(word, "s")
    return {"feel": "felt", "hold": "held", "bite": "bit", "see": "saw"}.get(word) or past(word)


# ---------------------------------------------------------------------------
# Things one could tell
# ---------------------------------------------------------------------------
def make_up_account(
    rng: np.random.Generator, n_clauses: int, names: Sequence[str] = CORE_CONCEPTS, verbs: Sequence[str] = VERBS, mass: FrozenSet[str] = MASS,
) -> Account:
    """
    Something to tell in `n_clauses` parts, each about something that was mentioned or something new. It need not be
    true: what matters here is only how it is said.
    """
    def one(options: Sequence):
        return options[int(rng.integers(len(options)))]

    def some(p: float) -> bool:
        return bool(rng.random() < p)

    words = [str(w) for w in rng.choice(names, 4, replace=False)]
    things: List[Thing] = []
    clauses: List[Clause] = []

    def new_thing(*hows: str) -> int:
        w = words[len(things)]
        things.append(Thing(w, 1 if w in mass or some(0.65) else int(rng.integers(2, 5)), one(hows)))
        return len(things) - 1

    def person() -> Who:
        if some(0.5):
            return one((ME, YOU))
        old = [i for i, t in enumerate(things) if t.word in PEOPLE]
        if old:
            return one(old)
        things.append(Thing(str(one(tuple(PEOPLE))), 1 if some(0.8) else 2, KNOWN))
        words.insert(len(things) - 1, "")
        return len(things) - 1

    def felt(n: int, not_: Sequence[str] = ()) -> Tuple[Tuple[str, ...], str]:
        way = one(tuple(SENSES))
        out: List[str] = []
        for q in rng.permutation(SENSES[way]):
            q = str(q)
            if len(out) < n and q not in not_ and not any(_OPP_MAP.get(_ATTR_TO_IDX[x]) == _ATTR_TO_IDX[q] for x in (*out, *not_)):
                out.append(q)
        return (tuple(out) or felt(n)[0]), way

    said: Dict[int, List[str]] = {}

    def like(i: int, no: bool, before: bool, told: bool = False, link: Optional[str] = None, also: Tuple[int, ...] = ()) -> Clause:
        qs, way = felt(1 if no else int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15])), said.get(i, ()))
        said.setdefault(i, []).extend(qs)
        return Clause(BE, i, also, way if some(0.4) else None, None, qs, no, before, told, link)

    def topic() -> int:
        """Mostly what was just talked about."""
        inanimate = [i for i, t in enumerate(things) if t.word not in PEOPLE]
        if inanimate and (some(0.7) or len(things) >= 4):
            return inanimate[-1]
        return new_thing(KNOWN) if len(things) < 4 else inanimate[-1] if inanimate else 0

    def deed(what: int, before: bool, **more) -> Clause:
        verb = str(one((*ACTS, "see", *DEEDS))) if some(0.6) else str(one(tuple(verbs)))
        return Clause(DO, person(), (), verb, what, (), some(0.15), before, **more)

    if some(0.12):
        things.append(Thing(words[0], 1 if words[0] in mass or some(0.65) else 2, GIVEN))
    while len(clauses) < n_clauses:
        left, room = n_clauses - len(clauses), len(things) <= 2
        last = clauses[-1] if clauses else None
        moves = ["be", "be", "do", "do"]
        if last is None and not things:
            moves += ["here", "here", "list"]
        if room:
            moves += ["more", "alike"]
        if left >= 2 and (last is None or not last.told):
            moves += ["felt", "felt", "advice", "change"]
        if last is not None and last.link != SETTING and last.kind != ADVICE:
            moves += ["against", "against"]
        moves += ["told"] if last is None or left == 1 or last.told else []
        if last is not None and last.told:
            moves = ["told", "against", "against"]         # so that it is clear which parts were told
        move = one(moves)
        before = some(0.45)
        if move == "be":
            clauses.append(like(topic(), some(0.25), before))
        elif move == "do":
            clauses.append(deed(topic(), before))
        elif move == "here":
            i = new_thing(NEW)
            clauses.append(Clause(HERE, i, what=new_thing(NEW, KNOWN) if some(0.4) else None, before=before))
            if left >= 2 and clauses[-1].what is None:
                clauses.append(like(i, False, before) if some(0.5) else replace(like(i, False, before), does=None))
        elif move == "list":
            clauses.append(Clause(HERE, new_thing(NEW), tuple(new_thing(NEW) for _ in range(int(rng.integers(1, 3)))), before=before))
        elif move == "more":
            i = topic()
            q = one([q for q in ATTRIBUTE_WORDS if q not in ("hazard", "edible")])
            clauses.append(Clause(MORE, i, what=new_thing(KNOWN), qualities=(q,), no=some(0.25), before=before))
        elif move == "alike":
            i = topic()
            clauses.append(like(i, some(0.2), before, also=(new_thing(KNOWN),)))
        elif move == "felt":                 # "when i touched the bell , it felt cold"
            i = topic()
            clauses += [replace(deed(i, before, link=SETTING), no=False, does=str(one(ACTS))), like(i, some(0.2), before)]
        elif move == "advice":
            i, fine = topic(), some(0.4)
            why = Clause(BE, i, qualities=(one(("hot", "sharp", "hazard")),), no=fine)
            can = Clause(ADVICE, YOU, does=str(one(ACTS)), what=i, no=not fine)
            clauses += [can, replace(why, link=REASON)] if some(0.5) else [why, replace(can, link=RESULT)]
        elif move == "change":               # "i heated the ice , so it is wet now"
            i = topic()
            clauses += [Clause(DO, person(), (), str(one(DEEDS)), i, before=True), replace(like(i, some(0.15), False), link=RESULT)]
        elif move == "told":
            clauses.append(like(topic(), some(0.2), before, True) if some(0.5) else replace(deed(topic(), True), told=True))
        elif move == "against":
            if last.kind == BE and not last.also and not last.told and room and some(0.5):
                clauses.append(replace(last, who=new_thing(KNOWN), no=not last.no, link=CONTRAST, qualities=last.qualities[:1]))
            else:
                clauses.append(like(topic(), some(0.5), before, link=CONTRAST))
    clauses = clauses[:n_clauses]
    if clauses[-1].link == SETTING:
        clauses[-1] = replace(clauses[-1], link=None)
    if not all(0 <= i < len(things) for c in clauses for i in (*(x for x in (c.who, c.what) if isinstance(x, int)), *c.also)):
        return make_up_account(rng, n_clauses, names, verbs, mass)
    used = sorted({i for c in clauses for i in (*(x for x in (c.who, c.what) if isinstance(x, int)), *c.also)})
    at = {i: n for n, i in enumerate(used)}
    clauses = [replace(c, who=at.get(c.who, c.who), what=at.get(c.what), also=tuple(at[i] for i in c.also)) for c in clauses]
    if any(c.what is not None and c.what in (c.who, *c.also) or c.who in c.also for c in clauses):
        return make_up_account(rng, n_clauses, names, verbs, mass)
    return Account(tuple(things[i] for i in used), tuple(clauses), str(one(("yes", "no", "okay"))) if some(0.06) else None)


# -- Kinds of account kept out of lessons ---------------------------------------------
def turns(a: Account) -> Set[Tuple[object, ...]]:
    """How it goes from each clause to the next."""
    def kind(c: Clause) -> Tuple[object, ...]:
        return (c.kind, c.does is not None, c.no, c.before)
    return {(kind(x), y.link if x.link != SETTING else SETTING, kind(y), y.who == x.who) for x, y in zip(a.clauses, a.clauses[1:])}


def withheld(a: Account, seed: int, share: float = 0.2) -> bool:
    """
    Whether it goes from one clause to the next in a way that no lesson of this brain does. Never so for advice:
    it only comes with its reason, so keeping that out would keep "you can" out of the lessons altogether.
    """
    return any(ADVICE not in (t[0][0], t[2][0]) and zlib.crc32(repr((seed, t)).encode()) % 1000 < 1000 * share for t in turns(a))


def build_accounts(n: int, seed: int, names: Sequence[str] = CORE_CONCEPTS, keep_out: bool = False, verbs: Sequence[str] = VERBS) -> List[Tuple[Account, str]]:
    """Lessons: things to tell in one to three clauses, with what the grown-up says. Longer ones are never heard."""
    from neurogenesis.speaking.lessons import make_up_message
    rng = np.random.default_rng(seed + 190_001)
    grown_up = Storyteller(rng)
    out: List[Tuple[Account, str]] = []
    while len(out) < n:
        a = from_message(make_up_message(rng, names)) if rng.random() < 0.3 else make_up_account(rng, int(rng.choice([1, 2, 3], p=[0.2, 0.35, 0.45])), names, verbs)
        if not (keep_out and withheld(a, seed)):
            out.append((a, grown_up.say(a)))
    return out
