"""
Telling all it knows of a situation: what it sees and feels there, what was done, and what it was told.

`Recounter` looks through what a conversation holds (things in view, what was said of them, what happened to
them) and makes `Account`s of several parts, which a `Teller` puts into words. `Telling` goes around a whole brain
in talk: when the person asks for all of it ("tell me everything"), it recounts, and everything else goes on to the
brain unchanged.

Learned: how to say it (`Teller`), and which utterances ask for all of it (`Request`, a small spiking circuit).
Fixed by hand: what is worth telling and in which order, that what was only told is always said to be so ("you told
me that ..."), and that what it feels itself is set against it if the two do not agree.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.conversation import Conversation, Reply, spelled_out
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.mind import recalling as memory
from neurogenesis.mind.recalling import Recall
from neurogenesis.speaking.account import CONTRAST, ME, NEW_VERBS, PEOPLE, REASON, RESULT, VERBS, YOU, Account, Clause, build_accounts
from neurogenesis.speaking.lessons import MASS, SENSES
from neurogenesis.speaking.meaning import ADVICE, BE, DO, GIVEN, GONE, HERE, KNOWN, MORE, NEW, Thing
from neurogenesis.speaking.teller import Teller
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.transformer.spiking_transformer import _ATTR_TO_IDX, _OPP_MAP, SpikingCorticalTransformer
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS

Deed = Tuple[Optional[str], str]     # who (if it knows) did what
Unit = Tuple[Clause, ...]            # parts that belong in one sentence, about things by their number in `Situation.things`
_PAIRS = tuple((a, _OPP_MAP[a]) for a in _OPP_MAP if a < _OPP_MAP[a] and ATTRIBUTE_WORDS[a] != "edible")
_NOT_YET = frozenset({"will", "would", "wants", "want", "can", "could", "if", "not", "never"})   # then it did not happen


def opposite(quality: str) -> Optional[str]:
    q = _OPP_MAP.get(_ATTR_TO_IDX[quality])
    return None if q is None else ATTRIBUTE_WORDS[q]


def learn_to_tell(model: SpikingCorticalTransformer, forms: Any = None, seed: int = 0, n_lessons: int = 8000) -> Teller:
    """Listen to somebody who tells things in sentences of one to three parts."""
    teller = Teller(_evokes(model), forms, seed, model.backend == "cpp")
    teller.learn(build_accounts(n_lessons, seed, verbs=(*VERBS, *NEW_VERBS)), set(model.sensory_brain.noun_word_to_slot) | set(PEOPLE))
    return teller


def _evokes(model: SpikingCorticalTransformer) -> Any:
    if dict(model.hear(["dangerous"])).get("dangerous") != "hazard":
        model.learn_meaning("dangerous", "hazard")
    known: Dict[str, Optional[str]] = {}

    def evokes(word: str) -> Optional[str]:
        if word in _ATTR_TO_IDX:
            return word
        if word not in known:
            known[word] = dict(model.hear([word])).get(word)
        return known[word]
    return evokes


# ---------------------------------------------------------------------------
# What there is to tell
# ---------------------------------------------------------------------------
@dataclass
class _Known:
    """What the brain holds about one thing in view."""
    thing: int                                   # its number
    there: bool                                  # it senses it, and was not only told that it is there
    felt: np.ndarray                             # how it is now, by its own senses or from memory
    told: Tuple[str, ...]
    lacks: Tuple[str, ...]
    done: Tuple[Deed, ...]
    became: Tuple[str, ...]


class Recounter:
    SURE = 0.6           # how strong a quality must be to be mentioned
    SURER = 0.75         # the same for a second quality of one sense, and for what it only works out: how a thing is after something was done to it
    APART = 0.35         # how far apart two things must be to be compared
    CHANGED = 0.25       # how much a quality must have grown to count as what came of a deed
    PARTS = (3, 3, 4, 4)       # of a sentence, as far as there is enough to say

    def __init__(self, teller: Teller, seed: int = 0):
        self.teller, self.rng = teller, np.random.default_rng(seed + 230_000)

    def one(self, options: Sequence[Any]) -> Any:
        return options[int(self.rng.integers(len(options)))]

    # -- Looking through what it holds ----------------------------------------------------------
    def _look(self, mind: Conversation, did: Dict[str, Sequence[Deed]], own: Set[str]) -> None:
        nouns, sensed = mind._nouns, getattr(mind, "sensed", {})
        names = [(t, mind.name(t)) for t in mind.scene if t in nouns]
        counts = Counter(n for _, n in names)
        self.things: List[Thing] = []
        self.known: List[_Known] = []
        at: Dict[str, int] = {}
        for t, name in names:
            if name in at:
                continue                 # another one just like it, which only counts
            at[name] = len(self.things)
            self.things.append(Thing(name, counts[name], KNOWN))
            if counts[name] == 1:        # of two bells it can not say which one it means
                self.known.append(self._know(mind, t, at[name], t in sensed, did.get(t, ()), t in own))
        self.at = at

    def _know(self, mind: Conversation, thing: str, i: int, there: bool, did: Sequence[Deed], own: bool) -> _Known:
        def alone() -> np.ndarray:
            """How it is or usually is, whatever was said or done."""
            if there:
                slots = mind.model.encode_scene_to_working_memory(["object_0"], raw_stimuli={0: mind._shown(thing)})      # type: ignore[attr-defined]
            else:
                slots = mind.model.encode_scene_to_working_memory([mind.name(thing)])
            return np.asarray(slots[0].sensory_profile, dtype=np.float32)

        usual = alone()
        said = [q for q in mind.changed.get(thing, ()) if q in _ATTR_TO_IDX]
        felt, became = usual, ()
        if thing in getattr(mind, "states", {}):
            felt = np.asarray(mind._in_mind([thing])[0].sensory_profile, dtype=np.float32).copy()
            for q in said:       # what was said since then is no feeling of its own
                for w in (q, opposite(q)):
                    if w is not None:
                        felt[_ATTR_TO_IDX[w]] = 0.0
            rise = felt - usual
            became = tuple(ATTRIBUTE_WORDS[k] for k in np.argsort(-rise) if rise[k] >= self.CHANGED and felt[k] >= self.SURER and ATTRIBUTE_WORDS[k] not in ("edible", "hazard"))[:2]
        if own:                  # it noticed that itself when it got hold of it
            for q in said:
                felt[_ATTR_TO_IDX[q]] = 1.0
                if opposite(q):
                    felt[_ATTR_TO_IDX[opposite(q)]] = 0.0
            said = []
        return _Known(i, there, felt, tuple(said), tuple(sorted(mind.lacks.get(thing, ()))), tuple(did), became)

    # -- What is worth telling -----------------------------------------------------------------------
    def _senses(self, k: _Known) -> List[Unit]:
        """What each sense tells most clearly, unless something else was said about it or it was just made so."""
        silent = {w for q in (*k.told, *k.lacks, *k.became) for w in (q, opposite(q))}
        out: List[Unit] = []
        for sense in self.rng.permutation(list(SENSES)):
            sense = str(sense)
            best = sorted((q for q in SENSES[sense] if q not in silent), key=lambda q: -k.felt[_ATTR_TO_IDX[q]])
            clear = tuple(q for n, q in enumerate(best[:2]) if k.felt[_ATTR_TO_IDX[q]] >= (self.SURER if n or k.done else self.SURE))
            if len(clear) == 2 and opposite(clear[0]) == clear[1]:
                clear = clear[:1]
            if clear:
                way = sense if k.there and not k.done else None
                out.append((Clause(BE, k.thing, does=way, qualities=clear),))
        return out

    def _deeds(self, k: _Known) -> List[Unit]:
        """What was done to it, and what came of that."""
        deeds = [Clause(DO, who, does=event, what=k.thing, before=True) for who, event in k.done if who is not None][-2:]
        now = [Clause(BE, k.thing, qualities=k.became)] if k.became else []
        if deeds and now:
            now = [replace(now[0], link=RESULT)]
        return [tuple(deeds + now)] if deeds or now else []

    def _told_of(self, k: _Known) -> List[Unit]:
        out: List[Unit] = []
        for no, qualities in ((False, k.told), (True, k.lacks)):
            for q in qualities[-2:]:
                said = Clause(BE, k.thing, qualities=(q,), no=no, told=True)
                feels = q if no else opposite(q)
                sense = next((s for s, qs in SENSES.items() if feels in qs), None)
                if k.there and sense is not None and k.felt[_ATTR_TO_IDX[feels]] >= self.SURE:
                    out.append((said, Clause(BE, k.thing, does=sense if not k.done else None, qualities=(feels,), link=CONTRAST)))
                elif not no or opposite(q) not in k.told:           # "not hot" is the same as "cold"
                    out.append((said,))
        return out

    def _advice(self, k: _Known) -> List[Unit]:
        q = max(("hazard", "sharp", "hot"), key=lambda q: k.felt[_ATTR_TO_IDX[q]])
        if k.felt[_ATTR_TO_IDX[q]] < 0.75 or q in k.told:
            return []
        return [(Clause(ADVICE, YOU, does="touch", what=k.thing, no=True), Clause(BE, k.thing, qualities=(q,), link=REASON))]

    def _between(self) -> List[Unit]:
        """How things differ, and what they share."""
        out: List[Unit] = []
        for x, y in [(x, y) for x in self.known for y in self.known if x.thing != y.thing]:
            silent = {w for k in (x, y) for q in (*k.told, *k.lacks) for w in (q, opposite(q))}
            pairs = [(ATTRIBUTE_WORDS[a], ATTRIBUTE_WORDS[b]) for pair in _PAIRS for a, b in (pair, pair[::-1]) if ATTRIBUTE_WORDS[a] not in silent]
            if not pairs:
                continue
            q, other = max(pairs, key=lambda p: x.felt[_ATTR_TO_IDX[p[0]]] - y.felt[_ATTR_TO_IDX[p[0]]])
            a, b = float(x.felt[_ATTR_TO_IDX[q]]), float(y.felt[_ATTR_TO_IDX[q]])
            if a - b >= self.APART:
                ways: List[Unit] = [(Clause(MORE, x.thing, what=y.thing, qualities=(q,)),)]
                if a >= self.SURE and b <= 1 - self.SURE:
                    ways += [(Clause(BE, x.thing, qualities=(q,)), Clause(BE, y.thing, qualities=(q,), no=True, link=CONTRAST)),
                             (Clause(BE, x.thing, qualities=(q,)), Clause(BE, y.thing, qualities=(other,), link=CONTRAST))]
                out.append(self.one(ways))
            both = max((p[0] for p in pairs), key=lambda q: min(x.felt[_ATTR_TO_IDX[q]], y.felt[_ATTR_TO_IDX[q]]))
            if x.thing < y.thing and min(x.felt[_ATTR_TO_IDX[both]], y.felt[_ATTR_TO_IDX[both]]) >= self.SURE:
                out.append((Clause(BE, x.thing, (y.thing,), qualities=(both,)),))
        return [out[int(i)] for i in self.rng.permutation(len(out))]

    def _named(self, word: str, many: bool = False) -> int:
        if word not in self.at:
            self.at[word] = len(self.things)
            self.things.append(Thing(word, 2 if many else 1, KNOWN))
        return self.at[word]

    def _happened(self, mind: Conversation, told: Sequence[Any]) -> List[Unit]:
        """Who did what to whom, as far as it was told and it knows a word for the deed."""
        out: List[Unit] = []
        forms = mind.listener.forms or self.teller.forms
        deeds = [(v, m) for v in sorted(self.teller.deeds) for m in ("now", "before", "going on")]
        for event in mind.happened:
            if _NOT_YET & {*event.words}:
                continue
            verb = next((v for w in event.words if w not in (event.doer, event.done_to)
                         if (v := w if w in self.teller.deeds else (forms.recognise(w, deeds) or (None,))[0])), None)
            if verb is not None and event.doer != event.done_to:
                out.append((Clause(DO, self._named(event.doer), does=verb, what=self._named(event.done_to), before=True, told=True),))
        for h in told:           # what `family.Talk` was told
            if h.does is None or h.what is None or h.when != "past" or h.form not in ("say", "deny") or h.what.is_pronoun:
                continue
            who = {"brain": ME, "parent": YOU}.get(h.who.noun)
            if who is None and h.who.is_pronoun:
                continue
            i = who if who is not None else self._named(h.who.noun, h.who.many)
            out.append((Clause(DO, i, does=h.does, what=self._named(h.what.noun, h.what.many), before=True, no=h.form == "deny", told=True),))
        return list(dict.fromkeys(out))

    # -- Making sentences of it ----------------------------------------------------------------------
    def _pack(self, units: Sequence[Unit]) -> List[Unit]:
        """Several units in each sentence. What was told stands at the end, so that it is clear what "you told me" goes with."""
        units = [*(u for u in units if not u[0].told), *(u for u in units if u[0].told)]
        out: List[Unit] = []
        now: List[Clause] = []
        limit = int(self.one(self.PARTS))
        for u in units:
            # Nothing goes on after a reason, or it would seem to be one more
            shut = bool(now) and (now[-1].link == REASON or now[-1].told and not u[0].told)
            if now and (len(now) + len(u) > limit or shut):
                out.append(tuple(now))
                now, limit = [], int(self.one(self.PARTS))
            now += u
        return [*out, tuple(now)] if now else out

    def _account(self, clauses: Unit, talked_of: Set[int]) -> Account:
        """`talked_of`: the only thing that the last sentence was about."""
        used = sorted({i for c in clauses for i in (c.who, *c.also, c.what) if isinstance(i, int)})
        new = {i: n for n, i in enumerate(used)}
        first = {i for c in clauses[:1] if c.kind == HERE for i in (c.who, *c.also)}
        things = tuple(replace(self.things[i], how=NEW if i in first else GIVEN if i in talked_of else KNOWN) for i in used)
        return Account(things, tuple(replace(c, who=new.get(c.who, c.who), what=new.get(c.what), also=tuple(new[i] for i in c.also)) for c in clauses))

    def accounts(
        self, mind: Conversation, asked: str = "all", about: Optional[str] = None, did: Optional[Dict[str, Sequence[Deed]]] = None,
        own: Sequence[str] = (), left: Sequence[str] = (), told: Sequence[Any] = (),
    ) -> List[Account]:
        """
        `asked`: for "all", what "happened", or what it was "told". `about`: only this thing. `did`: who did what to each
        thing. `own`: things of which it noticed itself what is in `mind.changed`. `left`: things that were
        here. `told`: what `family.Talk` heard about.
        """
        self._look(mind, did or {}, set(own))
        n = len(self.things)
        known = [k for k in self.known if about is None or self.things[k.thing].word == about]
        paragraphs: List[List[Unit]] = []
        if asked == "all" and about is None and n:
            paragraphs.append([(Clause(HERE, 0, tuple(range(1, min(n, 3)))),)])
            if n > 3:
                paragraphs.append([(Clause(HERE, 3, tuple(range(4, n))),)])
        for k in known:
            units = [] if asked == "told" else self._deeds(k)
            if asked == "all":
                units = [*self._senses(k)[:3 if about is None else 4], *units, *self._advice(k)]
            if asked in ("all", "told"):
                units += self._told_of(k)
            paragraphs.append(self._pack(units))
        if asked == "all":
            between = [u for u in self._between() if about is None or any(self.things[i].word == about for c in u for i in (c.who, c.what) if isinstance(i, int))]
            paragraphs.append(self._pack(between[:2]))
        events = [u for u in self._happened(mind, told) if about is None or about in [self.things[i].word for c in u for i in (c.who, c.what) if isinstance(i, int)]]
        paragraphs.append(self._pack(events[-6:]))
        gone = [self._named(mind.name(t)) for t in left if about in (None, t) and mind.name(t) not in mind.scene]
        if gone and asked != "told":
            paragraphs.append([(Clause(GONE, i),) for i in gone[-2:]])
        out: List[Account] = []
        for paragraph in paragraphs:
            talked_of: Set[int] = set()
            for clauses in paragraph:
                out.append(self._account(clauses, talked_of))
                things = {i for c in clauses for i in (c.who, *c.also, c.what) if isinstance(i, int)}
                talked_of = things if len(things) == 1 else set()
        return out


# ---------------------------------------------------------------------------
# Being asked for it
# ---------------------------------------------------------------------------
ALL, HAPPENED, TOLD, ELSE = REQUESTS = ("all", "happened", "told", "else")
ASKING: Dict[str, Tuple[str, ...]] = {
    ALL: (
        "tell me everything .", "tell me everything you know .", "tell me everything you see .", "what do you see ?", "tell me all of it .",
        "what is going on here ?", "say everything you know .", "tell me everything about {n} .", "tell me everything you know about {n} .",
        "what is around you ?", "describe everything .", "describe everything you see .", "tell me all about {n} .", "i want to know everything .",
        "i want to know everything about {n} .", "say all there is to say about {n} .", "can you tell me everything about {n} ?",
        "can you describe everything ?", "please tell me everything .", "what can you see ?", "what can you tell me ?", "tell me more .",
        "tell me more about {n} .", "say more .", "say more about {n} .", "could you tell me more about {n} ?", "what do you see here ?",
        "what do you know ?", "now tell me everything .", "tell me what you see .", "tell me what is there .", "tell me what is around you .",
        "let me hear everything .", "let me hear all about {n} .", "tell the whole story .", "give me the whole story of {n} .", "look around and tell me .",
        "look around , what do you see ?", "tell me about everything here .", "do tell me everything .", "well , tell me all about it .",
        "what else do you know ?", "what else do you know about {n} ?", "what else can you say about {n} ?", "what else do you see ?",
    ),
    HAPPENED: (
        "what happened ?", "what has happened ?", "tell me what happened .", "what happened here ?", "what happened to {n} ?", "what happened with {n} ?",
        "tell me what happened to {n} .", "what did you do ?", "what did i do ?", "what have you done ?", "what have we done ?", "what did we do ?",
        "tell me what you did .", "tell me what i did .", "tell me what we did .", "what was done to {n} ?", "what did you do with {n} ?",
        "what did i do to {n} ?", "what did you do to {n} ?", "and what happened then ?", "what happened today ?", "say what happened .",
        "do you know what happened ?", "do you remember what happened ?", "can you tell me what happened ?", "so what happened ?",
    ),
    TOLD: (
        "what did i tell you ?", "what did i say ?", "what have i told you ?", "tell me what i told you .", "tell me what i said .", "what did i tell you about {n} ?",
        "what did i say about {n} ?", "what do you remember ?", "what were you told ?", "what were you told about {n} ?", "do you remember what i told you ?",
        "do you remember what i said about {n} ?", "say what i told you .", "say again what i said .", "what have you heard ?", "what have you heard about {n} ?",
        "repeat what i told you .", "can you repeat what i said ?", "what was it that i told you ?", "tell me again what i said .",
    ),
}


def _frames(starts: Sequence[str], ends: Sequence[str]) -> Tuple[str, ...]:
    return tuple(f"{a} {b}" for a in starts for b in ends)


# Most ways of asking are put together from two halves
_SAY = ("tell me", "tell me again", "can you tell me", "could you tell me", "say", "let me hear", "describe", "explain", "go on , tell me", "i wish to hear", "i would like to hear")
_EVERY = ("everything", "all", "anything and everything", "the whole thing", "all things", "every thing", "it all")
ASKING[ALL] += (
    *_frames(_SAY, [f"{x} ." for x in ("everything", "it all", "all you know", "all that you know", "all you see", "everything that you see", "everything there is", "all that is there", "every thing that is here")]),
    *_frames(_SAY, [f"{x} about {{n}} ." for x in _EVERY]), *_frames(_SAY, [f"{x} you know about {{n}} ." for x in _EVERY]),
    *_frames(("what do you", "what can you"), ("see there ?", "see now ?", "see right now ?", "find here ?", "say about all this ?", "feel and see ?", "hear and see ?")),
    *_frames(("is there anything", "is there something", "what"), ("else to say about {n} ?", "more to say about {n} ?", "else that you know about {n} ?", "more that you know ?", "else here ?")),
    *_frames(("give me", "i want", "i would like"), ("the whole story .", "the full story .", "a full story about {n} .", "a long story .", "all of it .")),
    *_frames(("what is", "what things are"), ("here ?", "all here ?", "around here ?", "there around you ?", "there to tell ?")),
    *_frames(("give me", "i want", "i would like", "let me have"), ("a description .", "a description of {n} .", "a whole description of it all .", "a report .")),
    *_frames(("what is there", "what do we have", "what is there for you", "say what is there"), ("here ?", "in view ?", "to look at ?", "to see here ?", "to tell ?")),
)
ASKING[HAPPENED] += (
    *_frames(("what happened", "what has happened", "tell me what happened", "say what happened", "so what happened"), ("now ?", "so far ?", "before ?", "to it ?", "while i was away ?", "with all of this ?", "in here ?")),
    *_frames(("tell me", "can you tell me", "say", "tell me again", "explain"), ("what was done .", "what you have done .", "what i have done .", "what has been done .", "all that was done .", "all that happened .", "what happened to {n} .")),
    *_frames(("what did you", "what did i", "what did we", "what have you", "what have i"), ("do before ?", "do here ?", "do so far ?", "done so far ?", "done with them ?", "do with {n} before ?")),
)
ASKING[TOLD] += (
    *_frames(("what did i", "what have i"), ("tell you until now ?", "tell you so far ?", "told you so far ?", "say so far ?", "say of {n} ?", "tell you of {n} ?", "tell you today ?")),
    *_frames(("tell me", "can you tell me", "say", "repeat", "do you know", "do you remember"), ("what i told you before .", "what i said to you .", "what i told you about {n} .", "what i said about {n} .", "all i told you .", "the things i told you .")),
    *_frames(("what were you", "what have you been"), ("told so far ?", "told before ?", "told by me ?", "told of {n} ?")),
    *_frames(("tell me what", "say what", "tell me all that"), ("you were told about {n} .", "you have been told .", "you have heard .", "you heard about {n} .", "you were told by me .")),
    *_frames(("which words did i", "what things did i", "what all did i"), ("say ?", "say to you ?", "tell you ?", "tell you about ?")),
)


class Request:
    """Hears whether everything is asked for, and what kind of everything."""
    CAREFUL = 1.0        # evidence by which it must be clearer than anything else a person might say

    def __init__(self, seed: int = 0, use_cpp: bool = True):
        self.sorter = Sorter(REQUESTS, seed + 23, n_cues=8192, use_cpp=use_cpp)
        self.seed = seed

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Request":
        return self      # it does not change by listening

    @staticmethod
    def cues(words: Sequence[str], things: Any) -> List[Tuple[str, ...]]:
        w = ["<start>"] + ["<thing>" if x in things else x for x in words if x not in ("the", "a", "an", "please", ",")] + ["<end>"]
        out: List[Tuple[str, ...]] = [("1", x) for x in w[1:-1]] + [("2", *x) for x in zip(w, w[1:])] + [("3", *x) for x in zip(w, w[1:], w[2:])]
        return list(dict.fromkeys([*out, ("begins", *w[1:3]), ("long", str(min(len(w), 12) // 3))]))

    def learn(self, else_: Sequence[Sequence[str]], things: Sequence[str], n: int = 1500) -> None:
        """`else_`: other things people say, each a sentence in words."""
        rng, names = np.random.default_rng(self.seed + 231_000), sorted(things)
        heard: List[Tuple[Sequence[str], str]] = []
        for kind, wordings in ASKING.items():
            for _ in range(n // 3):
                text = wordings[rng.integers(len(wordings))].replace("{n}", f"the {names[rng.integers(len(names))]}")
                heard.append((text.split(), kind))
        asking = {tuple(x) for x, _ in heard}
        rest = [x for x in else_ if tuple(x) not in asking]
        heard += [(rest[int(i)], ELSE) for i in rng.permutation(len(rest))[:2 * n]]
        order = rng.permutation(len(heard))
        for i, lr in zip(range(0, len(order), 4), np.geomspace(0.3, 0.03, len(order) // 4 + 1)):
            group = [heard[int(j)] for j in order[i:i + 4]]
            self.sorter.practise([self.cues(w, things) for w, _ in group], [k for _, k in group], lr)

    def hears(self, words: Sequence[str], things: Any) -> str:
        cues = [self.cues(words, things)]
        kind = self.sorter.sort(cues)[0][0] or ELSE
        if kind == ELSE:
            return ELSE
        return self.sorter.sort(cues, None, [kind], self.CAREFUL)[0][0] or ELSE      # held back, it must still win


def _other_talk(conversation: Conversation, seed: int) -> List[Tuple[str, ...]]:
    """What people say to it otherwise: the sentences all its other skills learned from."""
    from neurogenesis.conversation.events import build_event_lessons
    from neurogenesis.conversation.goals import LESSONS as WISHES
    from neurogenesis.conversation.lessons import build_lessons
    from neurogenesis.mind.lessons import CALLS, TALK, WISH, build
    from neurogenesis.world.sensory_world import CORE_CONCEPTS

    rng = np.random.default_rng(seed + 232_000)
    out: List[Tuple[str, ...]] = [tuple(x.words) for x in build_lessons(3000, seed + 3)]
    slots = {"n": CORE_CONCEPTS, "q": ATTRIBUTE_WORDS, "e": ("heat", "cool", "soak", "drop"), "c": ("harder", "hotter", "more")}
    for call in CALLS:
        if call not in (WISH, TALK):
            out += [tuple(w) for w in build(call, 300, slots, rng)]
    for x in build_event_lessons(400, seed + 3):
        out += [x.told, x.asked]
    out += [tuple(w.replace("{", "").replace("}", "").split()) for ws in WISHES.values() for w in ws]
    return out


class Telling:
    """A brain in talk (`family.Talk`, `mind.Mind` or a plain `Conversation`) that can also tell all it knows of what is around it."""

    def __init__(self, brain: Any, recounter: Recounter, request: Request):
        self.brain, self.recounter, self.request = brain, recounter, request
        self._forget()

    @property
    def conversation(self) -> Conversation:
        return getattr(self.brain, "conversation", self.brain)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "brain":
            raise AttributeError(name)
        return getattr(self.brain, name)

    # -- Following who did what -----------------------------------------------------------------
    def _forget(self) -> None:
        self.did: Dict[str, List[Deed]] = {}
        self.own: Set[str] = set()
        self.left: List[str] = []
        self.earlier = list(getattr(self.brain, "told", ()))         # what it heard before this began
        self._scene_of: Any = getattr(self.conversation, "changed", None)      # a new day gives it a new, empty one

    def _follow(self, words: Sequence[str], before: Dict[str, Tuple[str, ...]], scene: Sequence[str]) -> None:
        """What just happened, and who did it. The brain keeps only what was done."""
        mind = self.conversation
        calls = getattr(mind, "calls", [])
        who = None if _NOT_YET & {*words} else next(({"i": YOU, "you": ME}.get(w) for w in words if w in ("i", "you", "we", "he", "she", "they")), ME)
        for thing, story in getattr(mind, "story", {}).items():
            old = before.get(thing, ())
            if "make" in calls and thing == mind.last:
                self.did.setdefault(thing, []).extend((ME, event) for event in story)        # it tried until it was so
            elif len(story) > len(old):
                new = [(who, event) for event in story[len(old):]]
                if not old and isinstance(mind, Recall) and thing in mind._since:      # done on another day, and only now it comes to mind
                    then = [(ME if t.by_me else YOU, t.what[0]) for t in mind._earlier(thing) if t.kind == "did"]
                    new[:len(then)] = then[:len(new)]
                self.did.setdefault(thing, []).extend(new)
        self.did = {t: d for t, d in self.did.items() if t in mind.scene or t in getattr(mind, "story", {})}
        if "wish" in calls and mind.last is not None:
            self.own.add(mind.last)
        elif mind.last in self.own and "again" not in calls and mind.changed.get(mind.last) != self._was:
            self.own.discard(mind.last)          # now it was told something about it
        self.left = [t for t in [*self.left, *(t for t in scene if t not in mind.scene and t in mind._nouns)] if t not in mind.scene]

    def say(self, text: str) -> Any:
        mind = self.conversation
        if mind.changed is not self._scene_of:
            self._forget()
        words = [mind.listener.own_name(w) for w in tokenize_text(spelled_out(text.lower().strip()).replace("!", "."))]
        asked = self.asked_for(words)
        if asked != ELSE:
            said = " ".join(self.recount(asked, words)) or self._from_memory(words)
            if said:
                mind.begin_turn(words)
                return Reply(said, "tell all", mind.last)
        before = {t: tuple(s) for t, s in getattr(mind, "story", {}).items()}
        scene, self._was = list(mind.scene), list(mind.changed.get(mind.last, ())) if mind.last else None
        reply = self.brain.say(text)
        if mind.changed is not self._scene_of:
            same = self._scene_of is not None and bool(scene) and set(scene) <= set(mind.scene)      # it was put back as it stood, for "in other words"
            if same:
                self._scene_of = mind.changed
            else:
                self._forget()
        self._follow(words, before, scene)
        self._pick_up_form(words)
        return reply

    def asked_for(self, words: Sequence[str]) -> str:
        """What it is asked to tell all about, or ELSE. Changes nothing."""
        mind = self.conversation
        if not words or sum(w in (".", "?") for w in words) > 1 or mind.puzzle is not None or getattr(mind, "unknown", None):
            return ELSE
        asked = self.request.hears(words, mind._nouns)
        return ELSE if asked == ELSE or self._of_other_days(asked, words) else asked

    def _from_memory(self, words: Sequence[str]) -> Optional[str]:
        """There is nothing here to tell of, but there may have been on other days."""
        mind = self.conversation
        return mind.all_told(next((mind.name(w) for w in words if w in mind._nouns), None)) if isinstance(mind, Recall) else None

    def _of_other_days(self, asked: str, words: Sequence[str]) -> bool:
        """
        Whether the memory of what was said on other days (`mind.recalling.Recall`) should answer this, and not a story
        about what is here: "what happened yesterday ?", or "what did i tell you about the bell ?" if that was in an earlier talk.
        """
        mind = self.conversation
        kind = mind._kind_of_recall(words) if isinstance(mind, Recall) else memory.ELSE
        if kind == memory.DAY:
            return memory.time_in(mind._with_day(words))[0] != 0
        if kind != memory.ABOUT:
            return kind != memory.ELSE
        about = next((mind.name(w) for w in words if w in mind._nouns), None)
        return about is not None and (about not in mind.scene or asked == TOLD and any(
            about in (t.about, *t.what, *t.words) and t.talk != mind.diary.talk for t in mind.diary.told))

    def _pick_up_form(self, words: Sequence[str]) -> None:
        """It heard "found" when it was told that somebody did find something, so it can say so too."""
        told = getattr(self.brain, "told", ())
        if not told or self._from_earlier(told[-1]) or told[-1].when != "past":
            return
        base = told[-1].does
        form = next((w for w in words if self.brain.speaker.stands_for.get(w) == base), None)
        if base is not None and form is not None:
            self.recounter.teller.hear_form(base, "before", form)

    def _from_earlier(self, told: Any) -> bool:
        """The same may have been told again since, so equal is not enough."""
        return any(h is told for h in self.earlier)

    def accounts(self, asked: str = ALL, about: Optional[str] = None) -> List[Account]:
        told = getattr(self.brain, "told", ())
        if asked != TOLD:
            told = [h for h in told if not self._from_earlier(h)]
        return self.recounter.accounts(self.conversation, asked, about, self.did, tuple(self.own), self.left, told)

    def recount(self, asked: str, words: Sequence[str] = ()) -> List[str]:
        """Everything it has to say about that, in sentences; nothing if there is nothing."""
        mind = self.conversation
        about = next((w for w in words if w in mind._nouns), None)
        if about is None and "it" in words[1:] and "about" in words and mind.last in mind.scene:
            about = mind.name(mind.last)
        return [self.recounter.teller.say(a) for a in self.accounts(asked, about)]      # one by one, so that it notices how it said the last one

    def meet(self, *stimuli: Any, **more: Any) -> Any:
        reply = self.conversation.meet(*stimuli, **more)      # type: ignore[attr-defined]
        self._forget()
        return reply

    def start_over(self) -> None:
        self.brain.start_over()
        self._forget()

    def sleep(self) -> None:
        self.brain.sleep()
        self._forget()

    # -- Saving ------------------------------------------------------------------------------------
    @staticmethod
    def _paths(path: str | Path) -> Tuple[Path, Path]:
        return Path(path).with_suffix(".teller.npz"), Path(path).with_suffix(".request.npz")

    @classmethod
    def kept_at(cls, path: str | Path) -> bool:
        return all(p.exists() for p in cls._paths(path))

    def save(self, path: str | Path) -> None:
        self.brain.save(path)
        self.save_telling(path)

    def save_telling(self, path: str | Path) -> None:
        teller, request = self._paths(path)
        self.recounter.teller.save(teller)
        np.savez_compressed(request, weights=self.request.sorter.net.syn_weight, meta_json=json.dumps(
            {"seed": self.request.seed, "cues": [repr(c) for c in self.request.sorter.cues], "growths": self.request.sorter.growths}))

    @classmethod
    def around(cls, brain: Any, path: Optional[str | Path] = None, seed: Optional[int] = None) -> "Telling":
        """This brain with what it needs for telling: kept at `path`, or else learned now (about two minutes)."""
        import ast

        mind: Conversation = getattr(brain, "conversation", brain)
        cpp = mind.model.backend == "cpp"
        seed = mind.model.seed if seed is None else seed
        request = Request(seed, cpp)
        if path is not None and cls.kept_at(path):
            kept = cls._paths(path)
            teller = Teller.load(kept[0], _evokes(mind.model), cpp)
            data = np.load(kept[1], allow_pickle=False)
            meta = json.loads(str(data["meta_json"]))
            request = Request(meta["seed"], cpp)
            for n in meta["growths"][1:]:
                request.sorter.grow(n)
            request.sorter.cues = {ast.literal_eval(c): i for i, c in enumerate(meta["cues"])}
            request.sorter.net.syn_weight[:] = data["weights"]
        else:
            teller = learn_to_tell(mind.model, None, seed)
            request.learn(_other_talk(mind, seed), sorted(mind.model.sensory_brain.noun_word_to_slot))
        return cls(brain, Recounter(teller, seed), request)
