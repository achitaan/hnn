"""
Who did what to whom: "the bell is kicked by the spoon . what did the kicking ?"

`EventListener` learns two things from sentences said while something is seen to happen: which of
the ones named in a sentence is the one who acts, and whether a question asks for that one or for the
one it is done to. It never learns this verb by verb. What it hears of a verb that it does not know is
only how it ends, so that "the coin is gorped by the bell" is clear although "gorp" is not.

Nobody explains anything. Who acts is seen, now and then wrongly. For a question, a grown-up
looks at the one that is asked for, and the brain goes by what it took that one's part to be.

Fixed by hand: the kinds of cues (neighbouring words, order, endings), that what was told is kept as
a list of events, and that a question is about the last of them that fits.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.lessons import build_lessons
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.world.sensory_world import CORE_CONCEPTS
from neurogenesis.world.verb_world import N_MANNERS, PERSONS, Happening, VerbWorld
from neurogenesis.world.verbs import VERBS, forms

EVENT, ASKS_DOER, ASKS_DONE_TO, OTHER = WANTS = ("event", "asks doer", "asks done to", "other")
DOER, DONE_TO = SIDES = ("doer", "done to")
# Verbs that somebody can do to somebody or something, and the frame that says so
DOABLE: Dict[str, dict] = {
    v: f for v, d in VERBS.items() for f in d["frames"]
    if f["sentence"][0] == [None, "A"] and len(f["sentence"]) == 3 and f["sentence"][2][0] is None
}

# a does it to b. The verb is {s} "kicks", {ing}, {past}, {done} "is kicked" or {plain}.
TOLD: Dict[str, Tuple[str, ...]] = {
    "active": (
        "the {a} {s} the {b} .", "the {a} {past} the {b} .", "the {a} is {ing} the {b} .", "the {a} was {ing} the {b} .",
        "the {a} will {plain} the {b} .", "look , the {a} {s} the {b} .", "now the {a} {s} the {b} .", "a {a} {past} a {b} .",
        "the {a} has {done} the {b} .", "oh , the {a} just {past} the {b} .", "today the {a} {past} the {b} .",
        "it is the {a} that {s} the {b} .", "i saw the {a} {plain} the {b} .", "i think the {a} {s} the {b} .",
        "did you see the {a} {plain} the {b} ?", "did you see how the {a} {past} the {b} ?", "watch the {a} {plain} the {b} .",
        "you know , the {a} {past} my {b} .", "do you see that the {a} {s} the {b} ?", "there , the {a} is {ing} a {b} .",
        "we saw the {a} {ing} the {b} .", "guess what , the {a} {past} the {b} .", "the {a} wants to {plain} the {b} .",
        "that {a} had {done} our {b} .", "the {a} can {plain} the {b} .", "here the {a} {s} the {b} for a while .",
        "the {a} came and {past} the {b} .", "first the {a} {past} the {b} .", "the little {a} {past} the big {b} .",
    ),
    "passive": (
        "the {b} is {done} by the {a} .", "the {b} was {done} by the {a} .", "the {b} is being {done} by the {a} .",
        "the {b} will be {done} by the {a} .", "look , the {b} is {done} by the {a} .", "now the {b} is {done} by the {a} .",
        "a {b} was {done} by a {a} .", "the {b} has been {done} by the {a} .", "today the {b} was {done} by the {a} .",
        "the {b} got {done} by the {a} .", "the {b} gets {done} by the {a} .", "i think the {b} is {done} by the {a} .",
        "did you see the {b} being {done} by the {a} ?", "did you see how the {b} was {done} by the {a} ?",
        "you know , my {b} was {done} by the {a} .", "do you see that the {b} is {done} by the {a} ?", "there , a {b} is being {done} by the {a} .",
        "we saw the {b} get {done} by the {a} .", "guess what , the {b} got {done} by the {a} .", "the {b} wants to be {done} by the {a} .",
        "our {b} had been {done} by that {a} .", "the {b} can be {done} by the {a} .", "first the {b} was {done} by the {a} .",
        "the big {b} was {done} by the little {a} .", "it was the {b} that was {done} by the {a} .",
    ),
}
ASKED: Dict[str, Tuple[str, ...]] = {
    ASKS_DOER: (
        "what is {ing} ?", "what does the {ing} ?", "what did the {ing} ?", "what {past} the {b} ?", "what {s} the {b} ?",
        "what is {ing} the {b} ?", "who is {ing} ?", "who {s} the {b} ?", "who {past} it ?", "which of them is {ing} ?",
        "which one is {ing} the {b} ?", "which one {past} the other ?", "what was the {b} {done} by ?", "what is it that {s} the {b} ?",
        "who was {ing} ?", "and which one was {ing} ?", "tell me what {s} the {b} .", "tell me which one is {ing} .",
        "which of the two did the {ing} ?", "what is the {b} {done} by ?",
        "i wonder what {past} the {b} .", "can you tell me what {s} the {b} ?", "do you remember what {past} the {b} ?",
        "say what {past} the {b} .", "can you tell me who was {ing} ?", "i want to know which one {s} the {b} .", "do you remember who did the {ing} ?",
        "what has {done} the {b} ?", "who has been {ing} ?", "what {past} it ?", "so who {s} the {b} ?", "by what was the {b} {done} ?",
        "who was the {b} {done} by ?", "and the {b} , what {past} it ?", "what could be {ing} the {b} ?", "which thing {past} the {b} ?",
        "what was {ing} here ?", "what is doing the {ing} ?", "do you see what is {ing} the {b} ?", "the {b} is {done} by which one ?",
        "who {past} ?", "which one {past} ?", "what {s} ?", "which of them {s} ?", "which is the one that {past} ?", "who is the one that {s} ?",
        "which one did it ?", "who did that ?", "what did that ?", "what is the {ing} one ?", "who is behind the {ing} ?", "who began the {ing} ?",
        "which of the two {past} ?", "what keeps {ing} ?", "which is the {ing} one ?",
    ),
    ASKS_DONE_TO: (
        "what is {done} ?", "what was {done} ?", "what is being {done} ?", "what does the {a} {plain} ?", "what did the {a} {plain} ?",
        "what is the {a} {ing} ?", "who is {done} ?", "who was {done} by the {a} ?", "which of them is {done} ?",
        "which one is {done} by the {a} ?", "which one was {done} ?", "what is {done} by the {a} ?", "what is it that the {a} {s} ?",
        "who is being {done} ?", "and which one is {done} ?", "tell me what the {a} {s} .", "tell me which one was {done} .",
        "which of the two got {done} ?", "what got {done} ?",
        "i wonder what was {done} .", "can you tell me what the {a} {past} ?", "do you remember what the {a} {past} ?",
        "say what was {done} .", "can you tell me who is {done} ?", "i want to know which one the {a} {s} .", "do you remember who was {done} ?",
        "what has the {a} {done} ?", "what has been {done} ?", "so what does the {a} {plain} ?", "who did the {a} {plain} ?",
        "which one does the {a} {plain} ?", "and the {a} , what did it {plain} ?", "what could the {a} be {ing} ?", "which thing was {done} ?",
        "what was {done} here ?", "what was the {a} {ing} ?", "do you see what the {a} is {ing} ?", "what was it that got {done} ?", "the {a} is {ing} which one ?",
        "who had to take the {ing} ?", "what feels the {ing} ?", "which one got the {ing} ?", "what has to bear the {ing} ?", "who did it happen to ?",
        "to which one did it happen ?", "what was it done to ?", "who was that done to ?", "which one does that happen to ?",
        "what is the {done} one ?", "which is the one being {done} ?", "who is at the other end of the {ing} ?",
        "what will get {done} ?", "who is getting {done} ?", "what keeps getting {done} ?", "who became {done} ?", "say who had to be {done} .",
        "is it the one that was {done} ?", "who had the {ing} ?", "what comes in for the {ing} ?",
        "who is the one {done} ?", "which one is it done to ?", "which one takes the {ing} ?", "which thing gets the {ing} ?",
        "what suffers the {ing} ?", "the one that is {done} is what ?", "tell me the one that is {done} .",
    ),
}


@dataclass(frozen=True)
class Told:
    """Something that happened, as understood from a sentence."""
    words: Tuple[str, ...]
    doer: str
    done_to: str


@dataclass(frozen=True)
class EventLesson:
    told: Tuple[str, ...]
    asked: Tuple[str, ...]
    seen: Happening              # while the first sentence was said
    looked_at: str               # by the grown-up, while asking


def build_event_lessons(n: int, seed: int, verbs: Sequence[str] = tuple(DOABLE), told: Dict[str, Tuple[str, ...]] = TOLD,
                        asked: Dict[str, Tuple[str, ...]] = ASKED) -> List[EventLesson]:
    world = VerbWorld(seed + 77)
    rng = np.random.default_rng(seed + 200_000)

    def pick(options):
        return options[int(rng.integers(len(options)))]

    out: List[EventLesson] = []
    while len(out) < n:
        verb = str(pick(list(verbs)))
        h, roles = world.happen(verb, DOABLE[verb])
        a, b = roles["A"], roles[DOABLE[verb]["sentence"][2][1]]
        seen = world.glimpse(h)
        if rng.random() < 0.5:       # half of the time it is a thing that acts, as in a cartoon
            thing = str(pick([t for t in CORE_CONCEPTS if t not in roles.values()]))
            for p in seen.who:
                p.word = thing if p.word == a else p.word
            a = thing
        parts = {"a": a, "b": b, **forms(verb)}
        side = pick((ASKS_DOER, ASKS_DONE_TO))
        out.append(EventLesson(
            tuple(pick(told[pick(list(told))]).format(**parts).split()), tuple(pick(asked[side]).format(**parts).split()),
            seen, parts["a" if side == ASKS_DOER else "b"],
        ))
    return out


class EventListener:
    LR = (0.10, 0.01)
    OFTEN = 20            # times a word is heard before it is familiar
    ONE_WAY = 0.6         # share of the times a verb is heard that the same way of moving is seen

    def __init__(self, nouns: Sequence[str], seed: int = 0, use_cpp: bool = True):
        self.nouns = {*nouns, *PERSONS}
        self.wants = Sorter(WANTS, seed + 21, n_cues=2048, use_cpp=use_cpp)
        self.plays = Sorter(SIDES, seed + 22, n_cues=1024, use_cpp=use_cpp)
        self.voice = Sorter(SIDES, seed + 23, n_cues=1024, use_cpp=use_cpp)    # the part of the one before the verb
        self.familiar: set = set()        # words heard often enough to be used as they are
        self.goes_with: Dict[str, set] = {}   # "ate" and "eating", heard about the same event

    # -- What it goes by ------------------------------------------------------------
    def _shape(self, words: Sequence[str]) -> List[str]:
        return [
            "<one>" if w in self.nouns else w if w in self.familiar or not w.isalpha()
            else "<..ing>" if w.endswith("ing") else "<..ed>" if w.endswith("ed") else "<..s>" if w.endswith("s") else "<..>"
            for w in words
        ]

    @staticmethod
    def _sentence_cues(shape: Sequence[str]) -> List[Hashable]:
        framed = ["<start>", *shape, "<end>"]
        named = shape.count("<one>")
        return [
            *dict.fromkeys(framed[1:-1]), *dict.fromkeys(zip(framed, framed[1:])), *dict.fromkeys(zip(framed, framed[1:], framed[2:])),
            ("named", min(named, 3)), ("ends", shape[-1]), ("named", min(named, 3), "ends", shape[-1]),
        ]

    @staticmethod
    def _place_cues(shape: Sequence[str], i: int) -> List[Hashable]:
        framed = ["<start>", "<start>", *shape, "<end>", "<end>"]
        b2, b1, _, a1, a2 = framed[i:i + 5]
        nth = "first" if "<one>" not in shape[:i] else "later"
        # "a" and "the" say nothing about the part, but hide the word before them
        if b1 in ("the", "a"):
            b1 = b2
        by = "by" in shape
        return [("before", b1), ("after", a1), ("after2", a1, a2), nth, (nth, "by", by), (nth, "after", a1), (nth, "before", b1)]

    def _verb_cues(self, words: Sequence[str], about: Sequence[str]) -> Optional[Tuple[int, List[Hashable]]]:
        """
        Where the verb is that `about`, another sentence, has as well, and what is right around it, as in
        "gets gorped by". Where it is used like a noun, what counts is what is done with it: "did the
        gorping", "felt the gorping". None if there is no such verb.
        """
        theirs = self.content(about)
        at = next((i for i, w in enumerate(words) if w in self.content(words) and any(self._alike(w, x) for x in theirs)), None)
        if at is None:
            return None
        framed = ["<start>", "<start>", *self._shape(words), "<end>", "<end>"]
        b2, b1, end, a1, _ = framed[at:at + 5]
        if b1 == "the":
            before = [w for w in framed[:at + 1] if w not in ("the", "all")]
            return at, [("with it", before[-1]), ("with it", before[-2], before[-1])]
        return at, [("end", end), ("before", b1), (b1, end), (b2, b1, end), (end, "after", a1)]

    # -- Learning ---------------------------------------------------------------------
    def learn(self, lessons: Sequence[EventLesson], other: Sequence[Sequence[str]]) -> None:
        """`other` are sentences that are said in conversations about something else."""
        self._get_familiar(lessons, other)
        rng = np.random.default_rng(self.wants.seed)
        batch = 16
        rates = np.geomspace(*self.LR, max(1, len(lessons) // batch + 1))
        for k in range(0, len(lessons), batch):
            items: List[Tuple[Sequence[str], str]] = []
            sides: List[Tuple[List[Hashable], str]] = []
            voices: List[Tuple[List[Hashable], str]] = []

            def note_voice(words: Sequence[str], about: Sequence[str], doer: str, asked_for: Optional[str] = None) -> None:
                verb = self._verb_cues(words, about)
                if verb is not None:
                    before = next((w for w in words[:verb[0]] if w in self.nouns), asked_for)
                    if before is not None:
                        voices.append((verb[1], DOER if before == doer else DONE_TO))

            for x in lessons[k:k + batch]:
                for a, b in product(self.content(x.told), self.content(x.asked)):
                    self.goes_with.setdefault(a, set()).add(b)
                    self.goes_with.setdefault(b, set()).add(a)
                shape = self._shape(x.told)
                acting = [p.word for p in x.seen.who if "acts" in p.seen]
                if len(acting) == 1:      # otherwise it did not notice who did it
                    sides += [
                        (self._place_cues(shape, i), DOER if w == acting[0] else DONE_TO)
                        for i, w in enumerate(x.told) if w in self.nouns
                    ]
                    note_voice(x.told, x.asked, acting[0])
                items.append((x.told, EVENT))
                told = self.understand(x.told)
                if told is not None and x.looked_at in (told.doer, told.done_to):
                    items.append((x.asked, ASKS_DOER if x.looked_at == told.doer else ASKS_DONE_TO))
                    note_voice(x.asked, x.told, told.doer, x.looked_at)
                    asked = self._shape(x.asked)     # one named in the question has the part it had before
                    sides += [
                        (self._place_cues(asked, i), DOER if w == told.doer else DONE_TO)
                        for i, w in enumerate(x.asked) if w in (told.doer, told.done_to)
                    ]
            items += [(other[int(j)], OTHER) for j in rng.integers(len(other), size=batch)]
            rate = rates[k // batch]
            if sides:
                self.plays.practise([c for c, _ in sides], [s for _, s in sides], rate)
            if voices:
                self.voice.practise([c for c, _ in voices], [v for _, v in voices], rate)
            self.wants.practise([self._sentence_cues(self._shape(w)) for w, _ in items], [kind for _, kind in items], rate)

    def _get_familiar(self, lessons: Sequence[EventLesson], other: Sequence[Sequence[str]]) -> None:
        """
        Little words come up again and again, whatever is happening. A verb keeps company with one
        way of moving, and that is how it is told from them, even if it is heard as often.
        """
        count: Dict[str, int] = {}
        ways: Dict[str, np.ndarray] = {}
        for words, moving in (*((s, x.seen.manner) for x in lessons for s in (x.told, x.asked)), *((s, None) for s in other)):
            for w in {w for w in words if w.isalpha() and w not in self.nouns}:
                count[w] = count.get(w, 0) + 1
                if moving is not None:
                    ways.setdefault(w, np.zeros(N_MANNERS + 1))[[*moving, N_MANNERS]] += 1
        self.familiar = {
            w for w, n in count.items()
            if n >= self.OFTEN and not (w in ways and ways[w][:-1].max() > self.ONE_WAY * ways[w][-1])
        }

    # -- Understanding ------------------------------------------------------------------
    def wants_what(self, words: Sequence[str], told: Sequence[Told] = ()) -> str:
        """
        A sentence that does not name two cannot tell who did what to whom. One with the verb of
        something told before (`told`) is about that, however it is put. If a question names one of
        the two, it asks for the other, so what counts is the part of the one named. If it
        names nobody, "who" or "which one" stands where a name would, and what counts are the words around
        the verb, which it also knows from sentences that are no questions ("gets gorped").
        """
        named = {w for w in words if w in self.nouns}
        could = {ASKS_DOER, ASKS_DONE_TO} | ({EVENT} if len(named) > 1 else set())
        if not self.reminds(words, told):
            could.add(OTHER)
        wants = self.wants.sort([self._sentence_cues(self._shape(words))], [frozenset(could)])[0][0] or OTHER
        if wants in (ASKS_DOER, ASKS_DONE_TO) and len(named) == 1:
            i = next(i for i, w in enumerate(words) if w in named)
            part, _ = self.plays.sort([self._place_cues(self._shape(words), i)])[0]
            wants = {DOER: ASKS_DONE_TO, DONE_TO: ASKS_DOER}.get(part, wants)
        elif wants in (ASKS_DOER, ASKS_DONE_TO) and not named:
            verb = next((v for event in told[::-1] if (v := self._verb_cues(words, event.words)) is not None), None)
            part = self.voice.sort([verb[1]])[0][0] if verb is not None else None
            wants = {DOER: ASKS_DOER, DONE_TO: ASKS_DONE_TO}.get(part, wants)
        return wants

    def reminds(self, words: Sequence[str], told: Sequence[Told]) -> bool:
        return any(self._alike(w, x) for event in told for x in self.content(event.words) for w in self.content(words))

    def understand(self, words: Sequence[str]) -> Optional[Told]:
        """Who does it to whom; None unless two are named."""
        at = [i for i, w in enumerate(words) if w in self.nouns]
        if len({words[i] for i in at}) != 2:
            return None
        shape = self._shape(words)
        early = [e for _, e in self.plays.sort([self._place_cues(shape, i) for i in at], [frozenset({DOER})] * len(at))]
        late = [e for _, e in self.plays.sort([self._place_cues(shape, i) for i in at], [frozenset({DONE_TO})] * len(at))]
        doer = words[at[int(np.argmax(np.subtract(early, late)))]]
        return Told(tuple(words), doer, next(words[i] for i in at if words[i] != doer))

    def content(self, words: Sequence[str]) -> List[str]:
        """What is left without names and familiar words, mostly the verb."""
        return [w for w in words if w.isalpha() and w not in self.familiar and w not in self.nouns]

    def _alike(self, a: str, b: str) -> bool:
        """"kicked" sounds like "kicking"; that "ate" goes with "eating" has to be heard."""
        n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return n >= 3 or n == min(len(a), len(b)) or b in self.goes_with.get(a, ())

    def answer(self, words: Sequence[str], wanted: str, told: Sequence[Told]) -> Optional[str]:
        """The one asked for, of the last event told that fits the question best; None if none does."""
        asked, named = self.content(words), [w for w in words if w in self.nouns]
        best, best_fit = None, 0
        for event in told:
            given = event.done_to if wanted == ASKS_DOER else event.doer
            about = any(self._alike(w, x) for x in self.content(event.words) for w in asked)
            if (asked and not about) or any(w not in (event.doer, event.done_to) for w in named):
                continue
            fit = 1 + (given in named)
            if fit >= best_fit:
                best, best_fit = event, fit
        return best and (best.doer if wanted == ASKS_DOER else best.done_to)

    # -- Saving ----------------------------------------------------------------------------
    def state(self) -> Dict[str, Any]:
        return {"seed": self.wants.seed - 21, "wants": self.wants.state(), "plays": self.plays.state(), "voice": self.voice.state(), "familiar": sorted(self.familiar),
                "goes_with": {a: sorted(b) for a, b in sorted(self.goes_with.items())}}

    def restore(self, state: Dict[str, Any], wants: np.ndarray, plays: np.ndarray, voice: np.ndarray) -> None:
        self.wants.restore(state["wants"], wants)
        self.plays.restore(state["plays"], plays)
        self.voice.restore(state["voice"], voice)
        self.familiar = set(state["familiar"])
        self.goes_with = {a: set(b) for a, b in state["goes_with"].items()}


def learn_events(nouns: Sequence[str], seed: int = 0, n: int = 3000, verbs: Sequence[str] = tuple(DOABLE), use_cpp: bool = True) -> EventListener:
    ear = EventListener(nouns, seed, use_cpp)
    # Enough other sentences that the little words in them ("just", "idea") get familiar
    ear.learn(build_event_lessons(n, seed, verbs), [x.words for x in build_lessons(4 * n, seed + 500)])
    return ear
