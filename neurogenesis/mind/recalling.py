"""
Remembering what was said on other days and in other conversations.

`Recall` is the part of `Mind` that writes what it is told into the diary (`Diary.told`) and gets it out again:

  "is the pillow wet ?"                      the pillow is taken for the one it was told of, so that counts
  "i see a pillow . is it wet ?"             a pillow it has not met before, so nothing it was told counts
  "who kicked the bell ?"                    also if that was days ago
  "was the pillow wet two days ago ?"        as things stood then
  "when did i tell you that it is wet ?", "did i ever say ...", "what did i tell you about ...", "what happened yesterday ?"
  "what is my name ?"                        no skill has any use for "my name is sam .", but it can say it again

That a question is one about what was said is learned (`Recaller`, a spiking circuit) from sentences. Fixed by hand:
what is written down, that the last word on something counts, that "the" means the one it knows and "a" a new one, how
days are counted, which old sentence fits a question, and that old sentences are told in the words they were said in.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, Hashable, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.conversation import LOST, NEW, REPLIES, Conversation, _Question
from neurogenesis.conversation.events import DOABLE, OTHER, Told, build_event_lessons
from neurogenesis.conversation.lessons import build_lessons
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.mind.lessons import TALK
from neurogenesis.shared.experience import Diary, Hearsay
from neurogenesis.transformer.spiking_transformer import _ATTR_TO_IDX
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS
from neurogenesis.world.verb_world import PERSONS
from neurogenesis.world.verbs import forms

ABOUT, WHEN, DID, DAY, THEN, ELSE = ASKS = ("about", "when", "did", "day", "then", "else")
NOBODY_KNOWS = "i do not know ."
NEVER_TOLD = "you never told me that ."
NOTHING_TOLD = "you told me nothing about the {n} ."
NOTHING_THEN = "i remember nothing from {when} ."

RECALL = "recall"

# -- Days ------------------------------------------------------------------------------
NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
_DAYS = {("today",): 0, ("this", "morning"): 0, ("yesterday",): 1, ("last", "night"): 1, ("the", "day", "before", "yesterday"): 2,
         ("a", "week", "ago"): 7, ("one", "week", "ago"): 7, ("last", "week"): 7, ("a", "day", "ago"): 1}


def time_in(words: Sequence[str]) -> Tuple[Optional[int], List[str]]:
    """How many days ago it says, if it does, and the words with "<when>" in that place."""
    words = list(words)
    for n in (4, 3, 2, 1):
        for i in range(len(words) - n + 1):
            part = tuple(words[i:i + n])
            days = _DAYS.get(part)
            if days is None and n == 3 and part[1] in ("day", "days") and part[2] == "ago":
                days = int(part[0]) if part[0].isdigit() else NUMBERS.index(part[0]) if part[0] in NUMBERS else None
            if days is not None:
                return days, words[:i] + ["<when>"] + words[i + n:]
    return None, words


def ago(days: int) -> str:
    if days < 2:
        return ("today", "yesterday")[max(days, 0)]
    return f"{NUMBERS[days] if days < len(NUMBERS) else days} days ago"


# -- What is asked for ----------------------------------------------------------------------

def _each(starts: Sequence[str], ends: Sequence[str]) -> Tuple[str, ...]:
    return tuple(f"{a} {b}" for a in starts for b in ends)


# How somebody speaks of having said something. Asked for in many ways, so most lessons are put together from parts
_SAID = ("i told you", "i said", "you heard", "i mentioned", "i let you know", "you were told", "you learned", "somebody told you", "i have told you", "i have said", "you have heard", "we talked about it")
_DID_SAY = ("did i tell you", "did i say", "did you hear", "did you learn", "did i let you know", "have i told you", "have i said", "have you heard", "did somebody tell you", "were you told", "did we say", "did i ever tell you", "did i ever mention", "have i ever said", "did you ever hear")
_SAYING = ("me telling you", "me mention", "that you heard me say", "me tell you", "my saying", "hearing", "hearing from me", "being told", "learning", "my telling you", "having heard", "hearing me say")
_THAT = ("that {s}", "{s}", "that {s}")

# {s} is something that may have been said: "the pillow is wet", "the bell kicked the pillow"
LESSONS: Dict[str, Tuple[str, ...]] = {
    ABOUT: (
        *_each(("what did i tell you about", "what did i say about", "what do you remember about", "what do you know about", "what have you heard about",
                "what was i saying about", "what did you learn about", "do you remember anything about", "did i tell you anything about", "what have we said about",
                "which things did i tell you about", "what else did i say about", "what did you hear about", "what is it that you know about", "what came up about",
                "how much do you know about", "do you still know something about", "what was said about", "what were you told about", "do you know anything about"), ("{r} ?",)),
        *_each(("tell me", "say", "tell me again", "repeat", "please say again", "i want to hear", "i would like to know", "let me hear", "list", "go over", "i forgot", "help me remember"),
               _each(("what i said about", "what you know about", "what you remember about", "what i told you about", "everything about", "all i said about", "what you learned about",
                      "all you know about", "what was said about", "all that you heard about"), ("{r} .",))),
        "{r} , what did i say about it ?", "{r} , do you remember what i told you ?", "what about {r} , what did i tell you ?", "all i said about {r} , what is it ?",
        "everything i said about {r} , what is it ?", "what was it you heard about {r} ?", "has anybody told you about {r} ?", "about {r} , what do you know ?", "about {r} , what did i say ?",
    ),
    WHEN: (
        *_each(_each(("when", "since when", "how long ago", "on what day", "what day", "how many days ago", "at what time", "was it long ago that"), _DID_SAY), [f"{x} ?" for x in _THAT]),
        *_each(_each(("when was it that", "how long is it that", "which day was it that", "how long ago was it that", "do you know when", "do you remember when", "can you say when",
                      "what was the day that", "how long has it been since", "is it long that"), _SAID), [f"{x} ?" for x in _THAT]),
        *_each(_each(("tell me when", "say when", "i wonder when", "i want to know when", "tell me on what day", "tell me how long ago", "find out when"), _SAID), [f"{x} ." for x in _THAT]),
        *_each(("since when have you known", "how long have you known", "from what day on did you know", "since what day have you known", "how long do you know", "since when is it known to you"), [f"{x} ?" for x in _THAT]),
        "{s} , when did i say that ?", "{s} , when was that ?", "{s} , how long ago was it ?", "when did i call {r} {q} ?", "when did i say {r} was {q} ?", "which day was it when {s} ?",
        "on what day did i call {r} {q} ?", "how long ago did i call {r} {q} ?", "when was it that {s} ?", "how long ago was it that {s} ?", "since when is it that {s} ?",
    ),
    DID: (
        *_each(_DID_SAY, [f"{x} ?" for x in _THAT]), *_each(_each(("hey ,", "tell me ,", "and", "so"), _DID_SAY), ("that {s} ?",)),
        *_each(_each(("is it true that", "is it so that", "do you remember that", "do you recall that", "do you know if", "do you remember if", "could it be that", "was it that",
                      "do you think that", "are you sure that", "was there ever a day when", "was there a talk in which", "can it be that"), _SAID), [f"{x} ?" for x in _THAT]),
        *_each(_each(("tell me if", "say if", "i wonder if", "i want to know if", "i am not sure if"), _SAID), [f"{x} ." for x in _THAT]),
        *_each(_each(("do you remember", "do you recall", "do you still remember", "can you remember"), _SAYING), [f"{x} ?" for x in _THAT]),
        *_each(_SAID, ("that {s} , did i not ?", "that {s} , is that so ?", "that {s} , yes ?", "that {s} , no ?", "{s} , am i right ?")),
        "{s} , did i tell you that ?", "{s} , did i say so ?", "have you ever been told that {s} ?", "did anybody say that {s} ?", "was it me who said that {s} ?", "have i ever mentioned that {s} ?",
        "did i ever tell you that {s} ?", "did i already tell you that {s} ?", "did you know from me that {s} ?", "do you know from me that {s} ?",
    ),
    DAY: (
        *_each(("what was happening", "what did i say", "what did you hear", "what was going on", "what was new", "what did we talk about", "what was there to hear",
                "what do you remember from", "what do you still know of", "what did you learn", "what was said", "do you remember what happened",
                "can you say what happened", "what has happened", "what came up", "what else happened", "what was the news", "what did people do", "what do you know about", "what took place",
                "which things happened", "anything new from", "was there anything new"), ("<when> ?",)),
        *_each(("tell me what happened", "tell me what i said", "tell me what you heard", "say what happened", "tell me everything from", "repeat what i said",
                "say again what you were told", "say what was new", "help me remember", "i want to hear about", "i forgot what happened", "let us go over", "tell me the story of",
                "go over what i said", "say something about", "i would like to know what happened"), ("<when> .",)),
        "<when> , what happened ?", "<when> , what did i tell you ?", "what kind of day was <when> ?", "what did i talk about <when> ?", "what were you told <when> ?",
        "do you remember <when> ?", "how was <when> ?", "what about <when> ?",
    ),
    THEN: (
        "was {r} still {q} <when> ?", "is it true that {r} was {q} <when> ?", "<when> was {r} {q} ?", "and <when> , was {r} {q} ?", "was it {q} <when> ?",
        "so was {r} {q} <when> ?", "had {r} been {q} <when> ?", "was {r} already {q} <when> ?", "tell me if {r} was {q} <when> .", "do you know if {r} was {q} <when> ?",
        "can you say if {r} was {q} <when> ?", "i want to know if {r} was {q} <when> .", "and was {r} {q} <when> ?", "{r} , was it {q} <when> ?", "has {r} been {q} <when> ?",
        *_each(("do you remember that", "do you think", "do you still know if", "could it be that", "is it so that", "are you sure that", "can you remember if", "did i say that"),
               ("{r} was {q} <when> ?", "<when> {r} was {q} ?")),
        *_each(("back then ,", "<when> ,", "and", "then", "okay ,"), ("was {r} {q} <when> ?", "was {r} still {q} <when> ?", "was {r} already {q} <when> ?")),
        "say if {r} was {q} <when> .", "i wonder if {r} was {q} <when> .", "{r} was {q} <when> , is that so ?", "{r} was {q} <when> , was it not ?", "<when> , {r} was {q} , yes ?",
        "think of <when> , was {r} {q} ?", "tell me , was {r} {q} <when> ?", "was it so that {r} was {q} <when> ?", "what do you think , was {r} {q} <when> ?",
    ),
    # What sounds like it, but is not about what was said
    ELSE: (
        "{r} is {q} <when> .", "{r} was {q} <when> .", "<when> {r} was {q} .", "<when> {r} is {q} .", "is {r} {q} <when> ?", "do you know if {r} is {q} ?", "tell me if {r} is {q} .",
        "{s} <when> .", "<when> {s} .", "do you remember {r} ?", "tell me about {r} .", "what do you think about {r} ?", "tell me what {r} is like .", "say something about {r} .",
        "what is {r} like <when> ?", "do you know what {r} is like ?", "did you know that {s} ?", "i heard that {s} .", "i told you that {s} .", "do you think that {s} ?", "they say that {s} .",
        "i remember that {s} .", "remember that {s} .", "you know that {s} .", "let me tell you that {s} .", "how do you know that {s} ?", "why did you say that {s} ?", "is it so that {s} ?",
        *_each(("did you see that", "did you see if", "people say that", "people think that", "i believe", "i think", "somebody said that", "it seems that", "i hear that"),
               ("{s} ?", "{s} , am i right ?", "{s} , is it true ?", "{s} , what do you think ?")),
        *_each(("have you ever", "did you ever", "would you ever", "do you want to", "did you just", "are you going to"),
               ("seen {r} ?", "see {r} ?", "smell {r} ?", "hold {r} ?", "think that {s} ?", "had {r} ?", "ask if {s} ?")),
        *_each(("say if", "let me know if", "find out if", "look if", "do you see if", "can you feel if", "do you find that", "hello , is it so that"), ("{s} .", "{s} ?", "{r} is {q} ?")),
        "when is {r} {q} ?", "when does {r} get {q} ?", "what happens when {s} ?", "when {s} , what happens ?", "what happened to {r} ?", "tell me when {r} is {q} .", "was {r} {q} ?", "was it {q} ?",
        "who did that <when> ?", "who {past} {r} <when> ?", "what {past} {r} <when> ?", "what did {r} {plain} <when> ?", "do you remember who {past} {r} ?", "do you know what {r} {past} ?", "tell me who {past} {r} .",
        "can you tell me who {past} {r} <when> ?", "do you remember what {r} {past} <when> ?", "what is {q} means ?", "do you know what {q} means ?", "i told you what {q} means .",
    ),
}
# Some of these are kept for testing (`held_out_memory`)
_KEPT_BACK = ("when did i say that {s} ?", "how long ago did you hear that {s} ?", "have i told you that {s} ?")
LESSONS = {asks: tuple(w for w in ways if w not in _KEPT_BACK) for asks, ways in LESSONS.items()}


class _Roomy(Sorter):
    ROOMY = True


class Recaller:
    """Whether a sentence asks for what was said, and what about it."""

    LR = (0.10, 0.01)
    MISSED = 0.1        # how often a little word is practised as one that it never heard

    def __init__(self, seed: int = 0, use_cpp: bool = True):
        self.seed = seed
        self.asks = _Roomy(ASKS, seed + 31, n_cues=2048, use_cpp=use_cpp)
        self.heard: Set[str] = set()

    @staticmethod
    def _cues(shape: Sequence[str]) -> List[Hashable]:
        framed = ["<start>", *shape, "<end>"]
        return [*(("has", w) for w in shape), *(("pair", *x) for x in zip(framed, framed[1:])), *(("three", *x) for x in zip(framed, framed[1:], framed[2:]))]

    def learn(self, lessons: Sequence[Tuple[Sequence[str], str]]) -> None:
        """Sentences, with things, qualities, verbs and days already put as what they are, and what they ask for."""
        rng = np.random.default_rng(self.seed + 260_000)
        self.heard = {w for shape, _ in lessons for w in shape}
        order, batch = rng.permutation(len(lessons)), 8
        for k, lr in zip(range(0, len(order), batch), np.geomspace(*self.LR, len(order) // batch + 1)):
            some = [lessons[int(i)] for i in order[k:k + batch]]
            some = [([NEW if w.isalpha() and rng.random() < self.MISSED else w for w in shape], asks) for shape, asks in some]
            self.asks.practise([self._cues(shape) for shape, _ in some], [asks for _, asks in some], lr)

    def sort(self, shape: Sequence[str], possible: FrozenSet[str]) -> str:
        if possible == {ELSE}:
            return ELSE
        return self.asks.sort([self._cues([w if w in self.heard else NEW for w in shape])], [possible])[0][0] or ELSE


# -- Words -----------------------------------------------------------------------------------
# Words that say nothing about what a sentence is about
_SMALL = frozenset("""a an the this that these those it its i me my mine you your yours he him his she her hers we us our ours they them their
    is am are was were be been being do does did done have has had will would can could shall should may might must
    and or but if so not no yes of in on at to from for with by about as into over under up down out off than then there here
    who whom whose what which where when why how one ones some any every all both again still just now also too very ever never always
    thing things something anything nothing everything someone somebody object objects
    first second third last other next see saw look mind let tell told mean means say said know knew remember think like please okay well oh today yesterday ago day days""".split())
_ASKING = frozenset("who whom whose what which where when why how".split())
_THE = frozenset("the this that these those my your our his her their".split())
_SOME = frozenset("a an another some one two new every".split())
_SAID_BEFORE = frozenset("told said saying heard did remember learned mentioned still again".split())
_KNOWN_FOR = frozenset("know known aware tell say hear mention learn find found".split())
_ENDS = ("", "s", "es", "d", "ed", "ing", "n", "en", "e")


def _same_word(a: str, b: str) -> bool:
    """Whether they are the same but for how they end: "lives" and "live", "stopping" and "stopped"."""
    if a == b:
        return True
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    if n < 3:
        return False
    rest = lambda w: w[n + 1:] if len(w) > n and w[n] == w[n - 1] else w[n:]
    return rest(a) in _ENDS and rest(b) in _ENDS


class Recall(Conversation):
    """A conversation that is remembered. `diary` belongs to whoever has it (`Mind`), and so does what `Mind` calls states and stories."""

    recaller: Optional[Recaller] = None
    diary: Diary
    calls: List[str]
    switch: Any
    _STANDING = (*Conversation._STANDING, "_kept", "_known_here", "_since")
    MANY = 8            # sentences that it tells again at a time

    def start_over(self) -> None:
        super().start_over()
        self.diary.talk += 1
        self._kept = len(self.diary.told)                   # how much was told, to be able to take back the last utterance
        self._before_last = self._kept
        self._known_here: Set[str] = set()                  # things that this conversation has already settled which one is meant of
        self._since: Dict[str, Dict[str, Hearsay]] = {}     # what it knows about them only from earlier
        self._hearing: Tuple[str, ...] = ()
        self._day_meant: Optional[int] = None               # the day that was last asked about
        self._quietly = False                               # going over what it knows, which is not to be written down again

    def forget_told(self) -> None:
        self.diary.told.clear()
        self.start_over()

    # -- Writing it down ----------------------------------------------------------------------
    def _write(self, kind: str, about: Optional[str] = None, what: Sequence[str] = (), **more: Any) -> None:
        if self._quietly:
            return
        words = more.pop("words", self._hearing)
        new = Hearsay(self.diary.day, self.diary.talk, kind, tuple(words), about and self.name(about), tuple(what), **more)
        if new not in self.diary.told[self._before_last:]:         # a sentence may be gone through twice
            self.diary.told.append(new)
            self._kept = len(self.diary.told)

    def _as_before(self) -> None:
        """An utterance begins. If the last one was taken back, as after "in other words", so is what was written down of it."""
        del self.diary.told[self._kept:]
        self._before_last = self._kept = len(self.diary.told)

    def take_back(self) -> None:
        """What was said last was wrong: "no , the girl did"."""
        del self.diary.told[self._before_last:]
        self._kept = len(self.diary.told)

    def remember_said(self, words: Sequence[str]) -> None:
        """Something was told that this conversation did not get to hear."""
        self._as_before()
        self._write("said", words=words)

    def _note(self, thing: str, qualities: Sequence[Optional[str]], lacks: Sequence[Optional[str]] = ()) -> str:
        outside, self._quietly = self._quietly, True            # it notes the opposite of what a thing lacks as well
        try:
            reply = super()._note(thing, qualities, lacks)
        finally:
            self._quietly = outside
        has, lacks = ([q for q in some if q in _ATTR_TO_IDX] for some in (qualities, lacks))
        if reply != LOST and not outside:
            self._write("is", thing, has, lacks=tuple(lacks))
            for q in (*has, *lacks):
                for since in (q, self._opposite(q)):
                    self._since.get(thing, {}).pop(since, None)
        return reply

    def _remove(self, thing: str) -> str:
        reply = super()._remove(thing)
        if reply != LOST:
            # Whether "the girl dried the snow" takes the snow away is often misjudged; that alone is no reason to forget what is known of it
            if not any(t.kind == "event" for t in self.diary.told[self._before_last:]):
                self._write("gone", thing)
            self._known_here.add(thing)
            self._since.pop(thing, None)
        return reply

    def _is_it_so(self, claim: Any) -> str:
        """What "they say" is not remembered as a fact once it was asked whether that is true."""
        if claim is not None and self._hearing[-1:] == ("?",):
            told = self.diary.told
            told[:] = [t for t in told if not (t.talk == self.diary.talk and t.kind == "is" and t.about == self.name(claim.thing) and claim.quality in (*t.what, *t.lacks))]
            self._kept = len(told)
        return super()._is_it_so(claim)

    def _was_done(self, thing: str, deed: str, became: Sequence[str], by_me: bool = False) -> None:
        words = ("i", deed, "the", self.name(thing), ".")
        self._write("did", thing, (deed,), became=tuple(became), by_me=by_me, words=words if by_me else self._quotable(self._hearing, thing) or words)
        self._since.pop(thing, None)

    def _quotable(self, words: Sequence[str], *names: str) -> Tuple[str, ...]:
        """The sentence, unless it only says "it" and so can not be understood later."""
        return tuple(words) if all(self.name(n) in words for n in names) else ()

    # -- Which one is meant ---------------------------------------------------------------------
    def _means_known(self, words: Sequence[str], i: int) -> Optional[bool]:
        """Whether the thing at `i` is one that both know ("the pillow"), or a new one ("a pillow", "pillows")."""
        for w in reversed(words[max(0, i - 3):i]):
            if w in _THE or w in _SOME:
                return w in _THE
            if w in self._nouns:
                break
        return None

    def _bring_back(self, words: Sequence[str]) -> None:
        """Things that come up for the first time in this conversation: what was said of those that both know counts."""
        for i, w in enumerate(words):
            if w not in self._nouns or w in self._known_here:
                continue
            known = self._means_known(words, i) and w not in self.scene
            if known or words[-1] != "?":                 # "is a pillow soft ?" is about no pillow in particular
                self._known_here.add(w)
            if known:
                self._bring_to_mind(w)

    def _earlier(self, thing: str) -> List[Hearsay]:
        """What was said about it in other conversations, since it last left."""
        said = [t for t in self.diary.told if t.about == thing and t.talk != self.diary.talk and t.kind in ("is", "did", "gone")]
        last = max((i for i, t in enumerate(said) if t.kind == "gone"), default=-1)
        return said[last + 1:]

    def _bring_to_mind(self, thing: str) -> None:
        said = self._earlier(thing)
        if not said:
            return
        kept = {k: self.__dict__[k] for k in ("last", "claim", "told_last") if k in self.__dict__}
        self._quietly, since = True, {}
        try:
            for t in said:
                if t.kind == "is":
                    self._note(thing, t.what, t.lacks)
                else:
                    self._relive(thing, t.what[0])
                for q in (*t.what, *t.lacks, *t.became):
                    since[q] = since[self._opposite(q)] = t
        finally:
            self._quietly = False
            self.__dict__.update(kept)
        self._since[thing] = since

    def _relive(self, thing: str, deed: str) -> None:
        """Something was done to it, by which it changed."""

    # -- Answering ---------------------------------------------------------------------------------
    def _answer(self, question: _Question, words: Sequence[str], parts: Sequence[str]) -> str:
        reply = super()._answer(question, words, parts)
        t = self._since.get(self.last or "", {}).get(question.quality) if question.quality is not None else None
        return reply if t is None or reply == LOST else f"{reply} {self._source(t)}"

    def _source(self, t: Hearsay) -> str:
        when = ago(self.diary.day - t.day)
        if t.lacks and not t.what:
            return self._again([t])         # "it is not cold", from which it made more than was said
        return f"i did that {when} ." if t.by_me else f"you told me {when} ."

    def _again(self, told: Sequence[Hearsay]) -> str:
        """Say again what was said, in the same words, with when that was."""
        out, day = [], None
        for t in told:
            if t.by_me:
                out.append(f"{ago(self.diary.day - t.day)} " + " ".join(t.words))
                day = None
                continue
            words = " ".join(self._quotable(t.words, *([t.about] if t.about is not None and t.kind != "event" else [])) or self._in_short(t))
            out.append(words if day == t.day else f"{ago(self.diary.day - t.day)} you told me : {words}")
            day = t.day
        return " ".join(out)

    def _in_short(self, t: Hearsay) -> Tuple[str, ...]:
        if t.kind == "gone":
            return ("the", t.about, "is", "gone", ".")
        return ("the", t.about, "is", *([" and ".join(t.what)] if t.what else ["not", " or ".join(t.lacks)]), ".")

    def _with_day(self, words: Sequence[str], when: Optional[int] = None) -> List[str]:
        """ "And was it hot then ?" is about the day that was just spoken of."""
        when = self._day_meant if when is None else when
        if when is None or "then" not in words or words[-1] != "?" or time_in(words)[0] is not None:
            return list(words)
        return [x for w in words for x in (ago(when).split() if w == "then" else [w])]

    def _aside(self, words: Sequence[str]) -> int:
        """How many words at the start only lead up to what is said and could be taken for more: "by the way ,"."""
        if self.switch is None or "," not in words[:5]:
            return 0
        head = words[:words.index(",")]
        if time_in(head)[0] is not None:
            return 0
        means = any(w in _ASKING or w in self._nouns or self.listener.sort_of(w) not in (None, NEW) or self._is_unexplained(w) for w in head)     # "i made a zorp , it is hot"
        return len(head) + 1 if head and not means and self.switch.may_call_for(head) and len(words) > len(head) + 2 else 0

    def _kind_of_recall(self, words: Sequence[str]) -> str:
        """What it asks for of all that was ever said, or ELSE."""
        if self.recaller is None:
            return ELSE
        ear = self.listener
        when, marked = time_in(self._with_day(words))
        shape, things, qualities, deeds = [], [], [], 0
        for w in marked:
            if w in self._nouns or w in PERSONS:
                shape.append("<thing>")
                things.append(w)
            elif (m := ear.meaning(w)) in _ATTR_TO_IDX and ear.sort_of(w) == "quality":
                shape.append("<quality>")
                qualities.append(m)
            elif self._is_deed(w):
                shape.append("<does>")
                deeds += 1
            else:
                shape.append(w)
        some = bool(things) or "it" in words and self.last is not None
        said = some and bool(qualities) or bool(things) and bool(deeds)
        possible = {ELSE, *([ABOUT] if some else ()), *([WHEN, DID] if said else ()), *([DAY] if when is not None else ()),
                    *([THEN] if when and some and qualities else ())}
        kind = self.recaller.sort(shape, frozenset(possible))
        # A short confirmation tag can hide the dated assertion from the
        # recaller. Accept only a single state predicate, with no request,
        # reporting clause or competing subject.
        if (kind == ELSE and THEN in possible and words[-1] == "?" and "was" in shape
                and len(qualities) == len(things) == 1 and not deeds):
            clause = shape[:-1]
            if clause[-2] == "," and clause[-1] not in _ASKING:
                clause = clause[:-2]
            if set(clause) <= _THE | {"<thing>", "<quality>", "<when>", "was", "still", "already", "not", "or", ","}:
                return THEN
        if kind == ABOUT and things and self.name(things[0]) in self.scene and not _SAID_BEFORE & {*words} and not self._still_so(self.name(things[0])):
            return ELSE         # nobody said anything about it and it is right here, so "what do you know about the bell ?" asks what it is like
        if kind == WHEN and qualities and not (_SAID_BEFORE | _KNOWN_FOR) & {*words}:
            thing, about = self.name(things[0] if things else self.last), {qualities[0], self._opposite(qualities[0])}
            if not any(t.about == thing and about & {*t.what, *t.lacks, *t.became} for t in self.diary.told):
                return ELSE     # "since when is the bell loud ?", when nobody ever said so, asks whether it is
        return kind

    def _asks_about_then(self, words: Sequence[str]) -> bool:
        """A question about a past state can sound like a request to change it.

        Read the clauses separately, as in Conversation._reply. A day question
        can supply the date of a following question before either is answered.
        Do not change the last day mentioned just to test this interpretation.
        """
        if self.recaller is None or not words or words[-1] != "?":
            return False
        if "then" not in words and time_in(words)[0] is None:
            return False
        parts = self._sentences(words)
        if len(parts) == 1:
            return self._kind_of_recall(parts[0]) == THEN
        if len(parts) == 2 and "then" in parts[1] and self._kind_of_recall(parts[0]) == DAY:
            when, _ = time_in(parts[0])
            if when and time_in(parts[1])[0] is None:
                return self._kind_of_recall(self._with_day(parts[1], when)) == THEN
        return False

    def _asks_for_what_was_said(self, words: Sequence[str]) -> bool:
        return self._kind_of_recall(words) != ELSE or self._said_once(words) is not None

    def _asks_who_did(self, words: Sequence[str]) -> bool:
        """Whether it asks who did something, or whom it was done to, on whatever day."""
        last = self.last
        asks = self.events is not None and words[-1] == "?" and self._long_ago(words) is not None
        self.last = last
        return asks

    def _is_deed(self, word: str) -> bool:
        return self.events is not None and word not in self.events.familiar and word in self.events.goes_with

    def _remember(self, words: List[str]) -> Optional[str]:
        """An answer from what was said, if that is asked for."""
        kind = self._kind_of_recall(words)
        if kind == ELSE:
            return None
        words = self._with_day(words)
        when, _ = time_in(words)
        self._day_meant = when if when is not None else self._day_meant
        things = [self.name(w) for w in words if w in self._nouns or w in PERSONS] or ([self.name(self.last)] if self.last is not None else [])
        qualities = [m for w in words if self.listener.sort_of(w) == "quality" and (m := self.listener.meaning(w)) in _ATTR_TO_IDX]
        told = self.diary.told
        if kind == DAY:
            rest = list(self._as_said.values())
            if words in rest and any("then" in s for s in rest[rest.index(words) + 1:]):
                return ""                       # "what about yesterday ? was it hot then ?" is one question
            that = [t for t in told if self.diary.day - t.day == when]
            that.sort(key=lambda t: ("event", "did", "is", "gone", "said").index(t.kind))
            return self._again(that[:self.MANY]) if that else NOTHING_THEN.format(when=ago(when))
        if kind == ABOUT:
            fits = self._still_so(things[0], when)
            self.last = things[0] if things[0] in self._nouns else self.last
            return self._again(fits[-self.MANY:]) if fits else NOTHING_TOLD.format(n=things[0])
        if qualities:
            return self._about_quality(kind, things[0], qualities[0], when, "not" in words[:self._place_of(qualities[0], words)][-2:])
        fits = self._events_like(words, told)
        fits = [t for t in fits if {*things} <= {t.about, *t.what}]
        if not fits:
            return NEVER_TOLD if kind == WHEN else f"no , {NEVER_TOLD}"
        return self._again(fits[-1:]) if kind == WHEN else f"yes , {self._again(fits[-1:])}"

    def _still_so(self, thing: Optional[str] = None, when: Optional[int] = None) -> List[Hearsay]:
        """What was said, about one thing or about anything, but for what has been said differently since."""
        told = [t for t in self.diary.told if thing is None or thing in (t.about, *(t.what if t.kind == "event" else ())) or t.kind == "said" and thing in t.words]
        # A later change cannot undo what we heard on a specified day.
        if when is not None:
            told = [t for t in told if self.diary.day - t.day == when]
        return [t for i, t in enumerate(told) if not self._outdated(t, [s for s in told[i + 1:] if s.about == t.about])]

    def all_told(self, thing: Optional[str] = None) -> Optional[str]:
        """The last things that it was told, on whatever day that was."""
        fits = self._still_so(thing)
        return self._again(fits[-self.MANY:]) if fits else None

    def _outdated(self, t: Hearsay, later: Sequence[Hearsay]) -> bool:
        """Whether all that it says has been said differently, or again, since."""
        if t.kind not in ("is", "did"):
            return False
        says = {*t.what, *t.lacks, *t.became} & {*_ATTR_TO_IDX}
        since = {x for s in later if s.kind in ("is", "did") for q in (*s.what, *s.lacks, *s.became) if q in _ATTR_TO_IDX for x in (q, self._opposite(q))}
        return any(s.kind == "gone" for s in later) or bool(says) and says <= since

    def _place_of(self, quality: str, words: Sequence[str]) -> int:
        return next(i for i, w in enumerate(words) if self.listener.meaning(w) == quality)

    def _about_quality(self, kind: str, thing: str, quality: str, when: Optional[int], no: bool) -> Optional[str]:
        opposite = self._opposite(quality)

        def relevant(t: Hearsay) -> bool:
            return t.kind in ("is", "did") and not {quality, opposite}.isdisjoint((*t.what, *t.lacks, *t.became))

        touching = [t for t in self.diary.told if t.about == thing and relevant(t)]
        is_so = lambda t: quality in (*t.what, *t.became) or opposite is not None and opposite in t.lacks
        so = (lambda t: not is_so(t)) if no else is_so
        self.last = thing if thing in self._nouns else self.last
        if kind == THEN:
            if not touching:
                return None                          # nothing was ever said, so it goes by what such things are like
            for t in reversed(self.diary.told):
                if t.about != thing or self.diary.day - t.day < when:
                    continue
                if t.kind == "gone":
                    break
                if relevant(t):
                    return f"{'yes' if so(t) else 'no'} , {self._again([t])}"
            return NOBODY_KNOWS
        fits = [t for t in touching if so(t) and (when is None or self.diary.day - t.day == when)]
        if not fits:
            return NEVER_TOLD if kind == WHEN else f"no , {NEVER_TOLD}"
        return self._again(fits[-1:]) if kind == WHEN else f"yes , {self._again(fits[-1:])}"

    # -- Who did what, on other days ------------------------------------------------------------------
    def _events_like(self, words: Sequence[str], told: Sequence[Hearsay]) -> List[Hearsay]:
        """Events in which the same is done as in the sentence."""
        ear = self.events
        if ear is None:
            return []
        goes = ear.goes_with
        asked = {w: {w, *goes.get(w, ()), *(y for x in goes.get(w, ()) for y in goes.get(x, ()))} for w in ear.content(words)}     # "drink", "drinking", "drank"
        return [t for t in told if t.kind == "event" and any(b in forms or _same_word(a, b) for a, forms in asked.items() for b in ear.content(t.words))]

    def _about_events(self, words: List[str], more: bool) -> Optional[Tuple[str, str]]:
        before = self.happened
        reply = super()._about_events(words, more)
        if self.happened is not before and self.happened:
            told = self.happened[-1]
            self._write("event", told.doer, (told.done_to,), words=told.words)
            return reply
        if reply is not None and self.happened and self.events.reminds(words, self.happened):
            return reply
        old = self._long_ago(self._as_said.get(tuple(words), words))
        return old if old is not None else reply

    def _long_ago(self, words: Sequence[str]) -> Optional[Tuple[str, str]]:
        """Who did it, or whom it was done to, if that is asked and was told in another conversation, or long before in this one."""
        if not {"who", "whom", "what", "which"} & {*words}:       # "is the flower dry ?" does not ask who dried it
            return None
        when, marked = time_in(words)
        words = [w for w in marked if w != "<when>"]
        named = [w for w in words if w in self._nouns or w in PERSONS]
        could = [t for t in self._events_like(words, self.diary.told) if {*named} <= {t.about, *t.what} and (when is None or self.diary.day - t.day == when)]
        verbs = [w for w in words if self._is_deed(w) and self.listener.sort_of(w) != "act"]     # "what happens if you touch it ?" is about how it feels
        if not could and not verbs and "who" not in words or not could and any(self.listener.sort_of(w) == "quality" for w in words):
            return None
        wants = self.events.wants_what(words, [Told(t.words, t.about, t.what[0]) for t in could])
        if wants in (OTHER, "event"):
            return None
        for t in reversed(could):
            one, given = (t.about, t.what[0]) if wants == "asks doer" else (t.what[0], t.about)
            if not named or given in named:
                self.last = one if one in self._nouns else self.last
                return f"{REPLIES['name'].format(n=one)} {self._source(t)}", wants
        if not verbs and "who" not in words:
            return None
        # It may have heard of it without understanding who did what, as of a dog when it has never heard of dogs
        return self._said_somehow(words, but="event") or NOBODY_KNOWS, wants

    # -- Anything else that was said ---------------------------------------------------------------------
    def _of_use(self, word: str) -> bool:
        """Whether some skill can do something with the word."""
        return not word.isalnum() or word in _SMALL or word in PERSONS or self._speaks_to_it(word)

    def _speaks_to_it(self, word: str) -> bool:
        """Whether it is a thing, a quality or the like, so that a sentence with it is probably about what is here."""
        return word in self._nouns or word not in _SMALL and self.listener.sort_of(word) not in (None, NEW)

    def _said_once(self, words: Sequence[str]) -> Optional[str]:
        """An old sentence with all the words in it that make this question unlike any that a skill could answer."""
        asked = [w for w in words if not self._of_use(w)]
        if words[-1] != "?" or any(self._speaks_to_it(w) for w in words) or all(self._is_deed(w) for w in asked) or self._calls_for(words) != TALK:
            return None
        fits = [t for t in self.diary.told if t.kind == "said" and all(any(_same_word(w, x) for x in t.words) for w in asked)]
        return self._again(fits[-1:]) if fits else None

    def _said_somehow(self, words: Sequence[str], but: str = "") -> Optional[str]:
        """For a question that it can do nothing with: whatever was said with the same words in it."""
        asked = [w for w in words if w.isalnum() and w not in _SMALL]
        if all(w not in self._nouns and self._speaks_to_it(w) for w in asked):
            return None                 # "is it hot ?" does not say what it is about
        fits = [t for t in self.diary.told if t.kind != but and all(any(_same_word(w, x) for x in t.words) for w in asked)]
        return self._again(fits[-1:]) if fits else None

    def _hears_said(self, words: Sequence[str]) -> None:
        """What is to be written down from now on was said in these words, and what it knows of the things in them counts."""
        self._hearing = tuple(words)
        self._bring_back(self._hearing)

    def _take_in(self, words: List[str]) -> Tuple[str, str]:
        """First of all, a sentence may ask for something that was said; and if it tells something, that is kept."""
        said = self._as_said.get(tuple(words), words)
        aside = self._aside(words)
        self._hearing, words = tuple(said[aside:]), words[aside:]
        if self.puzzle is None:
            reply = self._remember(list(self._hearing))
            if reply is None:
                reply = self._said_once(self._hearing)
            if reply is not None:
                self.calls.append(RECALL)
                return reply, RECALL
        self._bring_back(self._hearing)
        before, words_said = len(self.diary.told), self._hearing
        reply = super()._take_in(words)
        if reply[0] == LOST and words[-1] == "?" and (old := self._said_somehow(words_said)) is not None:
            return old, RECALL
        # Nothing was made of it, or perhaps the wrong thing; that is kept in the words it was said in
        if len(self.diary.told) <= before and self.calls[-1:] == [TALK]:
            self._keep_as_said(words_said, reply[0])
        return reply

    def _keep_as_said(self, words: Sequence[str], reply: str) -> None:
        strange = [w for w in words if not self._of_use(w)]
        useful = any(self._speaks_to_it(w) for w in words)
        if strange and words[-1] != "?" and (reply == LOST or not useful or any(w not in self.listener.little for w in strange)):
            self._write("said", words=words)


def learn_to_recall(mind: Recall, seed: int = 0, n: int = 6000) -> Recaller:
    """Learn which sentences ask for what was said, from such sentences and from all others that a brain hears."""
    rng = np.random.default_rng(seed + 261_000)
    pick = lambda some: some[int(rng.integers(len(some)))]

    def shape(words: Sequence[str]) -> List[str]:
        return ["<thing>" if w in CORE_CONCEPTS or w in PERSONS else "<quality>" if w in _ATTR_TO_IDX else "<does>" if mind._is_deed(w) else w for w in time_in(words)[1]]

    from neurogenesis.mind.lessons import LESSONS as SKILLS, build

    lessons: List[Tuple[List[str], str]] = []
    for asks, ways in LESSONS.items():
        for i in rng.permutation(np.arange(max(n // 10, 2 * len(ways)))[:max(n // 5, len(ways))]):
            r = "it" if rng.random() < 0.2 else f"the {pick(CORE_CONCEPTS)}"
            f = forms(str(pick(list(DOABLE))))
            says = f"{r} {pick(('is', 'is', 'was', 'got'))} {pick(('', '', 'not '))}{pick(ATTRIBUTE_WORDS)}" if rng.random() < 0.6 else \
                pick(("{a} {past} {r}", "{r} was {done} by {a}")).format(a=f"the {pick(PERSONS)}", r=f"the {pick(CORE_CONCEPTS)}", **f)
            lessons.append((shape(ways[i % len(ways)].format(r=r, q=pick(ATTRIBUTE_WORDS), **{**f, "s": says}).split()), asks))
    lessons += [(shape(x.words), ELSE) for x in build_lessons(n, seed + 262_000)]
    lessons += [(shape(w), ELSE) for x in build_event_lessons(n // 12, seed + 263_000) for w in (x.told, x.asked)]
    slots = {"n": CORE_CONCEPTS, "q": ATTRIBUTE_WORDS, "e": ("heat", "cool", "soak", "drop"), "c": ("hotter", "heavier", "softer", "louder")}
    lessons += [(shape(words), ELSE) for call in SKILLS for words in build(call, n // 20, slots, rng)]
    mind.recaller = Recaller(seed, use_cpp=mind.model.backend == "cpp")
    mind.recaller.learn(lessons)
    return mind.recaller
