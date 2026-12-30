"""
Two ways to listen, and what to do when they disagree.

A brain with every skill first hears a sentence the way it was taught (`Switchboard` for the skill, `Listener` for
the rest). With a `Gist` it hears it a second time, loosely, and looks at how things are: nobody asks why a cold thing is hot.
If both take it for the same, that is that. If not, the one is believed that has more often been right when it was as
much surer than the other, about the same two guesses, as now (`Trust`). If
neither has been right often enough, the brain does nothing yet and asks: "do you want me to cool the pillow ?". A "yes" or "no"
settles it, and teaches the loose way of listening these words.

Written by hand: that one asks why something is so and how to make it what it is not, when it asks, how each guess is put into words, which words mean yes and no, and which skill serves
which reading. Learned: what sentences mean to each way of listening, and how far each can be trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.conversation import LOST, NEW, Conversation, Reply
from neurogenesis.conversation.events import EVENT, OTHER
from neurogenesis.conversation.lessons import ADD, CONFIRM, DEFINE, DESCRIBE, IDENTIFY, KINDS, REMOVE, SAME, TELL
from neurogenesis.language.childes import said_to_children
from neurogenesis.language.instructions import NOTHING, TAKE
from neurogenesis.mind.gist import Gist, Heard, Hunch, by_the_order_of_words, level, weigh, words_of
from neurogenesis.mind.lessons import COMPARE, HAPPEN, HOW, MAKE, TALK, WHY, WISH
from neurogenesis.transformer.reasoning import certainty
from neurogenesis.world.home_world import split_wishes
from neurogenesis.world.sensory_world import CORE_CONCEPTS

if TYPE_CHECKING:
    from neurogenesis.mind.mind import Mind

OKAY = "okay ."
YES = frozenset({"yes", "yeah", "yep", "sure", "right", "exactly", "okay", "please"})
NO = frozenset({"no", "nope", "not", "nah"})
STOPS = frozenset(".?!;")
HARMLESS = frozenset({ADD, SAME, TAKE, NOTHING})      # nothing comes of these but a word about the thing
JUST_TELLS = frozenset({DESCRIBE, CONFIRM, IDENTIFY})     # answering these wrongly costs no more than asking back
LISTENING = 1400     # lessons for each kind of sentence
TRIES = 20           # to find two things that suit a sentence
LATER = 0.25         # share of the wordings that it first has to do without, to see how it copes with new ones
SHORT = 4            # words an answer to a question of its own may have


@dataclass
class Guess:
    """What it asked about: the words it did not understand, and what they may have wanted, the likeliest first."""
    words: List[str]
    left: List[str]


class Readings:
    """The part of a `Mind` that settles what an utterance is taken for."""

    # How often a way of listening must have been right in such cases to be believed without asking. Going on as it always
    # did takes less than going against what it was taught
    SURE_AS_TAUGHT, SURE_OF_WORDS = 0.3, 0.5
    FAR_AHEAD = 1.5          # by so much surer that it was only talked to, it does not go and fetch something
    GUESSES = 3              # to ask about at most, before it gives up
    gist: Optional[Gist] = None
    guess: Optional[Guess] = None

    def listen_with(self: "Mind", gist: Gist) -> None:
        """
        Listen loosely as well. People then also say long things to it, for which the older circuits need `ROOMY`:
        without it more than 40 cues can make a kind win that is not even possible.
        """
        self.gist = gist
        for circuit in (self.listener.wants, *((self.switch.calls,) if self.switch is not None else ())):
            circuit.ROOMY = True

    # -- What each way of listening makes of it -----------------------------------------
    def _deeds(self: "Mind") -> FrozenSet[str]:
        return frozenset() if self.model.consequences is None else frozenset(self.model.consequences.words)

    def _group(self: "Mind", wants: str) -> str:
        return HAPPEN if wants in self._deeds() else TALK if wants in KINDS else wants

    def _first_reading(self: "Mind", words: Sequence[str]) -> Tuple[Hunch, float]:
        """The way it was taught, and how much of the sentence is familiar to it."""
        call = self._calls_for(words, wish=self.actor is not None and self.wishes is not None)
        by_order, familiar = by_the_order_of_words(self.listener, words)
        if call == TALK:
            return by_order, familiar
        calls = self.switch.calls
        hunch = weigh(calls, self.switch._cues(words, self._in_view(words)), frozenset(calls.kinds), TALK)
        wants = next(w for w in words if w in self._deeds()) if call == HAPPEN else call
        return Hunch(wants, hunch.lead, by_order.wants if hunch.instead == TALK else hunch.instead), familiar

    def _second_reading(self: "Mind", words: Sequence[str]) -> Hunch:
        """The loose way."""
        sorts = self.listener.sorts_of(words)
        possible = {*self.listener._may_want(sorts, False, words[-1] == "?", "it" in words), NOTHING, TAKE, WISH, *self._deeds()}
        if self.model.consequences is not None and self.model.consequences.events:      # also what needs a place for it
            possible |= {WHY, *((HOW, MAKE) if {"quality", NEW} & {*sorts} else ())}
            so = self._is_so(words)
            possible -= {HOW} if so else set() if so is None else {WHY}
        hunch = self.gist.hunch(words, frozenset(possible), self._around(words))
        return Hunch(self._as_things_are(hunch.wants, words), hunch.lead, self._as_things_are(hunch.instead, words))

    def _is_so(self: "Mind", words: Sequence[str]) -> Optional[bool]:
        """Whether the thing it speaks of is, as far as it knows, as the sentence says; None if it says nothing like that."""
        quality, thing = next(iter(self._qualities(words)), None), self._thing_in(words)
        state = None if quality is None or thing is None or self.name(thing) not in self._nouns else self._now(thing)
        return None if state is None else self._fit(thing, quality)(state) > 0

    def _around(self: "Mind", words: Sequence[str]) -> Optional[bool]:
        """Whether the thing it speaks of, or something as it says, is there."""
        if self._names_something(words):
            return self._thing_in(words) in self.scene
        qualities = self._qualities(words)
        if not qualities:
            return None
        return any(all(certainty(slot.sensory_profile, q) > 0 for q in qualities) for slot in self._in_mind(self.scene))

    def _both_readings(self: "Mind", words: Sequence[str]) -> Tuple[Hunch, Hunch, Tuple[str, ...]]:
        """What each way takes it for, and what sort of case this is (see `Trust`)."""
        (first, familiar), second = self._first_reading(words), self._second_reading(words)
        def sort(wants: str) -> str:
            return "do" if wants in self._deeds() else wants

        def group(wants: str) -> str:
            return TALK if wants in KINDS else sort(wants)
        case = (
            level(first.lead - second.lead, (-1, -0.3, 0, 0.3, 1, 2)), group(second.wants), group(first.wants),
            sort(first.wants), sort(second.wants), level(familiar, (0.4, 0.6, 0.8)),
        )
        return first, second, case

    def _as_things_are(self: "Mind", wants: str, words: Sequence[str]) -> str:
        """
        Somebody who wants a thing that is not here wants it fetched; one that is here they have already.
        If they want "something red" and that is here, they want to be told which one it is.
        """
        if wants in (TAKE, WISH) and self._names_something(words):
            return NOTHING if self._thing_in(words) in self.scene else WISH
        if wants in (TAKE, WISH) and self._qualities(words):
            return IDENTIFY if self._around(words) else WISH
        return wants

    def _same(self: "Mind", a: str, b: str) -> bool:
        return a == b or a in HARMLESS and b in HARMLESS

    # -- One utterance --------------------------------------------------------------------
    def _settle(self: "Mind", words: Sequence[str]) -> Optional[Reply]:
        """Answer in the loose way or ask back; None to go on as taught."""
        words = self.listener.plain(words)
        if self.guess is not None:
            answer = self._hear_whether(words)
            if answer is not None:
                return answer
        # Recall strips short asides when it hears a fact. Give the two
        # readings the same clause here, before an aside can trigger an
        # unrelated request for clarification and lose the fact entirely.
        if self.gist is not None and self.puzzle is None and words[-1:] == ["."] and not set(words[:-1]) & STOPS:
            aside = self._aside(words)
            if aside and self._first_reading(words[aside:])[0].wants == TELL:
                words = words[aside:]
        chosen = self._choose(words)
        if chosen is None:
            return None
        wants, *guesses = chosen
        if guesses:
            asked = self._ask_whether(words, guesses)
            if asked is not None:
                return asked
        return None if wants is None else self._take_for(wants, words)

    def _choose(self: "Mind", words: Sequence[str]) -> Optional[Tuple[Optional[str], ...]]:
        """
        What to take it for, then what to ask about first if it is not sure enough of that; None instead of
        the former, or of all, means what it was taught. Changes nothing.
        """
        if self.gist is None or self.puzzle is not None or self.unknown or self.newcomer is not None or not any(w.isalnum() for w in words):
            return None
        if self._is_about_events(words) or self._asks_for_what_was_said(words) or self._asks_who_did(words):
            return None
        first, second, case = self._both_readings(words)
        taught, loose = first.wants, second.wants
        if self._same(taught, loose) and taught == WISH and any(w in STOPS for w in words[:-1]):
            return (WISH,)       # "have you seen the bread ? i need it ." is one wish
        if self._same(taught, loose) or self._is_plain(taught, loose, words):
            return None
        if loose == WISH and taught in KINDS and first.lead - second.lead >= self.FAR_AHEAD:
            return None          # "please welcome a bell ."
        trust, loose_trust = self.gist.trust.of(case)
        order = [taught, loose] if trust >= loose_trust else [loose, taught]
        wants = None if order[0] == taught else loose
        sure = trust >= self.SURE_AS_TAUGHT if order[0] == taught else loose_trust >= self.SURE_OF_WORDS
        if not sure and (order[0] not in JUST_TELLS or WISH in order):
            return (wants, *order, second.instead, first.instead)
        return (wants,)

    def _is_about_events(self: "Mind", words: Sequence[str]) -> bool:
        """Whether it says or asks who did what to whom, which another skill understands."""
        if self.events is None:
            return False
        wants = self.events.wants_what(words, self.happened)
        return wants == EVENT or wants != OTHER and (not self._names_something(words) or self.events.reminds(words, self.happened))

    def _is_plain(self: "Mind", taught: str, loose: str, words: Sequence[str]) -> bool:
        """
        Whether the taught way needs no second opinion: it compares two things, explains a word, says what it is like to
        touch or taste a thing, or asks about a word that it never heard, which it then looks up or asks for. Not if the
        loose way hears that something is to be done: "run it under the tap" is no touch. A question whether a thing is so
        that is not here, and that it was only told of, today or on another day, asks for what was told: there is nothing
        to fetch or explain.
        """
        sorts = self.listener.sorts_of(words)
        if taught in (COMPARE, DEFINE) or loose in self._deeds():
            return taught in (COMPARE, DEFINE)
        if taught == CONFIRM and "quality" in sorts and ("thing" in sorts or self._names_something(words)):
            thing = self._thing_in(words)
            if thing is not None and thing not in self.scene and (thing in self.changed or self._earlier(thing)):
                return True
        return taught == DESCRIBE and "act" in sorts or taught in (CONFIRM, IDENTIFY) and NEW in sorts and "quality" not in sorts

    def _names_something(self: "Mind", words: Sequence[str]) -> bool:
        return any(w in self._nouns for w in words)

    def _thing_in(self: "Mind", words: Sequence[str]) -> Optional[str]:
        """What it is about: rather something that is here than something it only knows ("put the pillow in the water")."""
        named = [w for w in words if w in self._nouns]
        return next((w for w in named if w in self.scene), named[0] if named else self.last)

    @staticmethod
    def _in_one(words: Sequence[str]) -> List[str]:
        """ "one of them is loud . which ?" is one question."""
        inside = [w for w in words if w not in STOPS]
        return [*inside, words[-1] if words[-1] in STOPS else "."]

    def _take_for(self: "Mind", wants: str, words: Sequence[str]) -> Optional[Reply]:
        """Do what is wanted; None if there is nothing it could do about it."""
        thing, one = self._thing_in(words), self._in_one(words)
        reply: Optional[str] = None
        self._hears_said(words)
        wants = self._as_things_are(wants, words)
        if wants == WISH:
            if self.wishes is not None and self.actor is not None:
                goal = self.wishes.understand(" ".join(one), surely=True)
                reply = None if goal is None else self._fetch(goal)
        if wants in self._deeds():
            reply = None if thing is None else self._happen([wants, "the", thing, "."] if thing in self._nouns else [wants, "it", "."])
        elif wants in (HOW, WHY, MAKE):
            reply = {HOW: self._how, WHY: self._why, MAKE: self._make}[wants](one)
        elif wants in HARMLESS and wants != ADD:
            self.calls = [TALK]
            here = thing in self.scene and self._names_something(words)
            if not here and words[-1] == "?":
                return None                 # "okay ." answers no question
            self.last = thing if here else self.last
            return Reply(self._speak("see", thing) if here else OKAY, ADD, self.last, self._ties)
        elif wants in KINDS:
            self.listener.wanted, self.calls = wants, [TALK]
            try:
                reply, wants = Conversation._respond(self, one)
            finally:
                self.listener.wanted = None
            if reply == LOST:
                return None
            return Reply(reply, wants, self.last, self._ties)
        if reply is None:
            return None
        self.calls = [self._group(wants)]
        return Reply(reply, self._group(wants), self.last, self._ties)

    # -- Asking ---------------------------------------------------------------------------
    def _in_question(self: "Mind", wants: str, words: Sequence[str]) -> Optional[str]:
        """The guess as a question, or None if it is not worth one."""
        thing = self._thing_in(words)
        name = None if thing is None else self.name(thing)
        quality = next(iter(self._qualities(words)), None)
        if wants == WISH and not (self._names_something(words) and thing in self.scene):
            return f"do you want me to get the {name} ?" if self._names_something(words) else None if quality is None else f"do you want me to get something {quality} ?"
        if wants == IDENTIFY and quality is not None:
            return f"do you want to know which one is {quality} ?"
        if name is None or name not in self._nouns:
            return None
        if wants in self._deeds():
            return f"do you want me to {wants} the {name} ?"
        about = {DESCRIBE: "do you want to know what the {n} is like ?", REMOVE: "is the {n} gone ?", ADD: "is there {a} {n} here ?"}
        if quality is not None:
            about.update({
                HOW: "do you want to know how to make the {n} {q} ?", WHY: "do you want to know why the {n} is {q} ?", MAKE: "do you want me to make the {n} {q} ?",
                CONFIRM: "do you want to know if the {n} is {q} ?", TELL: "do you mean that the {n} is {q} now ?"})
        return about[wants].format(n=name, q=quality, a="an" if name[0] in "aeiou" else "a") if wants in about else None

    def _ask_whether(self: "Mind", words: Sequence[str], order: Sequence[str]) -> Optional[Reply]:
        order = [w for w in dict.fromkeys(order) if self._in_question(w, words) is not None][:self.GUESSES]
        if not order:
            return None
        self.guess, self.calls = Guess(list(words), order), [TALK]
        return Reply(self._in_question(order[0], words), SAME, self.last, self._ties)

    @staticmethod
    def _answers(words: Sequence[str]) -> bool:
        """Whether this can be no more than a yes or no."""
        said = [w for w in words if w.isalnum()]
        return 0 < len(said) <= SHORT and said[0] in YES | NO

    def _hear_whether(self: "Mind", words: Sequence[str]) -> Optional[Reply]:
        """The answer to a question of its own; None if this is none."""
        guess, self.guess = self.guess, None
        if not self._answers(words):
            return None
        said = [w for w in words if w.isalnum()]
        wants, *left = guess.left
        if said[0] in YES:
            self.gist.be_told(wants, guess.words, self._around(guess.words))
            return self._take_for(wants, guess.words) or Reply(LOST, SAME, self.last, self._ties)
        if not left:
            return Reply(LOST, SAME, self.last, self._ties)
        self.guess = Guess(guess.words, left)
        return Reply(self._in_question(left[0], guess.words), SAME, self.last, self._ties)


# -- Learning -----------------------------------------------------------------------------

def _garbled(gist: Gist, words: Sequence[str], other: Sequence[str], keep: FrozenSet[str]) -> List[str]:
    """The same with some little words left out, others put in, and others in place of them, as when people talk as they please."""
    out: List[str] = []
    for w in words:
        chance = gist.rng.random() if w.isalnum() and w not in keep and gist.ear.sort_of(w) is None else 1.0
        if chance > 0.15:
            out.append(w)
        if 0.15 < chance < 0.40:
            out[-1:] = [w, other[int(gist.rng.integers(len(other)))]] if chance < 0.25 else [other[int(gist.rng.integers(len(other)))]]
    return out


def learn_gist(mind: "Mind", seed: int, n: int = LISTENING, n_overheard: int = 5000, n_tried: int = 2500,
               *, gist_type: type[Gist] = Gist) -> None:
    """
    Learn to listen loosely, first without some of the wordings. When it meets those for the first time, it finds out how
    far each way of listening can be trusted with something new; only then does it learn them too. Comes after everything
    else, since it learns from what the older circuits make of real talk.
    """
    ear, rng, deeds = mind.listener, np.random.default_rng(seed + 251_000), sorted(mind._deeds())
    ways = (HOW, WHY, MAKE) if deeds else ()
    gist = gist_type(ear, mind.words, (*KINDS, *deeds, *ways, WISH, NOTHING, TAKE), seed)
    talk, about = [], []
    lines = said_to_children()
    for i in rng.permutation(len(lines)):
        words = words_of(lines[int(i)])
        if not 2 <= len(words) <= 14:
            continue
        sorts = {ear.sort_of(w) for w in words}
        if "quality" in sorts:
            about.append(words)
        elif "thing" not in sorts and not {*deeds} & {*words}:
            talk.append(words)
        if len(about) >= n_overheard and len(talk) >= n_overheard:
            break
    goals = split_wishes(seed)[0] if mind.wishes is not None else []
    lessons = gist.lessons(goals, n, deeds, talk)
    wordings = sorted({gist.wording(words, deeds) for _, words in lessons})
    later = {w for w in wordings if rng.random() < LATER}
    known, new = [], []
    for lesson in [*lessons, *gist.overhear(about)]:
        (new if gist.wording(lesson[1], deeds) in later else known).append(lesson)
    gist.learn(known)
    mind.listen_with(gist)
    _try(mind, gist, new, n_tried, rng, [w for words in talk for w in words if w.isalnum()])
    again = rng.permutation(len(known))[:2 * len(new)]
    gist.learn([*new, *(known[int(i)] for i in again)], (0.04, gist.LR[1]))


def _try(mind: "Mind", gist: Gist, tried: Sequence[Heard], n: int, rng: np.random.Generator, other: Sequence[str]) -> None:
    """How often each way of listening is right about wordings it has not met yet, where the two disagree."""
    keep, chance = frozenset({*mind._deeds(), "it"}), np.random.default_rng(gist.seed + 252_000)
    for i in rng.integers(len(tried), size=n):
        wants, words = tried[int(i)]
        words = gist.ear.plain(words if rng.random() < 0.4 else _garbled(gist, words, other, keep))
        if not any(w.isalnum() for w in words):
            continue
        wants, around = gist.imagined(wants, words)
        mind.start_over()
        for _ in range(TRIES):      # until things are as imagined
            mind.scene = [str(x) for x in rng.choice(CORE_CONCEPTS, 2, replace=False)]
            if around and mind._names_something(words):
                mind.scene[int(rng.integers(2))] = mind._thing_in(words)
            if around is None or mind._around(words) == around:
                break
        mind.last = mind.scene[-1]
        wants = mind._as_things_are(wants, words)
        # Mostly things are as somebody would say it of them: one asks why something is so, and wants it to be what it is not
        so = mind._is_so(words) if wants in (WHY, HOW, MAKE, TELL) and chance.random() > gist.ODD else None
        if so is not None and so != (wants == WHY):
            quality = mind._qualities(words)[0]
            mind.changed[mind._thing_in(words)] = [quality if wants == WHY else mind._opposite(quality) or quality]
        first, second, case = mind._both_readings(words)
        if not mind._same(first.wants, second.wants) and not mind._is_plain(first.wants, second.wants, words):
            gist.trust.note(case, mind._same(first.wants, wants), mind._same(second.wants, wants))
    mind.start_over()
