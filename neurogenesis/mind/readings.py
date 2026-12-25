"""
Two ways to listen, and what to do when they disagree.

A brain with every skill first hears a sentence the way it was taught (`Switchboard` for the skill, `Listener` for
the rest). With a `Gist` it hears it a second time, loosely. If both take it for the same, that is that. If not, the one is
believed that has more often been right when it was as sure, and the sentence as familiar, as now (`Trust`). If
neither has been right often enough, the brain does nothing yet and asks: "do you want me to cool the pillow ?". A "yes" or "no"
settles it, and teaches the loose way of listening these words.

Written by hand: when it asks, how each guess is put into words, which words mean yes and no, and which skill serves
which reading. Learned: what sentences mean to each way of listening, and how far each can be trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.conversation import LOST, NEW, Conversation, Reply
from neurogenesis.conversation.events import OTHER
from neurogenesis.conversation.lessons import ADD, CONFIRM, DESCRIBE, IDENTIFY, KINDS, REMOVE, SAME, TELL
from neurogenesis.language.childes import said_to_children
from neurogenesis.language.instructions import NOTHING, TAKE
from neurogenesis.mind.gist import Gist, Heard, by_the_order_of_words, level, weigh, words_of
from neurogenesis.mind.lessons import COMPARE, HAPPEN, HOW, MAKE, TALK, WHY, WISH
from neurogenesis.world.home_world import split_wishes
from neurogenesis.world.sensory_world import CORE_CONCEPTS

if TYPE_CHECKING:
    from neurogenesis.mind.mind import Mind

OKAY = "okay ."
YES = frozenset({"yes", "yeah", "yep", "sure", "right", "exactly", "okay", "please"})
NO = frozenset({"no", "nope", "not", "nah"})
STOPS = frozenset(".?!;")
HARMLESS = frozenset({ADD, SAME, TAKE, NOTHING})      # nothing comes of these but a word about the thing
TRIED = (DESCRIBE, CONFIRM, IDENTIFY, ADD, REMOVE, TELL, NOTHING, TAKE)      # kinds of talk that the two are compared on
SHORT = 4            # words an answer to a question of its own may have


@dataclass
class Guess:
    """What it asked about: the words it did not understand, and what they may have wanted, the likeliest first."""
    words: List[str]
    left: List[str]


class Readings:
    """The part of a `Mind` that settles what an utterance is taken for."""

    SURE_OF_WORDS = 0.5      # how often a way of listening must have been right in such cases to be believed without asking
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

    def _first_reading(self: "Mind", words: Sequence[str]) -> Tuple[str, Tuple[str, ...]]:
        """The way it was taught: what is wanted, and what sort of case this is (see `Trust`)."""
        call = self._calls_for(words, wish=self.actor is not None and self.wishes is not None)
        by_order, familiar = by_the_order_of_words(self.listener, words)
        if call == TALK:
            wants, lead = by_order.wants, by_order.lead
        else:
            calls = self.switch.calls
            wants, lead = call, weigh(calls, self.switch._cues(words, self._in_view(words)), frozenset(calls.kinds), TALK).lead
            if call == HAPPEN:
                wants = next(w for w in words if w in self._deeds())
        return wants, ("taught", self._group(wants), level(lead, (0.3, 1, 2, 3)), level(familiar, (0.4, 0.6, 0.8)))

    def _second_reading(self: "Mind", words: Sequence[str]) -> Tuple[str, Tuple[str, ...]]:
        """The loose way."""
        sorts = self.listener.sorts_of(words)
        possible = {*self.listener._may_want(sorts, False, words[-1] == "?", "it" in words), NOTHING, TAKE, WISH, *self._deeds()}
        if self._deeds():
            possible |= {WHY, *((HOW, MAKE) if {"quality", NEW} & {*sorts} else ())}
        hunch = self.gist.hunch(words, frozenset(possible))
        return hunch.wants, ("loose", self._group(hunch.wants), level(hunch.lead, (0.3, 0.6, 1, 2, 3)))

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
        if self.gist is None or self.puzzle is not None or self.unknown or self.newcomer is not None or not any(w.isalnum() for w in words):
            return None
        if self.events is not None and self.events.wants_what(words, self.happened) != OTHER and not self._names_something(words):
            return None            # who did what to whom
        taught, case = self._first_reading(words)
        if taught == COMPARE:
            return None
        loose, loose_case = self._second_reading(words)
        if self._same(taught, loose):
            return None
        trust, loose_trust = self.gist.trust.of(case), self.gist.trust.of(loose_case)
        order = [taught, loose] if trust >= loose_trust else [loose, taught]
        if max(trust, loose_trust) < self.SURE_OF_WORDS:
            asked = self._ask_whether(words, order)
            if asked is not None:
                return asked
        return None if order[0] == taught else self._take_for(loose, words)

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
        if wants == TAKE and thing is not None and thing not in self.scene and self._names_something(words):
            wants = WISH          # somebody has to go and get it first
        if wants == WISH:
            named = self._names_something(words)
            if named and thing in self.scene:
                wants = NOTHING
            elif not named and self._at_hand(one):
                wants = IDENTIFY
            elif self.wishes is not None and self.actor is not None:
                goal = self.wishes.understand(" ".join(one), surely=True)
                reply = None if goal is None else self._fetch(goal)
        if wants in self._deeds():
            reply = None if thing is None else self._happen([wants, "the", thing, "."] if thing in self._nouns else [wants, "it", "."])
        elif wants in (HOW, WHY, MAKE):
            reply = {HOW: self._how, WHY: self._why, MAKE: self._make}[wants](one)
        elif wants in HARMLESS and wants != ADD:
            self.calls = [TALK]
            here = thing in self.scene and self._names_something(words)
            self.last = thing if here else self.last
            return Reply(self._speak("see", thing) if here else OKAY, ADD, self.last, self._ties)
        elif wants in KINDS:
            self.listener.wanted, self.calls = wants, [TALK]
            try:
                reply, wants = Conversation._respond(self, one)
            finally:
                self.listener.wanted = None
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
        about = {DESCRIBE: "do you want to know what the {n} is like ?", REMOVE: "is the {n} gone ?", ADD: "is there a {n} here ?"}
        if quality is not None:
            about.update({
                HOW: "do you want to know how to make the {n} {q} ?", WHY: "do you want to know why the {n} is {q} ?", MAKE: "do you want me to make the {n} {q} ?",
                CONFIRM: "do you want to know if the {n} is {q} ?", TELL: "do you mean that the {n} is {q} now ?"})
        return about[wants].format(n=name, q=quality) if wants in about else None

    def _ask_whether(self: "Mind", words: Sequence[str], order: Sequence[str]) -> Optional[Reply]:
        order = [w for w in order if self._in_question(w, words) is not None]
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
            self.gist.be_told(wants, guess.words)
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


def learn_gist(mind: "Mind", seed: int, n: int = 1600, n_overheard: int = 5000, n_tried: int = 900) -> None:
    """
    Learn to listen loosely, and then, from sentences that are not quite like any lesson, how far each way of
    listening can be trusted. Comes after everything else, since it learns from what the older circuits make of real talk.
    """
    ear, rng, deeds = mind.listener, np.random.default_rng(seed + 251_000), sorted(mind._deeds())
    ways = (HOW, WHY, MAKE) if deeds else ()
    gist = Gist(ear, mind.words, (*KINDS, *deeds, *ways, WISH, NOTHING, TAKE), seed)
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
    gist.learn([*gist.lessons(goals, n, deeds, talk), *gist.overhear(about)])
    mind.listen_with(gist)

    keep, other = frozenset({*deeds, "it"}), [w for words in talk for w in words if w.isalnum()]
    tried: List[Heard] = [x for x in gist.lessons(goals, max(n_tried // 6, 1), deeds, talk) if x[0] in {*TRIED, *ways, *deeds, WISH}]
    for i in rng.permutation(len(tried))[:n_tried]:
        wants, words = tried[int(i)]
        words = ear.plain(words if i % 3 == 0 else _garbled(gist, words, other, keep))
        if not any(w.isalnum() for w in words):
            continue
        mind.start_over()
        mind.scene = [str(x) for x in rng.choice(CORE_CONCEPTS, 2, replace=False)]
        mind.last = mind.scene[-1]
        for heard, case in (mind._first_reading(words), mind._second_reading(words)):
            gist.trust.note(case, mind._same(heard, wants))
    mind.start_over()
