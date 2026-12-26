"""
Doing what a new verb says: "gorp the lemon ."

The brain has watched somebody at home while hearing "the girl will gorp the apple". `VerbLearner`
found out which of the things done was meant, and links the verb to what became of the apple. On
hearing the verb again those neurons fire. What they stand for is the same as what the brain's own
actions change (`FACT_OF`), so it can take that for its goal and look for its own way there, from
wherever the lemon is now, with the consequences and the map that it learned in play (`Actor`).

Fixed by hand: that what is seen to happen to things, whoever does it, is noted in the same terms as
the consequences of one's own actions, and that a verb is a wish to bring about what it stands for.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Set, Tuple

from neurogenesis.brain.acting import HAND, Actor, Situation
from neurogenesis.conversation.verb_learning import SENTENCE, VerbLearner
from neurogenesis.world.home_people import FACT_OF, PLACES, rooms_of
from neurogenesis.world.home_world import Event

Wish = Dict[str, Any]        # group of facts -> the wanted one; "room" for where the thing should end up


class Doer(Actor):
    CLEAR = 0.4              # share of the spikes of the strongest sight that another needs to be wanted too

    def understand(self, words: Sequence[str], verbs: VerbLearner) -> Tuple[Optional[str], Wish]:
        """The thing named, None if it is a cupboard, and what the verb says should become of it."""
        verb = verbs.find_verb(words)
        if verb is None:
            return None, {}
        # Told to do it, the brain is the one who acts, so the first noun is what it is done to
        nouns = verbs._nouns_around(words, verb)
        # Without links between nouns and what is seen, it can only go by what was to be seen of anybody
        after, to = (k if verbs.heeds == SENTENCE else "some" for k in ("after", "to"))
        spikes = {s: n for s, n in verbs.brings_to_mind(verb).items() if s[0] in (after, to)}
        strongest = max((n for (_, sight), n in spikes.items() if sight in FACT_OF or sight == "is_end"), default=0)
        wish: Wish = {}
        for (link, sight), n in sorted(spikes.items(), key=lambda x: -x[1]):
            if n < self.CLEAR * strongest:
                break
            if link == after and sight in FACT_OF:
                group, value = FACT_OF[sight]
                wish.setdefault(group, value)
            elif link == to and sight == "is_end" and nouns.get("to") in PLACES:
                wish["room"] = rooms_of(self.world, nouns["to"])
        thing = nouns.get("after")
        return None if thing in PLACES else thing, wish

    # -- Bringing it about -----------------------------------------------------------
    @staticmethod
    def _holds(wish: Wish, s: Situation) -> bool:
        if "lid" in wish and s.lid != wish["lid"] or "warmth" in wish and s.warmth != wish["warmth"]:
            return False
        if "sensed" in wish and s.sensed != wish["sensed"]:
            return False
        if "room" in wish and s.where not in wish["room"]:
            return False
        if "thing" in wish and (s.where == HAND) != (wish["thing"] == "held"):
            return False
        return True

    def _next(self, thing: Optional[str], wish: Wish) -> Tuple[str, Any]:
        """The next action, and what it is about."""
        if thing is None:                                        # a cupboard: any will do
            minds: Sequence[Any] = [("cupboard", p) for p in self.lids]
        else:
            minds = [t for t, r in self.things.items() if r.word == thing and t not in self.given_up]
        for hunch in (False, True):
            for mind in minds:
                wanted, key = wish, tuple(sorted(wish.items()))
                if thing is not None and "warmth" in wish and self.things[mind].felt is None:
                    wanted, key = {"thing": "held"}, "to feel it"      # until then it only guesses how warm it is
                way = self._way(mind, lambda s: self._holds(wanted, s), key, hunch)
                if way:
                    return way[0], mind
            found = self._search(hunch)
            if found:
                return found
        for mind in minds:
            action = None if isinstance(mind, tuple) else self._experiment(mind)
            if action:
                return action, mind
        self.given_up.clear()
        mind = self._something_to_mind()
        return self.curious_action(mind), mind

    def _content(self, thing: Optional[str], wish: Wish, mind: Any, event: Event) -> bool:
        """Whether the brain itself believes that it is done."""
        if isinstance(mind, tuple) != (thing is None) or mind is None or not wish:
            return False
        if thing is not None and (self.things[mind].word != thing or "warmth" in wish and self.things[mind].felt is None):
            return False
        now = self.situation(mind)
        return self._holds(wish, now._replace(sensed=event.sensed if now.where == HAND else None))

    def carry_out(self, thing: Optional[str], wish: Wish, budget: int = 40) -> Tuple[int, Event]:
        """Act until it believes that it is done, or gives up. Returns the steps taken and the last event."""
        event = Event()
        if not wish:
            return 0, event
        for step in range(1, budget + 1):
            action, mind = self._next(thing, wish)
            before = self.situation(mind)
            event = self.do(action, mind)
            if self._content(thing, wish, mind, event):
                return step, event
            if self.failures[before, action] >= self.PATIENCE:
                self.failures[before, action] = 0
                if action == "grab":
                    self.given_up.add(mind)
                else:
                    self.doubted.add((self._familiar(before), action))
        return budget, event
