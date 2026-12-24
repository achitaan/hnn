"""
Playing with things in a `LivingHome`, only to see what becomes of them.

`Tinkerer` walks about, picks something up, feels, tastes and hears it, and then does something to it: it
drops it, or uses it with whatever always stands in the room it is in. Then it feels, tastes and
hears it again, and writes both into the diary. It chooses what it has done least, and knows of nothing
what it is or does: a stove is "thing 0", which was in the same place yesterday.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.shared.experience import Diary, Episode, Fact, Moment, join
from neurogenesis.shared.interfaces import Act, Home, Sensed

STEPS: Tuple[str, ...] = ("north", "south", "east", "west")
LISTENED, TASTED = "listen", "taste"


class Tinkerer:
    CARRY = 6        # rooms it takes a thing to before it wants another one
    TRIES = 3        # one act may slip

    def __init__(self, home: Home, diary: Diary, seed: int = 0):
        self.home, self.diary = home, diary
        self.rng = np.random.default_rng(seed + 230_000)
        self.acts = 0
        self.done: Counter = Counter()                       # how often each thing was done
        self.stood: Dict[int, Tuple[int, int]] = {}          # where a thing was last seen, and on which day
        self.steady: Set[int] = set()                        # what stands in the same place day after day
        self.day = 0

    def play(self, acts: int, day: int = 100) -> None:
        end = self.acts + acts
        while self.acts < end:
            self._see(self.home.new_day())
            self.day, tonight = self.day + 1, min(end, self.acts + day)
            while self.acts < tonight:
                if self.now.held is None and not self._pick_up():
                    self._wander()
                elif self.now.held is not None:
                    self._play_with_it(tonight)

    # -- Small steps -----------------------------------------------------------------
    def _see(self, sensed: Sensed) -> Sensed:
        self.now = sensed
        for thing in sensed.seen:
            if thing != sensed.held:
                place, day = self.stood.get(thing, (None, self.day))
                if place == sensed.place and day != self.day:
                    self.steady.add(thing)
                elif place not in (None, sensed.place):
                    self.steady.discard(thing)
                self.stood[thing] = sensed.place, self.day
        return sensed

    def _act(self, name: str, thing: Optional[int] = None, using: Optional[int] = None) -> Sensed:
        self.acts += 1
        return self._see(self.home.act(Act(name, thing, using)))

    def _wander(self) -> None:
        self._act(STEPS[self.rng.integers(len(STEPS))])

    def _pick_up(self) -> bool:
        loose = [t for t in self.now.seen if t not in self.steady]
        if not loose:
            return False
        self._act("grab", int(self.rng.choice(loose)))
        return self.now.held is not None

    def _examine(self) -> Optional[np.ndarray]:
        """Feel, taste and hear what is in the hand."""
        if self.now.held is None:
            return None
        felt = dict(self.now.felt)
        for name, sense in ((LISTENED, "sound"), (TASTED, "taste")):
            for _ in range(self.TRIES):
                if sense not in felt and sense in self._act(name).felt:
                    felt[sense] = self.now.felt[sense]
        return join(felt)

    def _facts(self) -> FrozenSet[Fact]:
        held = self.now.held is not None
        return frozenset({("place", self.now.place), ("thing", "held" if held else "here"), ("hand", "full" if held else "free")})

    def _play_with_it(self, until: int) -> None:
        felt = self._examine()
        for _ in range(self.CARRY):
            if self.now.held is None or self.acts >= until:
                return
            thing, facts = self.now.held, self._facts()
            here: List[Tuple[str, Optional[int]]] = [("drop", None)]
            here += [("use", t) for t in self.now.seen if t != thing and t in self.steady]
            fewest = min(self.done[h] for h in here)
            action, using = here[self.rng.choice([i for i, h in enumerate(here) if self.done[h] == fewest])]
            self.done[action, using] += 1
            self._act(action, thing, using)
            for _ in range(self.TRIES):              # to feel what became of it, it has to be in the hand
                if self.now.held is None and thing in self.now.seen and not self.now.hurt:
                    self._act("grab", thing)
            after = self._examine()
            if after is not None:
                self.diary.add(Episode(Moment(felt, facts), action, Moment(after, self._facts()), "home",
                                       None if using is None else f"thing {using}"))
                felt = after
            self._wander()
        if self.now.held is not None:
            self._act("put")
