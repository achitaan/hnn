"""
Playing with things in a `LivingHome`, only to see what becomes of them.

`Tinkerer` walks about, picks something up, feels, tastes and hears it, and then does something to it: it
drops it, or carries it to one of the things that always stand in the same place and uses it with that. Then
it feels, tastes and hears it again, and writes both into the diary. It chooses what it has done least to
things that felt like this one, and finds its way by the doors that it has gone through. It knows of nothing
what it is or does: a stove is "thing 0", which was in the same place yesterday.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.shared.experience import Diary, Episode, Fact, Moment, join
from neurogenesis.shared.interfaces import Act, Home, Sensed

STEPS: Tuple[str, ...] = ("north", "south", "east", "west")
LISTENED, TASTED = "listen", "taste"


class Tinkerer:
    OFTEN = 3        # times that it does the same to things that feel alike
    ALIKE = 0.12     # average difference in feeling below which they do
    TRIES = 3        # one act may slip

    def __init__(self, home: Home, diary: Diary, seed: int = 0):
        self.home, self.diary = home, diary
        self.rng = np.random.default_rng(seed + 230_000)
        self.acts = 0
        self.done: List[Tuple[np.ndarray, str, Optional[int]]] = []    # what was done, and what the thing felt like
        self.doors: Dict[Tuple[int, str], int] = {}          # where each step led, if anywhere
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
        self._walk(STEPS[self.rng.integers(len(STEPS))])

    def _walk(self, step: str) -> None:
        start = self.now.place
        if self._act(step).place != start:
            self.doors[start, step] = self.now.place

    def _go(self, place: int, until: int) -> bool:
        """The shortest way that it knows."""
        while self.now.place != place and self.acts < until:
            first: Dict[int, str] = {}
            queue = deque([self.now.place])
            while queue and place not in first:
                here = queue.popleft()
                for step in STEPS:
                    there = self.doors.get((here, step))
                    if there is not None and there not in first and there != self.now.place:
                        first[there] = first.get(here, step)
                        queue.append(there)
            if place not in first:
                return False
            self._walk(first[place])
        return self.now.place == place

    def _times(self, felt: np.ndarray, action: str, using: Optional[int]) -> int:
        """How often it did this to something that felt like this."""
        return sum(a == action and u == using and np.nanmean(np.abs(f - felt)) < self.ALIKE for f, a, u in self.done)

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
        while felt is not None and self.now.held is not None and self.acts < until:
            thing = self.now.held
            options: List[Tuple[str, Optional[int]]] = [("drop", None), *(("use", t) for t in sorted(self.steady))]
            times = [self._times(felt, *o) for o in options]
            if min(times) >= self.OFTEN:
                break
            action, using = options[self.rng.choice(np.flatnonzero(np.array(times) == min(times)))]
            if using is not None and not self._go(self.stood[using][0], until) or using is not None and using not in self.now.seen:
                self._wander()
                continue
            facts = self._facts()
            self._act(action, thing, using)
            self.done.append((felt, action, using))
            for _ in range(self.TRIES):              # to feel what became of it, it has to be in the hand
                if self.now.held is None and thing in self.now.seen and not self.now.hurt:
                    self._act("grab", thing)
            after = self._examine()
            if after is not None:
                self.diary.add(Episode(Moment(felt, facts), action, Moment(after, self._facts()), "home",
                                       None if using is None else f"thing {using}"))
            felt = after
        if self.now.held is not None:
            self._act("put")
        self._wander()
