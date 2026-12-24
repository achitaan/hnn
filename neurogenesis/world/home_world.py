"""
A small home to act in: six rooms, a stove, a freezer, two cupboards, and everyday objects.

A goal asks for a sensation, such as feeling something cold and wet in the mouth. Reaching it can
take many steps: search the rooms, open a cupboard, fetch a thing, heat or cool it, and taste it.
The home (doors and furniture) stays the same for as long as the world exists; every new day the
objects lie somewhere else, some have been left to warm up or cool down, and the cupboards are shut.
One action in ten slips and does nothing.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, EmbodiedWorld, SensorySample

ACTIONS: Tuple[str, ...] = ("north", "south", "east", "west", "grab", "drop", "open", "use", "taste", "listen")
N_PLACES = 6                      # two rows of three rooms
_STEP = {"north": (-1, 0), "south": (1, 0), "east": (0, 1), "west": (0, -1)}
HOT, COLD = 0.66, 0.31            # as in the descriptions: bread (0.70) is hot, mint (0.30) is cold
STOVE_HEAT, FREEZER_COLD = 0.92, 0.06

QUALITIES: Dict[str, Tuple[str, ...]] = {
    "taste": ("sweet", "sour", "salty", "bitter", "spicy", "savory", "wet"),
    "touch": ("soft", "hard", "smooth", "rough", "wet", "dry"),
    "listen": ("loud", "quiet", "crunchy"),
}
_PAIRS = {"taste": (("smooth", "wet"), ("soft", "sweet")), "touch": (("hard", "smooth"), ("soft", "dry")), "listen": ()}


@dataclass(frozen=True)
class Goal:
    """Sense something that has all these qualities; `temperature` is "hot", "cold" or None."""
    sense: str
    qualities: Tuple[str, ...]
    temperature: Optional[str] = None

    def __str__(self) -> str:
        return f"{self.sense} something {' and '.join(filter(None, (self.temperature, *self.qualities)))}"


@dataclass
class Event:
    hurt: bool = False
    sensed: Optional[str] = None       # "taste" or "listen", when the thing in hand was sensed that way
    satisfied: bool = False


def has_qualities(concept: str, goal: Goal) -> bool:
    return set(goal.qualities) <= set(CONCEPT_SPECS[concept].attributes)


def is_harmful(concept: str) -> bool:
    return "hazard" in CONCEPT_SPECS[concept].attributes


LOOSE_THINGS: Tuple[str, ...] = tuple(c for c in CORE_CONCEPTS if c != "fire")


def all_goals() -> List[Goal]:
    """Every goal that some harmless thing can fulfil."""
    return [
        Goal(sense, words, warmth)
        for sense, single in QUALITIES.items()
        for words in [*((q,) for q in single), *_PAIRS[sense]]
        for warmth in ((None,) if sense == "listen" else (None, "hot", "cold"))
        if any(has_qualities(c, Goal(sense, words)) and not is_harmful(c) for c in LOOSE_THINGS)
    ]


class HomeWorld:
    SLIP = 0.1
    IN_CUPBOARD = 0.35       # share of things put away in a cupboard
    LEFT_OUT = 0.3           # share of things whose temperature is not the usual one

    def __init__(self, seed: int, things_per_day: int = 8, senses: Optional[EmbodiedWorld] = None):
        self.rng = np.random.default_rng(seed + 120_000)
        self.senses = senses if senses is not None else EmbodiedWorld(seed)
        self.things_per_day = things_per_day
        self.doors = self._build_doors()
        rooms = self.rng.permutation(N_PLACES)
        self.stove, self.freezer = int(rooms[0]), int(rooms[1])
        self.cupboards = tuple(int(r) for r in rooms[2:4])
        self.new_day()

    def _build_doors(self) -> Dict[Tuple[int, str], int]:
        """All rooms can be reached; one of the seven possible doorways at random is walled up."""
        def neighbours() -> List[Tuple[int, str, int]]:
            return [
                (r * 3 + c, d, (r + dr) * 3 + c + dc)
                for r in range(2) for c in range(3) for d, (dr, dc) in _STEP.items()
                if 0 <= r + dr < 2 and 0 <= c + dc < 3
            ]
        all_doors = neighbours()
        a, _, b = all_doors[self.rng.integers(len(all_doors))]
        return {(p, d): q for p, d, q in all_doors if {p, q} != {a, b}}

    def copy(self, seed: int) -> "HomeWorld":
        """The same home, with its own chance events."""
        twin = copy.copy(self)
        twin.rng = np.random.default_rng(seed + 125_000)
        twin.new_day()
        return twin

    def new_day(self, goal: Optional[Goal] = None) -> None:
        """Scatter things around. With a goal, at least one of them can fulfil it."""
        rng = self.rng
        self.goal = goal
        things: List[str] = []
        if goal is not None:
            fitting = [c for c in LOOSE_THINGS if has_qualities(c, goal) and not is_harmful(c)]
            things.append(fitting[rng.integers(len(fitting))])
        others = [c for c in LOOSE_THINGS if c not in things]
        things += list(rng.choice(others, self.things_per_day - len(things), replace=False))
        self.things = [str(t) for t in rng.permutation(things)]
        self.where: List[Optional[int]] = []
        self.inside: List[bool] = []
        self.temperature: List[float] = []
        for name in self.things:
            put_away = rng.random() < self.IN_CUPBOARD
            self.where.append(int(rng.choice(self.cupboards)) if put_away else int(rng.integers(N_PLACES)))
            self.inside.append(bool(put_away))
            usual = CONCEPT_SPECS[name].touch[0]
            self.temperature.append(float(rng.uniform(0, 1)) if rng.random() < self.LEFT_OUT else usual)
        self.shut = set(self.cupboards)
        self.held: Optional[int] = None
        self.place = int(rng.integers(N_PLACES))

    # -- What can be sensed -------------------------------------------------

    def in_view(self) -> List[int]:
        """The things that can be seen from here, apart from the one in the hand."""
        return [
            i for i, w in enumerate(self.where)
            if w == self.place and not (self.inside[i] and self.place in self.shut)
        ]

    def cupboard_here(self) -> Optional[str]:
        if self.place not in self.cupboards:
            return None
        return "shut" if self.place in self.shut else "open"

    def _sample(self, thing: int) -> SensorySample:
        return self.senses.sample(self.things[thing], rng=self.rng)

    def glance(self, thing: int) -> np.ndarray:
        if thing != self.held and thing not in self.in_view():
            raise ValueError("that is out of sight")
        return self._sample(thing).image

    def feel(self) -> np.ndarray:
        """What the hand feels of the thing it holds."""
        if self.held is None:
            raise ValueError("the hand is empty")
        touch = self._sample(self.held).touch.copy()
        touch[0] = np.clip(self.temperature[self.held] + self.rng.normal(0, 0.035), 0, 1)
        return touch

    # -- Acting -------------------------------------------------------------

    def act(self, action: str, thing: Optional[int] = None) -> Event:
        """`thing` is what the hand reaches for when grabbing."""
        event = Event()
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}")
        if self.rng.random() < self.SLIP:
            return event
        held = self.held
        if action in _STEP:
            self.place = self.doors.get((self.place, action), self.place)
        elif action == "grab":
            if held is None and thing in self.in_view():
                if is_harmful(self.things[thing]):
                    event.hurt = True          # and it is let go at once
                else:
                    self.held, self.where[thing], self.inside[thing] = thing, None, False
        elif action == "drop":
            if held is not None:
                self.held, self.where[held] = None, self.place
        elif action == "open":
            self.shut.discard(self.place)
        elif action == "use":
            if held is not None and self.place == self.stove:
                self.temperature[held] = STOVE_HEAT
            elif held is not None and self.place == self.freezer:
                self.temperature[held] = FREEZER_COLD
        elif held is not None:
            event.sensed = action
        event.satisfied = self._satisfied(event)
        return event

    def _satisfied(self, event: Event) -> bool:
        goal, held = self.goal, self.held
        if goal is None or held is None or not has_qualities(self.things[held], goal):
            return False
        if goal.sense != "touch" and event.sensed != goal.sense:
            return False
        warmth = self.temperature[held]
        return goal.temperature is None or (warmth >= HOT if goal.temperature == "hot" else warmth <= COLD)

    def route(self, start: int, to: int) -> List[str]:
        """Shortest way between two rooms, for hand-written plans."""
        back: Dict[int, Tuple[int, str]] = {start: (start, "")}
        queue = deque([start])
        while queue:
            p = queue.popleft()
            for d in _STEP:
                q = self.doors.get((p, d))
                if q is not None and q not in back:
                    back[q] = (p, d)
                    queue.append(q)
        way: List[str] = []
        while to != start:
            to, d = back[to]
            way.append(d)
        return way[::-1]


def split_goals(seed: int) -> Tuple[List[Goal], List[Goal]]:
    """Half of the goals to practise, the other half never practised."""
    goals = all_goals()
    order = np.random.default_rng(seed + 130_000).permutation(len(goals))
    half = len(goals) // 2
    return [goals[i] for i in order[:half]], [goals[i] for i in order[half:]]
