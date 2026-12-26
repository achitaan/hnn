"""
A small home to act in: six rooms, a stove, a freezer, two cupboards, and everyday objects.

A goal asks for a sensation, such as feeling something cold and wet in the mouth. Reaching it can
take many steps: search the rooms, open a cupboard, fetch a thing, heat or cool it, and taste it.
The home (doors and furniture) stays the same for as long as the world exists; every new day the
objects lie somewhere else, some have been left to warm up or cool down, and the cupboards are shut.
One action in ten slips and does nothing.

`HomeWorld.large` is a harder home: twelve rooms, twelve things, and four cupboards of which two
are locked and open only for someone who has a coin in the hand. `rearranged` moves its furniture.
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
MAX_PLACES = 12
COIN = "coin"
WARMTH_WORDS: Tuple[str, ...] = ("hot", "cold")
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
    avoid: Optional[str] = None        # a quality it must not have
    thing: Optional[str] = None        # only this kind of thing will do

    def __str__(self) -> str:
        qualities = " and ".join(filter(None, (self.temperature, *self.qualities)))
        return f"{self.sense} {self.thing or 'something'} {qualities}" + (f" but not {self.avoid}" if self.avoid else "")


@dataclass
class Event:
    hurt: bool = False
    sensed: Optional[str] = None       # "taste" or "listen", when the thing in hand was sensed that way
    satisfied: bool = False


def has_qualities(concept: str, goal: Goal) -> bool:
    """Apart from the temperature, which can change."""
    qualities = CONCEPT_SPECS[concept].attributes
    return (
        set(goal.qualities) <= set(qualities) and goal.thing in (None, concept)
        and (goal.avoid in (None, *WARMTH_WORDS) or goal.avoid not in qualities)
    )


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

    def __init__(self, seed: int, things_per_day: int = 8, senses: Optional[EmbodiedWorld] = None, *,
                 rows: int = 2, columns: int = 3, cupboards: int = 2, locked: int = 0):
        self.rng = np.random.default_rng(seed + 120_000)
        self.senses = senses if senses is not None else EmbodiedWorld(seed)
        self.things_per_day = things_per_day
        self.rows, self.columns, self.n_places = rows, columns, rows * columns
        self.n_cupboards, self.n_locked = cupboards, locked
        self.doors = self._build_doors()
        self._place_furniture()
        self.new_day()

    @classmethod
    def large(cls, seed: int) -> "HomeWorld":
        return cls(seed, 12, rows=3, columns=4, cupboards=4, locked=2)

    def _place_furniture(self) -> None:
        rooms = self.rng.permutation(self.n_places)
        self.stove, self.freezer = int(rooms[0]), int(rooms[1])
        self.cupboards = tuple(int(r) for r in rooms[2:2 + self.n_cupboards])
        self.locked_cupboards = frozenset(self.cupboards[:self.n_locked])

    def rearranged(self, seed: int) -> "HomeWorld":
        """Move both appliances and redistribute cupboards, keeping the same rooms and doors."""
        twin = self.copy(seed)
        # Leave the old appliance rooms empty whenever possible. In crowded
        # homes some have to be reused, but both appliances must still move.
        old = {self.stove, self.freezer}
        reuse = max(0, 2 + len(self.cupboards) - (self.n_places - len(old)))
        while (twin.stove == self.stove or twin.freezer == self.freezer
               or len({twin.stove, twin.freezer, *twin.cupboards} & old) > reuse):
            twin._place_furniture()
        twin.new_day()
        return twin

    def _build_doors(self) -> Dict[Tuple[int, str], int]:
        """All rooms can be reached; one doorway at random is walled up."""
        def neighbours() -> List[Tuple[int, str, int]]:
            return [
                (r * self.columns + c, d, (r + dr) * self.columns + c + dc)
                for r in range(self.rows) for c in range(self.columns) for d, (dr, dc) in _STEP.items()
                if 0 <= r + dr < self.rows and 0 <= c + dc < self.columns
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
        if self.n_locked and COIN not in things:
            things.append(COIN)
        others = [c for c in LOOSE_THINGS if c not in things]
        things += list(rng.choice(others, self.things_per_day - len(things), replace=False))
        self.things = [str(t) for t in rng.permutation(things)]
        self.where: List[Optional[int]] = []
        self.inside: List[bool] = []
        self.temperature: List[float] = []
        for name in self.things:
            put_away = rng.random() < self.IN_CUPBOARD and not (self.n_locked and name == COIN)
            self.where.append(int(rng.choice(self.cupboards)) if put_away else int(rng.integers(self.n_places)))
            self.inside.append(bool(put_away))
            usual = CONCEPT_SPECS[name].touch[0]
            self.temperature.append(float(rng.uniform(0, 1)) if rng.random() < self.LEFT_OUT else usual)
        self.shut = set(self.cupboards)
        self.held: Optional[int] = None
        self.place = int(rng.integers(self.n_places))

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
        if self.place not in self.shut:
            return "open"
        return "locked" if self.place in self.locked_cupboards else "shut"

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
            if self.place not in self.locked_cupboards or (held is not None and self.things[held] == COIN):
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
        if goal.avoid == "hot" and warmth >= HOT or goal.avoid == "cold" and warmth <= COLD:
            return False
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


def all_wishes() -> List[Goal]:
    """`all_goals`, and also goals with a quality to avoid, and goals about one kind of thing."""
    goals = all_goals()
    harmless = [c for c in LOOSE_THINGS if not is_harmful(c)]
    for goal in list(goals):
        if goal.temperature is None:
            for avoid in (*QUALITIES[goal.sense], *(WARMTH_WORDS if goal.sense != "listen" else ())):
                wish = Goal(goal.sense, goal.qualities, None, avoid=avoid)
                plain = [c for c in harmless if has_qualities(c, goal)]
                fitting = [c for c in plain if has_qualities(c, wish)]
                if avoid in WARMTH_WORDS or fitting and len(fitting) < len(plain):    # it must make a difference
                    goals.append(wish)
    goals += [
        Goal(sense, (), warmth, thing=c) for c in harmless for sense in QUALITIES
        for warmth in ((None,) if sense == "listen" else (None, "hot", "cold"))
    ]
    return goals


def split_wishes(seed: int) -> Tuple[List[Goal], List[Goal]]:
    """Half of the wishes to learn from, the other half never met before."""
    wishes = all_wishes()
    order = np.random.default_rng(seed + 135_000).permutation(len(wishes))
    half = len(wishes) // 2
    return [wishes[i] for i in order[:half]], [wishes[i] for i in order[half:]]
