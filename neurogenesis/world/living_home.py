"""
A home to live in: things that change when something is done to them, tools, a notebook, and a person.

Twelve rooms, four cupboards (two of them locked, a coin in the hand opens those) and one act in ten
that slips, as in `HomeWorld.large`. What is new:

  things      have all 24 sensations. The stove heats, the freezer cools, the sink soaks and dropping
              drops them, as `world.events.happen` says. Putting down changes nothing.
  furniture   is seen like any other thing: `Act("use", thing, using=stove)`. Its numbers stay the same
              for as long as the home exists; all other numbers are dealt anew every day.
  tools       thermometer, scales, sound meter and a toy, with the dials of a `Workbench`. They lie
              about, and the thermometer breaks for the rest of the day when it is dropped.
  senses      are rough. How warm, heavy or loud a thing seems is off by a fixed amount for each thing,
              so feeling it again does not help, but a tool does.
  notebook    `Act("read", using=notebook)` opens it (`Sensed.notes`, a `brain.notebook.Notebook`).
  person      takes what is given and answers a few set questions (`LivingHome.ask`).

There is one hand. A tool works on a thing if one of them is in the hand and the other in view.

Tasks (`begin`) all end with giving something to the person, and only the first thing given counts:

  fetch         "bring me something sweet but not wet ."                  as it lies there
  change        "bring me a bread that is wet ."                          needs one event
  two_changes   "bring me something hard and wet ."                       needs two, one after the other
  measure       "bring me the apple that is heavier than the others ."    too close for the senses
  ask           "bring me the fozilu ."                                   only the person knows that name
  look_up       "bring me the fozilu ."                                   only the notebook has it

`things`, `kind_of`, `state_of`, `wanted` and the `dials` are the truth: for lessons, for marking and
for the hand-written plan (`KnowsAll`), never for the brain, which gets `Sensed` and `task`.

    python3 -m neurogenesis.world.living_home            # how plans and random acts do, on tuning seeds
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Collection, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.brain.notebook import Notebook
from neurogenesis.shared.interfaces import Act, Sensed
from neurogenesis.world.big_world import _COLORS, BigWorld
from neurogenesis.world.events import EVENTS, State, happen
from neurogenesis.world.home_world import _STEP, COIN, LOOSE_THINGS, WARMTH_WORDS, Goal, HomeWorld
from neurogenesis.world.sensory_world import CONCEPT_SPECS, ConceptSpec, EmbodiedWorld
from neurogenesis.world.workbench import TOOLS, WORDS, Workbench

ACTIONS: Tuple[str, ...] = ("north", "south", "east", "west", "grab", "put", "drop", "open", "use", "taste", "listen", "read", "give")
KINDS: Tuple[str, ...] = ("fetch", "change", "two_changes", "measure", "ask", "look_up")
HELP_FOR: Dict[str, str] = {"measure": "tools", "ask": "person", "look_up": "notebook"}
BUDGET = 150

STOVE, FREEZER, SINK, CUPBOARD, PERSON, NOTEBOOK = "stove", "freezer", "sink", "cupboard", "person", "notebook"
DOES: Dict[str, str] = {STOVE: "heat", FREEZER: "cool", SINK: "soak"}
HOME_TOOLS: Tuple[str, ...] = ("thermometer", "scales", "sound_meter", "toy")
FRAGILE = "thermometer"

# word -> (sense, index, how much of it there must be to count as such, how much there is if it plainly is so).
# Negative: how little.
QUALITIES: Dict[str, Tuple[str, int, float, float]] = {
    "hot": ("touch", 0, 0.62, 0.72), "cold": ("touch", 0, -0.33, -0.27),
    "hard": ("touch", 1, 0.5, 0.62), "soft": ("touch", 1, -0.5, -0.38),
    "rough": ("touch", 2, 0.5, 0.62), "smooth": ("touch", 2, -0.5, -0.38),
    "wet": ("touch", 3, 0.5, 0.62), "dry": ("touch", 3, -0.5, -0.38), "sharp": ("touch", 5, 0.5, 0.62),
    "sweet": ("taste", 0, 0.5, 0.62), "sour": ("taste", 1, 0.5, 0.62), "salty": ("taste", 2, 0.5, 0.62),
    "bitter": ("taste", 3, 0.5, 0.62), "savory": ("taste", 4, 0.5, 0.62), "spicy": ("taste", 5, 0.5, 0.62),
    "loud": ("sound", 0, 0.5, 0.62), "quiet": ("sound", 0, -0.5, -0.38), "crunchy": ("sound", 2, 0.5, 0.62),
}
MEASURED: Tuple[Tuple[str, int], ...] = tuple(m for t in HOME_TOOLS if (m := TOOLS[t]) is not None)
FOOLED = 0.08                      # how far off a hand or an ear is about what the tools measure
NOISE = 0.035
APART = 0.04                       # between look-alikes, in what is asked about
LOOK_ALIKES, NEW_THINGS = 4, 4
BURNS, CUTS = 0.955, 0.93          # hotter or sharper than this cannot be held; the stove gives 0.95


def _is(state: State, quality: str, plainly: bool = False) -> bool:
    sense, index, enough, plain = QUALITIES[quality]
    limit = plain if plainly else enough
    return bool(state[sense][index] >= limit if limit > 0 else state[sense][index] <= -limit)


def fits(kind: str, state: State, goal: Goal, plainly: bool = False) -> bool:
    """Is it as wished for, the way it is now? Leaves some room for doubt unless `plainly`."""
    wanted = (*goal.qualities, *((goal.temperature,) if goal.temperature else ()))
    return (
        goal.thing in (None, kind) and all(_is(state, q, plainly) for q in wanted)
        and (goal.avoid is None or not _is(state, goal.avoid))
    )


def hurts(state: State) -> bool:
    return bool(state["touch"][0] > BURNS or state["touch"][5] > CUTS)


def in_words(goal: Goal) -> str:
    qualities = " and ".join((*((goal.temperature,) if goal.temperature else ()), *goal.qualities))
    if goal.thing:
        thing = f"{'an' if goal.thing[0] in 'aeiou' else 'a'} {goal.thing}" + (f" that is {qualities}" if qualities else "")
    else:
        thing = f"something {qualities}"
    return f"bring me {thing}{f' but not {goal.avoid}' if goal.avoid else ''} ."


# -- What furniture, tools and the like look and feel like -----------------------


def _look(shape: str, pattern: str, color: int, accent: int, size: float = 8.0, aspect: float = 1.0) -> dict:
    return dict(shape=shape, pattern=pattern, color=_COLORS[color], accent=_COLORS[accent], size=size, aspect=aspect)


_LOOKS: Dict[str, dict] = {
    STOVE: _look("box", "spots", 5, 0), FREEZER: _look("box", "cap", 5, 3), SINK: _look("ring", "plain", 5, 9),
    CUPBOARD + ".shut": _look("box", "stripes", 4, 6), CUPBOARD + ".locked": _look("box", "cap", 4, 1),
    CUPBOARD + ".open": _look("ring", "stripes", 4, 6), PERSON: _look("rod", "cap", 8, 4, 8.5),
    NOTEBOOK: _look("box", "stripes", 3, 5, 6.5, 0.7), "thermometer": _look("rod", "cap", 5, 0, 7.0),
    "scales": _look("wedge", "stripes", 2, 5, 7.5), "sound_meter": _look("star", "spots", 7, 1, 7.5),
    "toy": _look("ball", "spots", 1, 7, 6.5),
}
_BLAND = (0.02,) * 10
_FEELS: Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]] = {     # touch and sound of what can be carried
    NOTEBOOK: ((0.48, 0.42, 0.44, 0.04, 0.40, 0.12, 0.04, 0.40), (0.20, 0.30, 0.30, 0.10, 0.10, 0.02)),
    "thermometer": ((0.40, 0.90, 0.06, 0.04, 0.12, 0.20, 0.02, 0.06), (0.40, 0.90, 0.50, 0.60, 0.20, 0.10)),
    "scales": ((0.36, 0.88, 0.20, 0.04, 0.85, 0.20, 0.02, 0.20), (0.60, 0.40, 0.40, 0.50, 0.40, 0.02)),
    "sound_meter": ((0.44, 0.74, 0.30, 0.04, 0.32, 0.10, 0.02, 0.12), (0.42, 0.55, 0.40, 0.20, 0.20, 0.02)),
    "toy": ((0.46, 0.40, 0.20, 0.04, 0.14, 0.02, 0.06, 0.80), (0.70, 0.80, 0.20, 0.60, 0.30, 0.02)),
}


class _Furnishings(BigWorld):
    def __init__(self) -> None:
        super().__init__(0)
        self._looks = _LOOKS
        self.specs = {
            name: ConceptSpec(name, "home", "", touch, _BLAND, sound, (), "")
            for name in _LOOKS for touch, sound in (_FEELS.get(name, ((0.4,) * 8, (0.02,) * 6)),)
        }


_FURNISHINGS = _Furnishings()


@dataclass
class Thing:
    """Something in the home, as it really is. `place` is None while it is in the hand."""
    kind: str
    state: State
    seems_off: Dict[Tuple[str, int], float]
    place: Optional[int]
    inside: bool = False
    fixed: bool = False                # furniture and people cannot be carried


@dataclass(frozen=True)
class Task:
    """What the brain is told. `goal`, `compare` and `named` say the same as `words`, for a brain that cannot read yet."""
    kind: str
    words: str
    budget: int
    goal: Optional[Goal] = None
    compare: Optional[Tuple[str, str]] = None      # ("heavier", "apple"): the one that is so more than all others
    named: Optional[str] = None                    # a name it has never heard


class _Views(Mapping[int, np.ndarray]):
    """Pictures of what is in view, drawn when they are looked at. Looking does not change the course of the world."""

    def __init__(self, looks: Dict[int, Tuple[EmbodiedWorld, str]], seed: int):
        self._looks, self._seed, self._drawn = looks, seed, {}

    def __getitem__(self, thing: int) -> np.ndarray:
        if thing not in self._drawn:
            world, name = self._looks[thing]
            self._drawn[thing] = world.sample(name, rng=np.random.default_rng((self._seed, thing))).image
        return self._drawn[thing]

    def __iter__(self) -> Iterator[int]:
        return iter(self._looks)

    def __len__(self) -> int:
        return len(self._looks)


class LivingHome:
    """
    Fulfils `shared.interfaces.Home`. What help there is can be set, and changed at any time with `with_help`:
    without `tools` or `notebook` they are not there; without `person` somebody still takes what is given,
    but never answers. `broken` tools show anything at all. `wrong` is the share of answers that are false;
    the same question gets the same answer all day. Whether something given was right is always told truly.
    """

    actions: Tuple[str, ...] = ACTIONS
    SLIP, IN_CUPBOARD, LEFT_OUT = HomeWorld.SLIP, HomeWorld.IN_CUPBOARD, HomeWorld.LEFT_OUT
    THINGS = 12

    def __init__(self, seed: int, *, tools: bool = True, person: bool = True, notebook: bool = True,
                 broken: Collection[str] = (), wrong: float = 0.0, senses: Optional[EmbodiedWorld] = None,
                 pages: Optional[Notebook] = None):
        """`pages` is what is written in the notebook, by the brain itself for instance."""
        self.seed = seed
        self.tools, self.person, self.notebook, self.broken, self.wrong = tools, person, notebook, frozenset(broken), wrong
        self.pages = pages if pages is not None else Notebook()
        self.senses = senses if senses is not None else EmbodiedWorld(seed)
        plan = HomeWorld(seed, rows=3, columns=4, cupboards=4, locked=2)
        self.n_places, self.doors, self.route = plan.n_places, plan.doors, plan.route
        self.dials = Workbench(seed).dials
        self.rng = np.random.default_rng(seed + 140_000)
        self._place_furniture()
        self.new_day()

    def _place_furniture(self) -> None:
        rooms = [int(r) for r in self.rng.permutation(self.n_places)]
        self.furniture: Tuple[Tuple[str, int], ...] = tuple(zip((STOVE, FREEZER, SINK, *[CUPBOARD] * 4), rooms))
        self.cupboards = tuple(p for kind, p in self.furniture if kind == CUPBOARD)
        self.locked = frozenset(self.cupboards[:2])

    # -- Other versions of it ----------------------------------------------------

    def copy(self, seed: int) -> "LivingHome":
        """The same home on another day, with its own chance events."""
        twin = copy.copy(self)
        twin.pages = copy.deepcopy(self.pages)
        twin.rng = np.random.default_rng(seed + 145_000)
        twin.new_day()
        return twin

    def with_help(self, **changes) -> "LivingHome":
        """The same home with other help, such as `with_help(tools=False)`; the same tasks can be begun in both."""
        twin = copy.copy(self)
        twin.pages = copy.deepcopy(self.pages)
        for name, value in changes.items():
            if name not in ("tools", "person", "notebook", "broken", "wrong"):
                raise ValueError(f"no such help: {name}")
            setattr(twin, name, frozenset(value) if name == "broken" else value)
        twin.rng = np.random.default_rng(self.seed + 147_000)
        twin.new_day()
        return twin

    def rearranged(self, seed: int) -> "LivingHome":
        """The same rooms and doors, with all furniture somewhere else."""
        twin = self.copy(seed)
        old = dict(enumerate(p for _, p in self.furniture))
        while any(old[i] == p for i, (_, p) in enumerate(twin.furniture)):
            twin._place_furniture()
        twin.new_day()
        return twin

    # -- Days and tasks ----------------------------------------------------------

    def new_day(self) -> Sensed:
        """A day with nothing to be done. Some of the things have names that only the person knows."""
        return self._start(None, self.rng)

    def begin(self, kind: str, seed: int) -> Sensed:
        """A new day with a task. It is the same for the same seed, whatever happened before and whatever help there is."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind of task {kind!r}; known: {', '.join(KINDS)}")
        return self._start(kind, np.random.default_rng((self.seed, KINDS.index(kind), seed, 150_000)))

    def _start(self, kind: Optional[str], rng: np.random.Generator) -> Sensed:
        self.rng = rng
        self.steps, self.done = 0, None              # done: None while it lasts, then whether it was right
        self.shut: Set[int] = set(self.cupboards)
        self.spoilt: Set[str] = set()
        self.held: Optional[int] = None
        self.place = int(rng.integers(self.n_places))
        self._answers: Dict[Tuple, Tuple[str, ...]] = {}
        for name in getattr(self, "_new_names", ()):
            self.pages.tear_out(name)
        while not self._scatter(kind, rng):
            pass
        # Whether there is help must not change anything else, so it is taken away only now
        self.things = {
            i: t for i, t in self.things.items()
            if not (t.kind in HOME_TOOLS and not self.tools or t.kind == NOTEBOOK and not self.notebook)
        }
        return self._sensed()

    def _scatter(self, kind: Optional[str], rng: np.random.Generator) -> bool:
        """Put things about and think of a task; False if there is none for such a day."""
        self._strange = BigWorld(NEW_THINGS, seed=int(rng.integers(2 ** 31)), family_size=1)
        self._new_names = tuple(self._strange.core_concepts)
        loose: List[Thing] = []

        def add(name: str, state: State, place: Optional[int] = None, may_be_inside: bool = True) -> Thing:
            inside = place is None and may_be_inside and rng.random() < self.IN_CUPBOARD
            place = place if place is not None else int(rng.choice(self.cupboards)) if inside else int(rng.integers(self.n_places))
            loose.append(Thing(name, state, {m: float(rng.normal(0, FOOLED)) for m in MEASURED}, place, bool(inside)))
            return loose[-1]

        word = alike = None
        if kind == "measure":
            word = str(rng.choice([w for w, (s, i, _) in WORDS.items() if (s, i) in MEASURED]))
            sense, index, direction = WORDS[word]
            alike = str(rng.choice([c for c in LOOSE_THINGS if not hurts(_usual(c)) and 0.25 <= _usual(c)[sense][index] <= 0.8]))
            middle = _usual(alike)[sense][index]
            for rank in rng.permutation(LOOK_ALIKES):
                state = _usual(alike)
                state[sense][index] = middle + direction * APART * (rank - (LOOK_ALIKES - 1) / 2)
                twin = add(alike, state, may_be_inside=False)
                if rank == LOOK_ALIKES - 1:
                    self.wanted: Optional[Thing] = twin
        if alike != COIN:
            add(COIN, _usual(COIN), may_be_inside=False)
        others = [c for c in LOOSE_THINGS if c not in (COIN, alike)]
        for name in rng.choice(others, self.THINGS - len(loose), replace=False):
            state = _usual(str(name))
            if rng.random() < self.LEFT_OUT:
                state["touch"][0] = rng.uniform(0.05, 0.9)
            add(str(name), state)
        if kind in (None, "ask", "look_up"):         # each in a room of its own
            for name, place in zip(self._new_names, rng.permutation(self.n_places)):
                state = _as_state(self._strange.specs[name])
                state["touch"][[0, 5]] = np.minimum(state["touch"][[0, 5]], 0.9)
                add(name, state, int(place)).inside = bool(place in self.cupboards and rng.random() < 0.5)
        for name in (*HOME_TOOLS, NOTEBOOK):
            add(name, _as_state(_FURNISHINGS.specs[name]), may_be_inside=False)

        nothing: State = {}
        fixed = [Thing(k, nothing, {}, p, fixed=True) for k, p in self.furniture]
        fixed.append(Thing(PERSON, nothing, {}, int(rng.integers(self.n_places)), fixed=True))
        self.things: Dict[int, Thing] = dict(enumerate(fixed + [loose[i] for i in rng.permutation(len(loose))]))

        self.task: Optional[Task] = None
        if kind == "measure":
            self.task = Task(kind, f"bring me the {alike} that is {word} than the others .", BUDGET, compare=(word, alike))
        elif kind in ("ask", "look_up"):
            name = str(rng.choice(self._new_names))
            self.wanted = next(t for t in loose if t.kind == name)
            self.task = Task(kind, f"bring me the {name} .", BUDGET, named=name)
        elif kind is not None:
            goal = self._think_of_a_goal({"fetch": 0, "change": 1, "two_changes": 2}[kind], loose, rng)
            if goal is None:
                return False
            self.wanted = None
            self.task = Task(kind, in_words(goal), BUDGET, goal=goal)
        else:
            self.wanted = None
        if kind == "look_up":
            for name in self._new_names:
                s = self._strange.sample(name, rng=rng)
                self.pages.write(name, [{"image": s.image, "touch": s.touch, "taste": s.taste, "sound": s.sound}], by=PERSON)
        return True

    @staticmethod
    def _think_of_a_goal(n_events: int, loose: Sequence[Thing], rng: np.random.Generator) -> Optional[Goal]:
        """Something that takes exactly so many events, whichever thing is used."""
        usable = [t for t in loose if t.kind in CONCEPT_SPECS and not hurts(t.state)]
        within = {id(t): _reachable(t.state, n_events) for t in usable}
        by_name = rng.random() < 0.4              # decided first, since such goals are easier to come up with
        for _ in range(200):
            t = usable[rng.integers(len(usable))]
            ends = [s for events, s in within[id(t)] if len(events) == n_events]
            state = ends[rng.integers(len(ends))]
            true = [q for q in QUALITIES if _is(state, q, plainly=True)]
            n = 0 if by_name and not n_events else int(rng.integers(1, 3))
            if len(true) < n:
                continue
            chosen = [str(q) for q in rng.choice(true, n, replace=False)]
            warmth = next((q for q in chosen if q in WARMTH_WORDS), None)
            plain = tuple(q for q in chosen if q not in WARMTH_WORDS)
            avoid = None
            if not by_name and not n_events and rng.random() < 0.3:
                avoid = str(rng.choice([q for q in QUALITIES if not _is(state, q)]))
            sense = "touch" if not plain else {"sound": "listen"}.get(QUALITIES[plain[0]][0], QUALITIES[plain[0]][0])
            goal = Goal(sense, plain, warmth, avoid, t.kind if by_name else None)
            if n_events == 0:
                fitting = sum(fits(o.kind, o.state, goal) for o in loose)
                if fitting > 2 or avoid and fitting == sum(
                        fits(o.kind, o.state, Goal(sense, plain, warmth)) for o in loose):
                    continue                  # too easy to hit by chance, or what to avoid makes no difference
            elif any(len(events) < n_events and fits(o.kind, s, goal) for o in usable for events, s in within[id(o)]):
                continue
            return goal
        return None

    # -- What can be sensed ------------------------------------------------------

    def kind_of(self, thing: int) -> str:
        return self.things[thing].kind

    def state_of(self, thing: int) -> State:
        return self.things[thing].state

    def lid(self, place: int) -> str:
        return "open" if place not in self.shut else "locked" if place in self.locked else "shut"

    def in_view(self) -> List[int]:
        """Everything that can be seen from here, with what is in the hand."""
        return [
            i for i, t in self.things.items()
            if i == self.held or t.place == self.place and not (t.inside and t.place in self.shut)
        ]

    def _looks_like(self, t: Thing) -> Tuple[EmbodiedWorld, str]:
        if t.kind in self._new_names:
            return self._strange, t.kind
        if t.kind == CUPBOARD:
            return _FURNISHINGS, f"{CUPBOARD}.{self.lid(t.place)}"
        return (self.senses if t.kind in CONCEPT_SPECS else _FURNISHINGS), t.kind

    def _feel(self, thing: Thing, senses: Sequence[str]) -> Dict[str, np.ndarray]:
        felt = {}
        for sense in senses:
            seems = np.array(thing.state[sense], dtype=np.float32)
            for (s, index), off in thing.seems_off.items():
                if s == sense:
                    seems[index] += off
            felt[sense] = np.clip(seems + self.rng.normal(0, NOISE, seems.shape), 0, 1).astype(np.float32)
        return felt

    def _sensed(self, senses: Sequence[str] = (), **more) -> Sensed:
        view = self.in_view()
        return Sensed(
            self.place, _Views({i: self._looks_like(self.things[i]) for i in view}, int(self.rng.integers(2 ** 31))), self.held,
            None if self.held is None else self._feel(self.things[self.held], ("touch", *senses)),
            lids={i: self.lid(self.place) for i in view if self.things[i].kind == CUPBOARD}, **more)

    def look(self) -> Sensed:
        """The same moment again, without doing anything."""
        return self._sensed()

    # -- Acting ------------------------------------------------------------------

    def _step(self) -> None:
        self.steps += 1
        if self.task is not None and self.done is None and self.steps >= self.task.budget:
            self.done = False

    def act(self, act: Act) -> Sensed:
        """`thing` is what is held if left out. What makes no sense does nothing, and so do slips."""
        if act.name not in ACTIONS:
            raise ValueError(f"unknown action {act.name!r}")
        sensed = self._act(act) if self.rng.random() >= self.SLIP else self._sensed()
        self._step()
        return sensed

    def _act(self, act: Act) -> Sensed:
        view = self.in_view()
        held = self.things[self.held] if self.held is not None else None
        name, thing = act.name, act.thing if act.thing is not None else self.held
        if name in _STEP:
            self.place = self.doors.get((self.place, name), self.place)
        elif name == "grab":
            if held is None and thing in view and not self.things[thing].fixed:
                if hurts(self.things[thing].state):
                    return self._sensed(hurt=True)        # and it is let go at once
                self.held, self.things[thing].place, self.things[thing].inside = thing, None, False
        elif name == "open":
            if self.place not in self.locked or held is not None and held.kind == COIN:
                self.shut.discard(self.place)
        elif name == "read":
            if any(self.things[i].kind == NOTEBOOK for i in view if act.using in (None, i)):
                return self._sensed(notes=self.pages)
        elif name == "use":
            return self._use(thing, act.using, view)
        elif held is None or thing != self.held:
            pass                                          # the rest is done with what is in the hand
        elif name in ("put", "drop"):
            if name == "drop":
                held.state = happen(held.state, "drop")
                if held.kind == FRAGILE:
                    self.spoilt.add(FRAGILE)
            self._let_go()
        elif name in ("taste", "listen"):
            return self._sensed(("taste" if name == "taste" else "sound",))
        elif name == "give" and any(self.things[i].kind == PERSON for i in view):
            right = self._is_right(self.held)
            self._let_go()
            if self.task is not None and self.done is None:
                self.done = right
            return self._sensed(heard=tuple(("thank you ." if right else "that is not what i want .").split()))
        return self._sensed()

    def _let_go(self) -> None:
        self.things[self.held].place, self.held = self.place, None

    def _use(self, thing: Optional[int], using: Optional[int], view: Collection[int]) -> Sensed:
        if thing not in view or using not in view or thing == using or self.things[thing].fixed:
            return self._sensed()
        it, tool = self.things[thing], self.things[using].kind
        if tool in DOES and thing == self.held:
            it.state = happen(it.state, DOES[tool])
        elif tool in HOME_TOOLS and self.held in (thing, using):
            return self._sensed(dial=self._read_dial(tool, it))
        return self._sensed()

    def _read_dial(self, tool: str, thing: Thing) -> float:
        measured, dial = TOOLS[tool], self.dials[tool]
        shown = self.rng.random()
        if measured is not None and tool not in self.broken and tool not in self.spoilt:
            sense, index = measured
            shown = dial.lowest + (dial.highest - dial.lowest) * float(thing.state[sense][index]) ** dial.bend
        return float(np.clip(shown + self.rng.normal(0, 0.008), 0, 1))

    def _is_right(self, thing: int) -> bool:
        if self.task is None:
            return True
        it = self.things[thing]
        return it is self.wanted if self.task.goal is None else fits(it.kind, it.state, self.task.goal)

    # -- The person --------------------------------------------------------------

    def ask(self, words: Sequence[str] | str, about: Optional[int] = None) -> Sensed:
        """
        Questions that are understood, if the person is in the same room:

          "what is this ?"          names what is pointed at (`about`) or held: "it is a bread ."
          "where is the stove ?"    the way from here: "go north then east .", "... it is in the cupboard ."
          "is it wet ?"             "yes .", "no ."
          "what do you want ?"      says the task again

        Nobody there, or somebody who does not answer: `heard` is empty.
        """
        said = " ".join(words.split() if isinstance(words, str) else words).lower().strip(" ?.")
        there = any(self.things[i].kind == PERSON for i in self.in_view())
        heard = self._answer(said, about if about is not None else self.held) if there and self.person else ""
        self._step()
        return self._sensed(heard=tuple(heard.split()))

    def _answer(self, said: str, about: Optional[int]) -> str:
        if said == "what do you want":
            return self.task.words if self.task else "nothing ."
        if about is not None and about not in self.in_view():
            about = None
        if re.fullmatch(r"what is (this|that|it)", said):
            if about is None:
                return "what do you mean ?"
            kind = self.things[about].kind
            if not self._knows(kind):
                return "i do not know ."
            names = sorted({t.kind for t in self.things.values()} - {kind})
            return self._maybe_wrong(("name", about), f"it is a {kind} .", [f"it is a {n} ." for n in names if self._knows(n)])
        if match := re.fullmatch(r"is (?:it|this|that) (\w+)", said):
            if about is None or match[1] not in QUALITIES or not self.things[about].state:
                return "i do not know ."
            answers = ["no .", "yes ."]
            true = _is(self.things[about].state, match[1])
            return self._maybe_wrong((match[1], about, true), answers[true], [answers[not true]])
        if match := re.fullmatch(r"where is (?:the|a|an|my) (\w+)", said):
            name = match[1]
            if self.held is not None and self.things[self.held].kind == name:
                return "you have it ."
            places = [(len(self.route(self.place, t.place)), t.place, t.inside) for t in self.things.values() if t.kind == name and t.place is not None]
            if not places or not self._knows(name):
                return "i do not know ."
            _, place, inside = min(places)
            others = [self._way(p) for p in range(self.n_places) if p != place]
            return self._maybe_wrong(("where", name, self.place, place, inside),
                                     self._way(place) + (" it is in the cupboard ." if inside else ""), others)
        return "i do not understand ."

    def _knows(self, name: str) -> bool:
        return not (name in self._new_names and self.task is not None and self.task.kind == "look_up")

    def _way(self, place: int) -> str:
        way = self.route(self.place, place)
        return f"go {' then '.join(way)} ." if way else "it is here ."

    def _maybe_wrong(self, question: Tuple, true: str, false: Sequence[str]) -> str:
        if question not in self._answers:
            lies = self.rng.random() < self.wrong
            self._answers[question] = str(self.rng.choice(list(false))) if lies and len(false) else true
        return self._answers[question]


def _as_state(spec: ConceptSpec) -> State:
    return {s: np.array(getattr(spec, s), dtype=np.float32) for s in ("touch", "taste", "sound")}


def _usual(kind: str) -> State:
    return _as_state(CONCEPT_SPECS[kind])


def _reachable(state: State, n_events: int) -> List[Tuple[Tuple[str, ...], State]]:
    """All that can be made of it with up to `n_events` events, as long as it can be held in between."""
    found = [((), state)]
    for events, s in found:
        if len(events) < n_events:
            found += [((*events, e), after) for e in EVENTS if not hurts(after := happen(s, e))]
    return found


# -- Upper and lower limits ------------------------------------------------------


def act_at_random(home: LivingHome, rng: np.random.Generator) -> bool:
    """Lower limit: any act, on anything in view, until the task is over."""
    while home.done is None:
        view = home.in_view()
        home.act(Act(str(rng.choice(ACTIONS)), int(rng.choice(view)) if view else None, int(rng.choice(view)) if view else None))
    return home.done


def give_anything(home: LivingHome, rng: np.random.Generator) -> bool:
    """Knows its way about, but not what is wanted: gives whichever thing."""
    plan = KnowsAll(home)
    things = [i for i, t in home.things.items() if not t.fixed and not hurts(t.state)]
    return plan.bring(int(rng.choice(things)))


class _Over(Exception):
    pass


class KnowsAll:
    """
    Upper limit: a plan written by hand that knows the home, what and where everything is, and what
    events do. Two things it gets from the help in the home, as the brain must: which of the
    look-alikes is meant, and what the new names stand for. Without that help it goes by its senses
    or guesses. It checks a tool by reading it twice, and a person by looking whether anything new
    is where they said.
    """

    def __init__(self, home: LivingHome, seed: int = 0):
        self.home, self.rng = home, np.random.default_rng(seed + 160_000)

    def run(self) -> bool:
        task = self.home.task
        try:
            if task.goal is not None:
                thing, events = self._cheapest(task.goal)
            else:
                thing, events = {"measure": self._measure, "ask": self._ask, "look_up": self._look_up}[task.kind](), ()
        except _Over:
            return False
        return self.bring(thing, events)

    def bring(self, thing: int, events: Sequence[str] = ()) -> bool:
        home = self.home
        try:
            self._get(thing)
            for event in events:
                self._cause(event, thing)
            self._go(self._find(PERSON))
            self._until(lambda: Act("give"), lambda s: home.done is not None)
        except _Over:
            pass
        return bool(home.done)

    # Small steps

    def _until(self, act: Callable[[], Act], worked: Callable[[Sensed], bool]) -> Sensed:
        while True:
            if self.home.done is not None:
                raise _Over
            sensed = self.home.act(act())
            if worked(sensed):
                return sensed

    def _find(self, kind: str) -> int:
        return next(i for i, t in self.home.things.items() if t.kind == kind)

    def _there(self, kind: str) -> bool:
        return any(t.kind == kind for t in self.home.things.values())

    def _far(self, start: int, thing: int) -> int:
        place = self.home.things[thing].place
        return len(self.home.route(start, self.home.place if place is None else place))

    def _go(self, thing: int) -> None:
        home, place = self.home, self.home.things[thing].place
        if place is not None and place != home.place:
            self._until(lambda: Act(home.route(home.place, place)[0]), lambda s: s.place == place)

    def _get(self, thing: int) -> None:
        home, it = self.home, self.home.things[thing]
        if home.held == thing:
            return
        if it.inside and it.place in home.shut:
            if it.place in home.locked:
                coins = [i for i, t in home.things.items() if t.kind == COIN]
                self._get(min(coins, key=lambda i: self._far(home.place, i)))
            self._go(thing)
            self._until(lambda: Act("open"), lambda s: home.place not in home.shut)
        if home.held is not None:
            self._until(lambda: Act("put"), lambda s: s.held is None)
        self._go(thing)
        self._until(lambda: Act("grab", thing), lambda s: s.held == thing)

    def _cause(self, event: str, thing: int) -> None:
        if event == "drop":
            self._until(lambda: Act("drop"), lambda s: s.held is None)
            self._until(lambda: Act("grab", thing), lambda s: s.held == thing)
            return
        device = self._find(next(k for k, e in DOES.items() if e == event))
        self._go(device)
        before = self.home.state_of(thing)
        self._until(lambda: Act("use", thing, device), lambda s: self.home.state_of(thing) is not before)

    def _cheapest(self, goal: Goal) -> Tuple[int, Tuple[str, ...]]:
        """The thing and the events that take the least walking."""
        home, best = self.home, None
        for i, t in home.things.items():
            if t.kind not in CONCEPT_SPECS or hurts(t.state):
                continue
            for events, state in _reachable(t.state, 2):
                if fits(t.kind, state, goal):
                    far, place = self._far(home.place, i), t.place
                    if t.inside and t.place in home.locked:
                        coin = self._find(COIN)
                        far = self._far(home.place, coin) + self._far(home.things[coin].place, i) + 4
                    for event in events:
                        if event != "drop":
                            device = self._find(next(k for k, e in DOES.items() if e == event))
                            far, place = far + self._far(place, device), home.things[device].place
                    far += self._far(place, self._find(PERSON)) + 2 * len(events)
                    if best is None or far < best[0]:
                        best = far, i, events
        return best[1:]

    # What only help can tell

    def _round(self, things: Sequence[int]) -> Iterator[int]:
        left = list(things)
        while left:
            nearest = min(left, key=lambda i: self._far(self.home.place, i))
            left.remove(nearest)
            yield nearest

    def _measure(self) -> int:
        home = self.home
        word, kind = home.task.compare
        sense, index, direction = WORDS[word]
        alike = [i for i, t in home.things.items() if t.kind == kind]
        tool = next(k for k in HOME_TOOLS if TOOLS[k] == (sense, index))
        if self._there(tool):
            instrument, dial, shown = self._find(tool), home.dials[tool], {}
            self._get(instrument)
            for i in self._round(alike):
                self._go(i)
                twice = [self._until(lambda: Act("use", i, instrument), lambda s: s.dial is not None).dial for _ in range(2)]
                if abs(twice[0] - twice[1]) > 0.05:
                    break                             # it does not work
                shown[i] = direction * np.sign(dial.highest - dial.lowest) * np.mean(twice)
            else:
                return max(shown, key=shown.get)
        seemed = {}
        for i in self._round(alike):
            self._get(i)
            act, wanted = (Act("listen"), "sound") if sense == "sound" else (Act("grab", i), "touch")
            seemed[i] = direction * self._until(lambda: act, lambda s: s.felt is not None and wanted in s.felt).felt[wanted][index]
        return max(seemed, key=seemed.get)

    def _new_things(self) -> List[int]:
        return [i for i, t in self.home.things.items() if t.kind in self.home._new_names]

    def _guess(self) -> int:
        return int(self.rng.choice(self._new_things()))

    def _ask(self) -> int:
        home = self.home
        self._go(self._find(PERSON))
        heard = home.ask(f"where is the {home.task.named} ?").heard
        if not heard:
            return self._guess()
        place = home.place
        for word in heard:
            if word in _STEP:
                place = home.doors[place, word]
        return next((i for i in self._new_things() if home.things[i].place == place), None) or self._guess()

    def _look_up(self) -> int:
        home = self.home
        if not self._there(NOTEBOOK):
            return self._guess()
        self._go(self._find(NOTEBOOK))
        page = self._until(lambda: Act("read"), lambda s: s.notes is not None).notes.page(home.task.named)
        return min(self._new_things(), key=lambda i: np.abs(home.state_of(i)["touch"] - page.sketches[0]["touch"]).sum())


# -- Measuring the limits --------------------------------------------------------


def limits(seeds: Sequence[int], tasks: int = 25) -> Dict[str, Dict[str, float]]:
    """Share of tasks done on every kind of task: by the plan, without or with bad help, and by random acts."""
    ways: Dict[str, Tuple[Dict, Collection[str]]] = {
        "plan": ({}, KINDS),
        "plan_without_help": (dict(tools=False, person=False, notebook=False), KINDS),
        "plan_broken_tools": (dict(broken=HOME_TOOLS), ("measure",)),
        "plan_person_wrong_quarter": (dict(wrong=0.25), ("ask",)),
        "anything": ({}, KINDS),
        "random": ({}, KINDS),
    }
    out: Dict[str, Dict[str, float]] = {}
    for way, (help_, kinds) in ways.items():
        for kind in kinds:
            right, steps = [], []
            for seed in seeds:
                home = LivingHome(seed).with_help(**help_)
                for n in range(tasks):
                    home.begin(kind, n)
                    rng = np.random.default_rng((seed, n))
                    right.append({"random": act_at_random, "anything": give_anything}[way](home, rng)
                                 if way in ("random", "anything") else KnowsAll(home, n).run())
                    steps.append(home.steps)
            row = out.setdefault(kind, {})
            row[way] = float(np.mean(right))
            if way == "plan":
                row["plan_steps"], row["plan_steps_most"] = float(np.mean(steps)), int(max(steps))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="How a plan that knows everything, and random acts, do in the living home")
    parser.add_argument("--final", action="store_true", help="seeds 1001-1008 instead of the tuning seeds 1-4")
    parser.add_argument("--tasks", type=int, default=25, help="of each kind, per home")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    seeds = list(range(1001, 1009)) if args.final else [1, 2, 3, 4]
    found = limits(seeds, args.tasks)
    for kind, row in found.items():
        print(f"{kind:12s}" + "".join(f"  {k} {v:.0%}" if not k.startswith("plan_steps") else f"  {k} {v:.0f}" for k, v in row.items()))
    if args.out:
        args.out.write_text(json.dumps({"seeds": seeds, "tasks_per_kind": args.tasks, "limits": found}, indent=1) + "\n")


if __name__ == "__main__":
    main()
