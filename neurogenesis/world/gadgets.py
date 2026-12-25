"""
A living home with tools that nobody has ever told the brain about.

`GadgetHome` is a `LivingHome` with a few more things lying about, the same ones every day, wherever they were
left that morning. They look like nothing the brain knows, and just like the new things that turn up for one day only.

  doers    change what they are used on: one makes things sweet, one smooth ... (`DOERS`)
  meters   have a dial for something that no tool of a `LivingHome` measures, and about which hands and tongues
           are off here as they are about warmth (`METERS`); the dial has a scale of its own and may run backwards
  opener   in the hand, it opens locked cupboards. The coin that does so elsewhere fits no lock here
  toys     do nothing at all, or have a dial that shows anything

They work like the tools of the home: one of the two things in the hand, the other in view. Which ones a home has,
what they look like and what they are called depends on its seed. There are two sets of doers and meters: PRACTICE to
build with, and FINAL, which share no effect with them, for reporting. FRESH doers share no effect with either; they are for
scoring all pieces of a round together (`joined_round_benchmark`). Every home has one opener.

Four more kinds of errands, none of which the old tools and furniture are enough for:

  gadget       "bring me a bread that is sweet ."               one use of one doer
  gadget_two   "bring me something smooth and cold ."           a doer, and one more thing to be done
  gauge        "bring me the apple that is harder than the others ."
  reach        "bring me a bread ."                             the only one is in a locked cupboard

What the things in here really are (`gadgets`, `DOERS`, `METERS`) is for the world and for marking, never for the brain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.shared.interfaces import Act, Sensed
from neurogenesis.world.big_world import BigWorld
from neurogenesis.world.events import EVENTS, State, happen
from neurogenesis.world.home_world import COIN, LOOSE_THINGS, WARMTH_WORDS, Goal
from neurogenesis.world.living_home import (
    APART, BUDGET, FOOLED, KINDS, LOOK_ALIKES, QUALITIES, LivingHome, Task, Thing, _as_state, _is, _usual, fits, hurts, in_words)
from neurogenesis.world.sensory_world import CONCEPT_SPECS, EmbodiedWorld
from neurogenesis.world.workbench import WORDS, Dial

NEW_KINDS: Tuple[str, ...] = ("gadget", "gadget_two", "gauge", "reach")


@dataclass(frozen=True)
class Doer:
    """`sets` holds (sense, index, level); only things that are `on` (sense, index, at least, at most) are changed."""
    sets: Tuple[Tuple[str, int, float], ...]
    on: Tuple[str, int, float, float] = ("touch", 1, 0.0, 1.0)

    def __call__(self, state: State) -> State:
        sense, index, least, most = self.on
        out = {s: np.array(v, np.float32) for s, v in state.items()}
        if least <= state[sense][index] <= most:
            for s, i, level in self.sets:
                out[s][i] = level
        return out


DOERS: Dict[str, Dict[str, Doer]] = {
    "practice": {
        "sweetener": Doer((("taste", 0, 0.92),)), "pepper": Doer((("taste", 5, 0.92),)),
        "plane": Doer((("touch", 2, 0.05), ("touch", 5, 0.04))),
        "towel": Doer((("touch", 3, 0.05),), on=("sound", 5, 0.0, 0.7)),            # but it does not dry a liquid
        "bell": Doer((("sound", 0, 0.92),)),
    },
    "final": {
        "salt": Doer((("taste", 2, 0.92),)), "lemon": Doer((("taste", 1, 0.92),)),
        "masher": Doer((("touch", 1, 0.06), ("sound", 2, 0.06))),
        "rasp": Doer((("touch", 2, 0.93),), on=("touch", 1, 0.45, 1.0)),             # soft things only give way
        "whetstone": Doer((("touch", 5, 0.90),), on=("touch", 1, 0.55, 1.0)),
        "muffler": Doer((("sound", 0, 0.06),)),
    },
    "fresh": {
        "bitters": Doer((("taste", 3, 0.92),)), "broth": Doer((("taste", 4, 0.92),)),
        "starch": Doer((("touch", 1, 0.90),), on=("sound", 5, 0.0, 0.7)),            # but no liquid gets hard
        "crisper": Doer((("sound", 2, 0.92),), on=("touch", 3, 0.0, 0.5)),           # wet things stay limp
        "kiln": Doer((("touch", 1, 0.90), ("sound", 2, 0.90)), on=("touch", 1, 0.0, 0.5)),
    },
}
METERS: Dict[str, Dict[str, Tuple[str, int]]] = {
    "practice": {"presser": ("touch", 1), "sugar_gauge": ("taste", 0)},
    "final": {"stroker": ("touch", 2), "salt_gauge": ("taste", 2)},
    "fresh": {"stroker": ("touch", 2), "salt_gauge": ("taste", 2)},       # people have no words for comparing anything else
}
N_DOERS, STILL_TOYS, DIAL_TOYS = 4, 2, 1
OPENER, STILL, ANY_DIAL = "opener", "still", "any_dial"


@dataclass(frozen=True)
class Gadget:
    """One of them, as it really is. `sort` is a name in DOERS or METERS, or OPENER, STILL or ANY_DIAL."""
    name: str
    sort: str
    does: Optional[Doer] = None
    measures: Optional[Tuple[str, int]] = None
    dial: Optional[Dial] = None


class GadgetHome(LivingHome):
    """`gadgets_there=False` takes them away, `broken_gadgets` is what does nothing, or shows anything, by name; both through `with_help`."""

    def __init__(self, seed: int, which: str = "practice", **more):
        rng = np.random.default_rng(seed + 310_000)
        self._shelf = BigWorld(N_DOERS + len(METERS[which]) + 1 + STILL_TOYS + DIAL_TOYS, seed=seed + 320_000, family_size=1)
        chosen = [str(k) for k in rng.choice(sorted(DOERS[which]), N_DOERS, replace=False)]
        sorts = [*chosen, *METERS[which], OPENER, *[STILL] * STILL_TOYS, *[ANY_DIAL] * DIAL_TOYS]
        self.gadgets: Dict[str, Gadget] = {}
        for name, k in zip(self._shelf.core_concepts, rng.permutation(len(sorts))):
            sort = sorts[k]
            low, high = rng.uniform(0.0, 0.25), rng.uniform(0.75, 1.0)
            dial = Dial(*((low, high) if rng.random() < 0.5 else (high, low)), float(rng.uniform(0.6, 1.6)))
            measures = METERS[which].get(sort)
            self.gadgets[name] = Gadget(name, sort, DOERS[which].get(sort), measures, dial if measures or sort == ANY_DIAL else None)
        self._fools = tuple(METERS[which].values())
        self.gadgets_there, self.broken_gadgets = True, frozenset()
        super().__init__(seed, **more)

    def with_help(self, *, gadgets_there: Optional[bool] = None, broken_gadgets: Optional[Collection[str]] = None, **changes) -> "GadgetHome":
        twin = super().with_help(**changes)
        if gadgets_there is not None:
            twin.gadgets_there = gadgets_there
        if broken_gadgets is not None:
            twin.broken_gadgets = frozenset(broken_gadgets)
        twin.new_day()
        return twin

    def begin(self, kind: str, seed: int) -> Sensed:
        if kind in KINDS:
            return super().begin(kind, seed)
        return self._start(kind, np.random.default_rng((self.seed, NEW_KINDS.index(kind), seed, 330_000)))

    def _start(self, kind: Optional[str], rng: np.random.Generator) -> Sensed:
        super()._start(kind, rng)
        if not self.gadgets_there:                       # only now, so that nothing else is any different without them
            self.things = {i: t for i, t in self.things.items() if t.kind not in self.gadgets}
        return self._sensed()

    # -- What there is, and what is asked for ------------------------------------------

    def _scatter(self, kind: Optional[str], rng: np.random.Generator) -> bool:
        if not super()._scatter(kind if kind in KINDS else None, rng):
            return False
        fixed = [t for t in self.things.values() if t.fixed]
        loose = [t for t in self.things.values() if not t.fixed]
        if kind == "gauge":
            loose = self._look_alikes(loose, rng)
        for name in self.gadgets:
            state = _as_state(self._shelf.specs[name])
            state["touch"][[0, 5]] = np.minimum(state["touch"][[0, 5]], 0.6)
            loose.append(Thing(name, state, {}, int(rng.integers(self.n_places))))
        if kind == "reach":
            it = loose[rng.choice([i for i, t in enumerate(loose) if t.kind in CONCEPT_SPECS and t.kind != COIN and not hurts(t.state)])]
            it.place, it.inside = int(rng.choice(sorted(self.locked))), True
            goal = Goal("touch", (), thing=it.kind)
            self.task = Task(kind, in_words(goal), BUDGET, goal=goal)
        for t in loose:
            t.seems_off = {**t.seems_off, **{m: float(rng.normal(0, FOOLED)) for m in self._fools}}
        self.things = dict(enumerate(fixed + [loose[i] for i in rng.permutation(len(loose))]))
        if kind in ("gadget", "gadget_two"):
            goal = self._goal_for_gadgets(1 + (kind == "gadget_two"), loose, rng)
            if goal is None:
                return False
            self.task = Task(kind, in_words(goal), BUDGET, goal=goal)
        return True

    def _look_alikes(self, loose: List[Thing], rng: np.random.Generator) -> List[Thing]:
        """As for "measure", in something that one of the new meters shows."""
        word = str(rng.choice([w for w, (s, i, _) in WORDS.items() if (s, i) in self._fools]))
        sense, index, direction = WORDS[word]
        alike = str(rng.choice([c for c in LOOSE_THINGS if not hurts(_usual(c)) and 0.25 <= _usual(c)[sense][index] <= 0.8]))
        loose, middle = [t for t in loose if t.kind != alike], _usual(alike)[sense][index]
        for rank in rng.permutation(LOOK_ALIKES):
            state = _usual(alike)
            state[sense][index] = middle + direction * APART * (rank - (LOOK_ALIKES - 1) / 2)
            twin = Thing(alike, state, {m: float(rng.normal(0, FOOLED)) for m in (("touch", 0), ("touch", 4), ("sound", 0))}, int(rng.integers(self.n_places)))
            loose.append(twin)
            if rank == LOOK_ALIKES - 1:
                self.wanted = twin
        self.task = Task("gauge", f"bring me the {alike} that is {word} than the others .", BUDGET, compare=(word, alike))
        return loose

    def _after(self, state: State, n: int, gadgets: bool) -> List[Tuple[Tuple[str, ...], State]]:
        """All that can be made of it with up to n events, with or without the new doers."""
        does = {e: (lambda s, e=e: happen(s, e)) for e in EVENTS}
        if gadgets:
            does.update({g.name: g.does for g in self.gadgets.values() if g.does is not None})
        found = [((), state)]
        for events, s in found:
            if len(events) < n:
                found += [((*events, e), after) for e, do in does.items() if not hurts(after := do(s))]
        return found

    def _goal_for_gadgets(self, n: int, loose: Sequence[Thing], rng: np.random.Generator) -> Optional[Goal]:
        """Something that takes a doer and exactly n events, and that no two events without a doer bring about."""
        usable = [t for t in loose if t.kind in CONCEPT_SPECS and not hurts(t.state)]
        easy = [(t.kind, s) for t in loose for gadgets, most in ((False, 2), (True, n - 1)) for _, s in self._after(t.state, most, gadgets)]
        within = {id(t): [(e, s) for e, s in self._after(t.state, n, True) if len(e) == n and set(e) & set(self.gadgets)] for t in usable}
        by_name = rng.random() < 0.4
        for _ in range(200):
            t = usable[rng.integers(len(usable))]
            _, state = within[id(t)][rng.integers(len(within[id(t)]))]
            true = [q for q in QUALITIES if _is(state, q, plainly=True)]
            many = 1 + int(rng.integers(2)) if by_name else 2          # never one quality alone
            if len(true) < many:
                continue
            chosen = [str(q) for q in rng.choice(true, many, replace=False)]
            warmth = next((q for q in chosen if q in WARMTH_WORDS), None)
            goal = Goal("touch", tuple(q for q in chosen if q not in WARMTH_WORDS), warmth, None, t.kind if by_name else None)
            if not any(fits(kind, s, goal) for kind, s in easy):
                return goal
        return None

    # -- What they do --------------------------------------------------------------------

    def _looks_like(self, t: Thing) -> Tuple[EmbodiedWorld, str]:
        return (self._shelf, t.kind) if t.kind in self.gadgets else super()._looks_like(t)

    def _act(self, act: Act) -> Sensed:
        if act.name == "open" and self.place in self.locked:
            held = self.gadgets.get(self.things[self.held].kind) if self.held is not None else None
            if held is not None and held.sort == OPENER and held.name not in self.broken_gadgets:
                self.shut.discard(self.place)
            return self._sensed()
        return super()._act(act)

    def _use(self, thing: Optional[int], using: Optional[int], view: Collection[int]) -> Sensed:
        gadget = self.gadgets.get(self.things[using].kind) if using in view else None
        if gadget is None:
            return super()._use(thing, using, view)
        if thing not in view or thing == using or self.things[thing].fixed or self.held not in (thing, using):
            return self._sensed()
        it, works = self.things[thing], gadget.name not in self.broken_gadgets
        if gadget.does is not None and works:
            it.state = gadget.does(it.state)
        if gadget.dial is None:
            return self._sensed()
        shown = self.rng.random()
        if gadget.measures is not None and works:
            (sense, index), dial = gadget.measures, gadget.dial
            shown = dial.lowest + (dial.highest - dial.lowest) * float(it.state[sense][index]) ** dial.bend
        return self._sensed(dial=float(np.clip(shown + self.rng.normal(0, 0.008), 0, 1)))
