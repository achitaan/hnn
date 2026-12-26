"""
Somebody at home whom the brain can watch: they fetch things, heat them, try them and put them away.

What they do is written down here as plans that know the home. The brain never sees a plan. It gets
what changes in front of its eyes (`Doing.happening`), some of it overlooked, and a sentence with an
invented verb about one of the three things that were done one after the other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.world.home_world import COIN, COLD, HOT, LOOSE_THINGS, HomeWorld, is_harmful
from neurogenesis.world.verb_world import Happening, Participant, VerbWorld

SAFE_THINGS: Tuple[str, ...] = tuple(t for t in LOOSE_THINGS if not is_harmful(t))
PLACES: Tuple[str, ...] = ("stove", "freezer", "cupboard")
# Sentence for each of them; {t} is a thing, {p} a place, {v} the verb
SAID: Dict[str, str] = {
    "fetch": "{v} the {t}", "heat": "{v} the {t}", "cool": "{v} the {t}", "taste": "{v} the {t}", "listen": "{v} the {t}",
    "taste hot": "{v} the {t}", "bring": "{v} the {t} to the {p}", "open": "{v} the {p}",
}
DOINGS: Tuple[str, ...] = tuple(SAID)
# What can be seen to become of a thing or a cupboard, as the facts that the brain's own actions change
FACT_OF: Dict[str, Tuple[str, str]] = {
    "gets_held": ("thing", "held"), "put_down": ("thing", "here"), "gets_hot": ("warmth", "hot"), "gets_cold": ("warmth", "cold"),
    "tasted": ("sensed", "taste"), "listened_to": ("sensed", "listen"), "gets_opened": ("lid", "open"),
}
SIGHTS: Tuple[str, ...] = (*FACT_OF, "acts", "moves", "is_end", "is_place")


def rooms_of(world: HomeWorld, place: str) -> Tuple[int, ...]:
    return world.cupboards if place == "cupboard" else (getattr(world, place),)


def is_done(world: HomeWorld, doing: str, thing: Optional[int], place: Optional[str], sensed: Optional[str] = None) -> bool:
    """For the examiner: whether it has been done, however it was done."""
    if doing == "open":
        return any(r not in world.shut for r in world.cupboards)
    warmth = world.temperature[thing]
    if doing in ("taste", "listen", "taste hot"):
        return world.held == thing and sensed == doing.split()[0] and (doing != "taste hot" or warmth >= HOT)
    if doing == "bring":
        return world.where[thing] in rooms_of(world, place)
    return {"fetch": world.held == thing, "heat": warmth >= HOT, "cool": warmth <= COLD}[doing]


@dataclass
class Doing:
    what: str
    thing: Optional[str]
    place: Optional[str]
    happening: Happening
    steps: List[Tuple[str, bool]] = field(default_factory=list)      # actions, and whether they were done to the thing


@dataclass
class Afternoon:
    words: Tuple[str, ...]
    doings: List[Doing]
    about: int                          # for the examiner only


class Person:
    """Does things in the home. It never slips, unlike the brain."""

    SAME_THING = 0.5         # how often the next thing done is done with the same object

    def __init__(self, home: HomeWorld, world: VerbWorld, seed: int):
        self.name = "girl"                 # afternoon chooses a new person for each demonstration
        self.home = home.copy(seed + 31)
        self.home.SLIP = 0.0
        self.eyes = world                  # how badly things are seen, as in the other lessons
        self.rng = np.random.default_rng(seed + 220_000)

    def do(self, what: str, thing: Optional[int], place: Optional[str]) -> Doing:
        """Carry it out and note what can be seen to change."""
        home, name = self.home, self.name
        doing = Doing(what, None if thing is None else home.things[thing], place, Happening([], frozenset(), what))
        me, it = {"acts"}, set()
        around: Dict[str, Set[str]] = {}

        def act(action: str, on_it: bool = False, target: Optional[int] = thing) -> None:
            before = home.place, home.held, set(home.shut), None if thing is None else home.temperature[thing]
            event = home.act(action, target)
            if (home.place, home.held, home.shut) == before[:3] and event.sensed is None and action != "use":
                return
            doing.steps.append((action, on_it))
            if home.place != before[0]:
                me.add("moves")
            if on_it:
                it.discard("put_down" if action == "grab" else "gets_held" if action == "drop" else "")
                it.update({"grab": ("gets_held",), "drop": ("put_down",), "taste": ("tasted",), "listen": ("listened_to",)}.get(action, ()))
                if action == "use" and abs(home.temperature[thing] - before[3]) > 0.2:
                    it.add("gets_hot" if home.temperature[thing] >= HOT else "gets_cold")
            if home.shut != before[2]:
                around.setdefault("cupboard", set()).add("gets_opened")

        def go(room: int) -> None:
            for step in home.route(home.place, room):
                act(step)

        def nearest(p: str) -> int:
            return min(rooms_of(home, p), key=lambda r: len(home.route(home.place, r)))

        def open_here() -> None:
            # In larger homes the person, like the brain, must use a coin as
            # a key. Handling the key is separate from handling the thing.
            locked = home.cupboard_here() == "locked"
            if locked:
                room, key = home.place, home.things.index(COIN)
                if home.held != key:
                    if home.held is not None:
                        act("drop")
                    go(home.where[key])
                    act("grab", target=key)
                    go(room)
            act("open")
            if locked:
                act("drop")

        if what == "open":
            shut = sorted(home.shut)
            go(min(shut, key=lambda r: len(home.route(home.place, r))) if shut else nearest("cupboard"))
            open_here()
        elif home.held != thing:
            if home.held is not None:
                home.act("drop")           # done before this begins
            go(home.where[thing])
            if home.inside[thing] and home.place in home.shut:
                open_here()
            act("grab", True)
        if what in ("heat", "taste hot", "cool"):
            go(home.freezer if what == "cool" else home.stove)
            act("use", True)
        if what in ("taste", "listen", "taste hot"):
            act(what.split()[0], True)
        if what == "bring":
            go(nearest(place))
            act("drop", True)
            around.setdefault(place, set()).add("is_end")
        for p in PLACES:
            if home.place in rooms_of(home, p):
                around.setdefault(p, set()).add("is_place")
        doing.happening.who = [
            Participant(name, True, me), *([] if thing is None else [Participant(home.things[thing], False, it)]),
            *(Participant(p, False, seen) for p, seen in around.items()),
        ]
        return doing

    def afternoon(self, what: str, word: str, others: Sequence[str] = DOINGS) -> Afternoon:
        """Three things get done, and a sentence with `word` says one of them."""
        rng, home = self.rng, self.home
        if home.things_per_day < 2:
            raise ValueError("demonstrations require at least two things in the home")
        while True:
            home.new_day()
            self.name = str(rng.choice(("girl", "boy", "woman", "man")))
            could = [i for i, t in enumerate(home.things) if t in SAFE_THINGS]
            if len(could) < 2:
                continue
            about = int(rng.integers(3))
            rest = [d for d in others if d != what]
            plan = [what if i == about else str(rng.choice(rest)) for i in range(3)]
            main, doings, ok = int(rng.choice(could)), [], True
            for d in plan:
                thing = main if d == what or rng.random() < self.SAME_THING else int(rng.choice(could))
                place = str(rng.choice(PLACES)) if d == "bring" else "cupboard" if d == "open" else None
                if d == what:              # nobody says it of what is so already
                    ok = not is_done(home, d, thing, place) and (d != "open" or bool(home.shut))
                    if not ok:
                        break
                doings.append(self.do(d, None if d == "open" else thing, place))
            if ok:
                break
        said = SAID[what].format(v="will " + word, t=doings[about].thing, p=doings[about].place)
        for d in doings:
            d.happening = self.eyes.glimpse(d.happening, SIGHTS)
        return Afternoon(tuple(f"look , the {self.name} {said} .".split()), doings, about)
