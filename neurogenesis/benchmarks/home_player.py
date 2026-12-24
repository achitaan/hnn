"""
Lets a brain with every skill (`mind.Mind`) live in the living home and do tasks there.

That brain can recognise, understand a wish, foresee events, compare, use tools and read, but nothing in it
walks about in this home. So the order in which things are done is written by hand here: it is a stand-in,
to have a first score, until a brain finds out by itself what to do next. Whatever it goes by comes from the brain:

  what a thing is, and whether it is new     recognised by its looks (`Explorer.closest`)
  what is wanted                             `GoalListener` for wishes, `ToolUser` for comparisons
  what a thing is like, what events do       memory, feeling, and `Consequences`
  which tool, and whether it is worth it     `ToolUser.answer`
  which furniture heats, cools or soaks      found out by using it, and comparing with what the brain foresees
  what tools look like                       the person names them while it moves in
  the doors                                  walked through

By hand: search the nearest place first; look into cupboards last; for an unknown name open the notebook or
ask the person, whichever is met first; follow "go north then east"; if all else fails bring something unknown.
It never touches what is marked in `living_home` as the truth.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.brain.consequences import FELT, State
from neurogenesis.brain.tool_use import NotUnderstood
from neurogenesis.conversation.conversation import NEW
from neurogenesis.mind.mind import Mind
from neurogenesis.shared.interfaces import Act, Sensed
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.transformer.reasoning import certainty, profile_of
from neurogenesis.world.home_world import Goal
from neurogenesis.world.living_home import LivingHome
from neurogenesis.world.sensory_world import SensorySample

WAYS = ("north", "south", "east", "west")
TRIES = 3                  # an act may slip
KEY = "coin"               # what it learned to open locked cupboards with (see `brain.acting`)
STRANGERS = 4              # unknown things it shows to the person before it gives one of them
SURE = 0.1                 # how clearly a thing must be as wanted before it is given


class Over(Exception):
    """The task has ended."""


@dataclass
class Known:
    """What it has made out about one thing today."""
    place: Optional[int]
    looks: List[Dict[str, np.ndarray]]
    word: str
    strangeness: float
    felt: Optional[State] = None
    takes: List[Dict[str, np.ndarray]] = field(default_factory=list)
    given_up: bool = False


class Housekeeper:
    def __init__(self, mind: Mind, home: LivingHome):
        self.mind, self.model, self.home = mind, mind.model, home
        self.doors: Dict[Tuple[int, str], int] = {}
        self.furniture: Dict[int, int] = {}          # number -> room, the same for as long as the home exists
        self.does: Dict[int, str] = {}               # furniture -> the event that it brings about
        self.person: Optional[int] = None
        self.names: Counter = Counter()              # how often the person has said them
        self.taught: Set[str] = set()                # those that it has learned here
        self.insists = False                         # for comparison: always take the fitting tool, sure or not
        self._wake()

    # -- Sensing -----------------------------------------------------------------

    def _wake(self) -> None:
        self.things: Dict[int, Known] = {}
        self.person_at: Optional[int] = None
        self.lids: Dict[int, str] = {}
        self.visited: Set[int] = set()
        self._dials: Dict[Tuple[int, int], float] = {}
        self._notice(self.home.look())

    @property
    def explorer(self) -> Any:
        return self.model._explorer()

    def _notice(self, sensed: Sensed) -> Sensed:
        self.place, self.held = sensed.place, sensed.held
        self.visited.add(self.place)
        for i, lid in sensed.lids.items():
            self.furniture[i] = self.place
            self.lids[self.place] = lid
        again = None
        for i in sensed.seen:
            if i == self.person:
                self.person_at = self.place
            elif i in self.furniture:
                pass
            elif i not in self.things:
                again = again or self.home.look()
                looks = [{"image": self.model.sensory_brain.look(s.seen[i])} for s in (sensed, again) if i in s.seen]
                self.things[i] = Known(self.place, looks, *self.explorer.closest(looks))
            else:
                self.things[i].place = None if i == self.held else self.place
        if self.held in self.things and sensed.felt is not None:
            self._feel(self.things[self.held], sensed.felt)
        return sensed

    @staticmethod
    def _feel(thing: Known, felt: Mapping[str, np.ndarray]) -> None:
        thing.felt = {**(thing.felt or {}), **felt}

    def _look_closer(self, i: int) -> None:
        """Recognise a thing in the hand again, now by all senses."""
        thing = self.things[i]
        takes = [{**look, **self._sense_all()} for look in (thing.looks * 2)[:2]]
        thing.takes, (thing.word, thing.strangeness) = takes, self.explorer.closest(takes)

    def _is_known(self, thing: Known) -> bool:
        return thing.strangeness <= self.explorer.NEW_ABOVE

    def _do(self, act: Act) -> Sensed:
        if self.home.task is not None and self.home.done is not None:
            raise Over
        return self._notice(self.home.act(act))

    def _until(self, act: Act, worked: Callable[[Sensed], bool], tries: int = TRIES) -> Optional[Sensed]:
        for _ in range(tries):
            sensed = self._do(act)
            if worked(sensed):
                return sensed
        return None

    # -- Getting about -------------------------------------------------------------

    def _far(self, start: int) -> Dict[int, Tuple[int, List[str]]]:
        """How far every room is that it knows a way to, and the way."""
        out, queue = {start: (0, [])}, deque([start])
        while queue:
            p = queue.popleft()
            for d in WAYS:
                q = self.doors.get((p, d), p)
                if q not in out:
                    out[q] = out[p][0] + 1, [*out[p][1], d]
                    queue.append(q)
        return out

    def _go(self, place: Optional[int]) -> bool:
        for _ in range(60):
            if place is None or place == self.place:
                return place is not None
            way = self._far(self.place).get(place)
            if way is None:
                return False
            self._do(Act(way[1][0]))
        return False

    def _put(self) -> None:
        while self.held is not None:
            self._do(Act("put"))

    def _get(self, thing: int) -> bool:
        if self.held == thing:
            return True
        known = self.things[thing]
        self._put()
        if not self._go(known.place):
            return False
        for _ in range(TRIES + 1):
            sensed = self._do(Act("grab", thing))
            if self.held == thing:
                return True
            if sensed.hurt:
                break
        known.given_up = True
        return False

    def _sense_all(self) -> State:
        """Feel, taste and hear what is in the hand."""
        thing = self.things[self.held]
        thing.felt = None
        for act, sense in (("taste", "taste"), ("listen", "sound")):
            self._until(Act(act), lambda s: s.felt is not None and sense in s.felt, 6)
        usual = self._usual(thing)
        thing.felt = {s: thing.felt[s] if s in thing.felt else usual[s] for s, _ in FELT}
        return thing.felt

    def _usual(self, thing: Known) -> State:
        trace = self.model._remember(thing.word)[0]
        return {s: getattr(trace, f"imagined_{s}") for s, _ in FELT}

    # -- Moving in -----------------------------------------------------------------

    def move_in(self, days: int = 6) -> None:
        """Days without tasks, with everything at hand: learn the doors, the furniture and the names of tools."""
        for _ in range(days):
            self.home.new_day()
            self._wake()
            self._find_doors()
            self._find_furniture()
            self._learn_names()
        self._try_furniture()

    def _find_doors(self) -> None:
        while True:
            untried = [(far, p) for p, (far, _) in self._far(self.place).items() if any((p, d) not in self.doors for d in WAYS)]
            if not untried:
                break
            self._go(min(untried)[1])
            here = self.place
            way = next(d for d in WAYS if (here, d) not in self.doors)
            moved = self._until(Act(way), lambda s: s.place != here, 6)
            self.doors[here, way] = self.place if moved else here
        for p in list(self._far(self.place)):
            if p not in self.visited:
                self._go(p)

    def _find_furniture(self) -> None:
        """Take everything in the hand once. What never comes along is furniture, unless it is somebody who answers."""
        for i, known in list(self.things.items()):
            self._put()
            self._go(known.place)
            hurt = False
            for _ in range(5):
                hurt |= self._do(Act("grab", i)).hurt
                if self.held == i or hurt:
                    break
            if self.held == i or hurt:
                if self.held == i:
                    self._look_closer(i)
                known.given_up = hurt
                continue
            if self.home.ask("what is this ?", i).heard:
                self.person, self.person_at = i, self.place
            else:
                self.furniture[i] = self.place
            del self.things[i]

    def _learn_names(self) -> None:
        """Bring everything unknown to the person and ask. A name heard on two days is worth learning."""
        if self.person is None or self.person_at is None:
            return
        nouns = self.model.sensory_brain.noun_word_to_slot
        for i, known in list(self.things.items()):
            if known.given_up or self._is_known(known) or not self._get(i):
                continue
            self._go(self.person_at)
            said = self.home.ask("what is this ?", i).heard
            if len(said) == 5 and said[:3] == ("it", "is", "a"):
                word = said[3]
                self.names[word] += 1
                if self.names[word] >= 2 and word not in nouns:
                    views = [SensorySample(concept=word, words=(word,), **take) for take in known.takes]
                    self.model.teach_concept_online(word, views=views)
                    self.mind.listener.little.discard(word)
                    self.taught.add(word)

    def _try_furniture(self) -> None:
        """
        Use a few everyday things with each piece of furniture. The brain has seen events elsewhere; the one
        that explains best what changed most is what this furniture does.
        """
        known = self.model.consequences
        misses: Dict[int, Dict[str, List[float]]] = {}
        carried = [i for i, t in self.things.items() if not t.given_up and self._is_known(t) and t.word not in self.taught][:3]
        for thing in carried:
            for device, room in self.furniture.items():
                if room in self.lids or not self._get(thing) or not self._go(room):
                    continue
                before = self._sense_all()
                for _ in range(2):                    # one use may slip
                    self._do(Act("use", thing, device))
                after = self._sense_all()
                sense, at = max(((s, k) for s, n in FELT for k in range(n)), key=lambda c: abs(after[c[0]][c[1]] - before[c[0]][c[1]]))
                for event in known.events if known is not None else ():
                    miss = abs(float(known.foresee(before, event)[sense][at] - after[sense][at]))
                    misses.setdefault(device, {}).setdefault(event, []).append(miss)
        self.does = {device: min(m, key=lambda e: np.mean(m[e])) for device, m in misses.items()}

    # -- Tasks ---------------------------------------------------------------------

    def do_task(self) -> bool:
        """Works on the task that the home has begun. Returns whether it was done."""
        self._wake()
        words = self.home.task.words
        try:
            name = self._unknown_name(words)
            asked = None if name is not None else self._compared(words)
            if name is not None:
                self._bring_named(name)
            elif asked is not None:
                self._bring_most(words, asked)
            else:
                self._bring_wanted(self._wish(words))
            while True:                               # nothing found: it has to end some day
                self._do(Act("listen"))
        except Over:
            return bool(self.home.done)

    def _give(self, thing: int) -> bool:
        if not self._get(thing):
            return False
        while self.person_at is None and self._look_further(cupboards=False):
            pass
        if not self._go(self.person_at):
            return False
        while True:
            self._do(Act("give"))
            if self.home.done is not None:
                raise Over

    def _look_further(self, cupboards: bool = True) -> bool:
        """Go to the nearest room not seen today, or else open the nearest cupboard. False if there is none left."""
        far = self._far(self.place)
        rooms = [(n, p) for p, (n, _) in far.items() if p not in self.visited]
        if rooms:
            return self._go(min(rooms)[1])
        if not cupboards:
            return False
        for lid in ("shut", "locked"):
            for _, p in sorted((far[p][0], p) for p, l in self.lids.items() if l == lid and p in far):
                if lid == "locked":
                    key = next((i for i, t in self.things.items() if t.word == KEY and not t.given_up), None)
                    if key is None or not self._get(key):
                        continue
                if self._go(p) and self._until(Act("open"), lambda s: self.lids[p] == "open", 5):
                    return True
                self.lids[p] = "stuck"
        return False

    # Wishes

    def _wish(self, words: str) -> Goal:
        goal = self.mind.wishes.understand(words) if self.mind.wishes is not None else None
        if goal is None:
            nouns = self.model.sensory_brain.noun_word_to_slot
            goal = Goal("touch", (), thing=next((w for w in tokenize_text(words) if w in nouns), None))
        return goal

    def _fit(self, thing: Known, goal: Goal) -> Callable[[State], float]:
        """How clearly something that feels so is as wished; the weakest point counts."""
        wanted = [*goal.qualities, *([goal.temperature] if goal.temperature else [])]

        def fit(state: State) -> float:
            if goal.thing not in (None, thing.word):
                return -1.0
            profile = profile_of(self.model, state)
            marks = [certainty(profile, q) for q in wanted]
            if goal.avoid:
                marks.append(-certainty(profile, goal.avoid))
            return min(marks, default=1.0) - SURE
        return fit

    def _plan(self, i: int, goal: Goal) -> Optional[Tuple[str, ...]]:
        """What to do with this thing so that it is as wished; nothing, if it is already; None if it knows no way."""
        thing = self.things[i]
        state = {**self._usual(thing), **(thing.felt or {})}
        fit = self._fit(thing, goal)
        if fit(state) > 0:
            return ()
        known = self.model.consequences
        if known is None or goal.thing not in (None, thing.word):
            return None
        steps = known.ways_to(state, fit, 2)
        return steps if steps and all(self._device(e) is not None or e == "drop" for e in steps) else None

    def _device(self, event: str) -> Optional[int]:
        return next((d for d, e in self.does.items() if e == event), None)

    def _bring_wanted(self, goal: Goal) -> None:
        plans: Dict[int, Optional[Tuple[str, ...]]] = {}
        while True:
            for i, t in self.things.items():
                if i not in plans and self._is_known(t):
                    plans[i] = self._plan(i, goal)
            open_ = {i: p for i, p in plans.items() if p is not None and not self.things[i].given_up}
            # Something that will do as it is, or the shortest way once everything in the open is seen
            ready = {i: p for i, p in open_.items() if not p}
            if not ready and self._look_further(cupboards=False):
                continue
            if open_:
                far = self._far(self.place)
                i = min(ready or open_, key=lambda i: (len(open_[i]), far.get(self.things[i].place, (0,))[0]))
                self._prepare(i, goal)
                self.things[i].given_up = True
            elif not self._look_further():
                break

    def _prepare(self, thing: int, goal: Goal) -> None:
        """Take it, feel it, change it step by step while feeling again, and bring it if it is as wished."""
        if not self._get(thing):
            return
        self._sense_all()
        for _ in range(4):
            steps = self._plan(thing, goal)
            if steps is None:
                return
            if not steps:
                self._give(thing)
                return
            if steps[0] == "drop":
                self._until(Act("drop"), lambda s: s.held is None)
                if not self._get(thing):
                    return
            else:
                device = self._device(steps[0])
                if not self._go(self.furniture[device]):
                    return
                before = self.things[thing].felt["touch"]
                self._until(Act("use", thing, device), lambda s: s.felt is not None and np.abs(s.felt["touch"] - before).max() > 0.2)
            self._sense_all()

    # Comparing

    def _compared(self, words: str) -> Optional[str]:
        """The thing that is asked for by comparing it, if so."""
        if self.mind.tools is None or "than" not in tokenize_text(words):
            return None
        try:
            self.mind.tools.tools.understand(words)
        except NotUnderstood:
            return None
        nouns = self.model.sensory_brain.noun_word_to_slot
        return next((w for w in tokenize_text(words) if w in nouns), None)

    def _bring_most(self, words: str, kind: str) -> None:
        while self._look_further(cupboards=False):
            pass
        user = self.mind.tools.tools
        alike = [i for i, t in self.things.items() if t.word == kind and self._is_known(t)]
        takes: Dict[int, List[Dict[str, np.ndarray]]] = {}
        while left := [i for i in alike if i not in takes]:
            far = self._far(self.place)
            i = min(left, key=lambda i: far.get(self.things[i].place, (99,))[0])
            if not self._get(i):
                alike.remove(i)
                continue
            self._look_closer(i)
            takes[i] = self.things[i].takes
        tools = {t.word: i for i, t in self.things.items() if t.word in user.tools}
        best = None
        for i in takes:
            if best is None:
                best = i
                continue
            pair = best, i
            bench = {name: (lambda k, tool=tool: self._read(tool, pair[k])) for name, tool in tools.items()}
            only = [user.tool_for(user.understand(words)[0], bench)] if self.insists and bench else None
            best = pair[user.answer(words, takes[best], takes[i], bench, only=only).answer]
        if best is not None:
            self._give(best)

    def _read(self, tool: int, thing: int) -> float:
        """What the tool shows about this thing; it is fetched and carried there the first time."""
        if (tool, thing) not in self._dials:
            shown = None
            if self._get(tool) and self._go(self.things[thing].place):
                shown = self._until(Act("use", thing, tool), lambda s: s.dial is not None, 5)
            self._dials[tool, thing] = 0.5 if shown is None else shown.dial
        return self._dials[tool, thing]

    # Names it has never heard

    def _unknown_name(self, words: str) -> Optional[str]:
        ear, tokens = self.mind.listener, tokenize_text(words)
        nouns = self.model.sensory_brain.noun_word_to_slot
        if len(tokens) > 5 or any(w in nouns for w in tokens):          # "bring me the fozilu ."
            return None
        return next((w for w in tokens if w.isalnum() and ear.sort_of(w) == NEW), None)

    def _strangest(self, place: Optional[int] = None) -> List[int]:
        """Things that it has not tried to bring, the least familiar first."""
        there = [i for i, t in self.things.items() if not t.given_up and place in (None, t.place)]
        return sorted(there, key=lambda i: -self.things[i].strangeness)

    def _bring_named(self, name: str) -> None:
        looked_up = asked = False
        sketches = None
        while True:
            book = next((i for i, t in self.things.items() if t.word == "notebook" and self._is_known(t)), None)
            if not looked_up and book is not None and self._go(self.things[book].place):
                looked_up = True
                read = self._until(Act("read", using=book), lambda s: s.notes is not None, 5)
                page = read.notes.page(name) if read is not None else None
                sketches = page.sketches if page is not None else None
            if not asked and sketches is None and self.person_at is not None and self._go(self.person_at):
                asked = True
                self._follow(self.home.ask(f"where is the {name} ?").heard)
            if sketches is not None:
                # It must look more like the sketches than like anything it knows
                unlike = {i: self.explorer.closest(self.things[i].looks, among={name: sketches})[1] for i in self._strangest()}
                fitting = [i for i, u in unlike.items() if u <= min(self.explorer.NEW_ABOVE, self.things[i].strangeness)]
                if fitting:
                    self._give(min(fitting, key=unlike.get))
            if not self._look_further(cupboards=sketches is not None):
                break
        self._ask_about_strangers(name)

    def _follow(self, heard: Sequence[str]) -> None:
        """Go where it was told, and bring what is unknown there."""
        if not heard or "know" in heard:
            return
        place = self.place
        for word in heard:
            place = self.doors.get((place, word), place)
        self._go(place)
        if "cupboard" in heard and self.lids.get(place) in ("shut", "locked"):
            if self.lids[place] == "locked":
                while not (key := [i for i, t in self.things.items() if t.word == KEY]) and self._look_further(cupboards=False):
                    pass
                if not key or not self._get(key[0]):
                    return
            self._go(place)
            self._until(Act("open"), lambda s: self.lids[place] == "open", 5)
        for i in self._strangest(place)[:1]:
            self._give(i)

    def _ask_about_strangers(self, name: str) -> None:
        """
        Bring the least familiar things to the person, one after another. Give the one that is called so; if
        nobody answers, or none is, one that even the person does not know.
        """
        nameless = []
        for i in self._strangest()[:STRANGERS]:
            if self._get(i) and self._go(self.person_at):
                heard = self.home.ask("what is this ?", i).heard
                if not heard or name in heard:
                    self._give(i)
                if "know" in heard:
                    nameless.append(i)
        for i in nameless or self._strangest():
            self._give(i)
