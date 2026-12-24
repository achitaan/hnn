"""
A `Housekeeper` that chooses its help by what it has learned (`brain.choosing.Chooser`).

The brain's own choices, all made by one circuit:

  comparing   feel all of them, carry a tool round them (which one), or give this one
  a name      open the notebook, ask where it is, look further, ask what this one is called, or give this one
  a wish      give it, ask whether it is as wished, check it with a tool, change it (more), or leave it for another

Still written by hand, here and in `Housekeeper`: how to get about, in which order rooms are searched, that all
the look-alikes are found before they are compared, which options there are, and what a sentence of the person
or a page speaks for. What it learns, it learns from errands: whether what it gave was right, and what it cost.

`practise` is a time of errands before it is tested, with everything at hand and tasks that no test uses.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.benchmarks.home_player import KEY, SURE, Housekeeper
from neurogenesis.brain.choosing import ANSWER, Chooser, Decision, Option, ahead
from neurogenesis.brain.consequences import FELT, Consequences, State
from neurogenesis.mind.mind import Mind
from neurogenesis.shared.interfaces import Act
from neurogenesis.transformer.reasoning import certainty, profile_of
from neurogenesis.world.home_world import Goal
from neurogenesis.world.living_home import KINDS, LivingHome

PRACTICE = 240             # errands
PRACTICE_FROM = 5000       # tests begin at task 0
SAME_DIAL = 0.05           # two readings of the same thing further apart than this contradict each other
DIAL_WOBBLE = 0.012
HAND_WOBBLE = 0.035
FITTING = 0.5              # a tool that goes less closely with what is asked is not blamed if it misleads
MORE = 0.1                 # how much more clearly as wished a change must make it


def _think_once(known: Consequences) -> None:
    """The same event is foreseen for the same feeling again and again; only learning changes what is foreseen."""
    foresee, kept = known.foresee, {}

    def remembering(state: State, event: str) -> State:
        key = (known.seen, event, *(np.asarray(state[s], np.float32).tobytes() for s, _ in FELT))
        if key not in kept:
            kept[key] = foresee(state, event)
        return kept[key]

    known.foresee = remembering


class ChoosingHousekeeper(Housekeeper):
    def __init__(self, mind: Mind, home: LivingHome, chooser: Optional[Chooser] = None):
        self.chooser = chooser if chooser is not None else Chooser(home.seed)
        self._way: List[Decision] = []
        self.log: List[Tuple[str, str]] = []            # (sort of question, what was chosen), for looking into it
        self._hears: Callable[[bool], bool] = bool      # what it is told about how an errand went
        super().__init__(mind, home)
        if self.model.consequences is not None:
            _think_once(self.model.consequences)

    @property
    def insists(self) -> bool:
        return "tool" in self.chooser.always

    @insists.setter
    def insists(self, on: bool) -> None:
        self.chooser.always = ("tool",) if on else ()

    # -- Choosing and hearing how it went ----------------------------------------------

    def _choose(self, topic: str, options: Sequence[Option]) -> Option:
        self._account()
        decision = self.chooser.choose(topic, options)
        self._way.append(decision)
        self._since = self.home.steps
        self.log.append((topic, decision.option.means))
        return decision.option

    def _account(self) -> None:
        if self._way:
            self._way[-1].acts = self.home.steps - self._since

    def do_task(self) -> bool:
        self._way, self._claims, self._gave = [], {}, None
        done = self._hears(super().do_task())
        self._account()
        self.chooser.hear(self._way, done)
        for help_, meant in self._claims.items():           # who had said that it was this one, or another?
            if done or meant == self._gave:
                self.chooser.proved(help_, done and meant == self._gave)
        return done

    def _give(self, thing: int) -> bool:
        self._gave = thing
        return super()._give(thing)

    def practise(self, errands: int = PRACTICE, misled: bool = False) -> None:
        """
        Errands of all kinds, trying things out less and less. `misled` is for comparison: whether an
        errand is said to have gone well has then nothing to do with what was brought.
        """
        rng = np.random.default_rng(self.home.seed + 250_000)
        self._hears = (lambda done: bool(rng.random() < 0.7)) if misled else bool
        for n in range(errands):
            self.chooser.curiosity = max(0.03, 0.5 * (1 - 1.5 * n / errands))
            self.home.begin(KINDS[n % len(KINDS)], PRACTICE_FROM + n)
            self.do_task()
        self.chooser.curiosity, self._hears = 0.0, bool

    def play_with_new_tools(self, days: int = 8, things: int = 6) -> List[str]:
        """
        Days without errands. Whatever it has a name for but has never found out about, it uses on a few
        things that it also feels. Where a dial shows something, dial and feelings get linked (`ToolUser.play`).
        Returns the tools it found.
        """
        user, no_tool, found = self.mind.tools.tools, set(), []
        known = set(user.tools)
        for _ in range(days):
            self.home.new_day()
            self._wake()
            while self._look_further(cupboards=False):
                pass
            new = {t.word: i for i, t in self.things.items() if t.word in self.taught - known - no_tool}
            others = [i for i, t in self.things.items() if self._is_known(t) and t.word not in self.taught]
            tried = [i for i in list(self._round(others))[:things] if self._feel_for_play(i)]
            for name, tool in new.items():
                shown = {}
                if self._get(tool):
                    for i in self._round(tried):
                        self._go(self.things[i].place)
                        dial = self._dial(tool, i)
                        if dial is None:
                            break
                        shown[i] = dial
                if not shown:
                    no_tool.add(name)
                    continue
                found += [name] if name not in found else []
                for a in shown:
                    for b in shown:
                        if a < b:
                            user.play(name, self.things[a].takes, self.things[b].takes, (shown[a], shown[b]))
        return found

    def _feel_for_play(self, thing: int) -> bool:
        if not self._get(thing):
            return False
        self._look_closer(thing)
        return True

    def _far_to(self, thing: int) -> int:
        place = self.things[thing].place
        return 0 if place is None else self._far(self.place).get(place, (30,))[0]

    def _to_person(self) -> int:
        return 0 if self.person_at is None else self._far(self.place).get(self.person_at, (30,))[0]

    def _to_bring(self, thing: int) -> int:
        """How far it is to go for this thing and take it to the person."""
        place = self.things[thing].place
        onward = 0 if None in (place, self.person_at) else self._far(place).get(self.person_at, (30,))[0]
        return self._far_to(thing) + (onward if place is not None else self._to_person())

    def _tools_here(self) -> Dict[str, int]:
        known = self.mind.tools.tools.tools if self.mind.tools is not None else {}
        return {t.word: i for i, t in self.things.items() if t.word in known and not t.given_up}

    def _dial(self, tool: int, thing: int) -> Optional[float]:
        """Use a tool on a thing, one of them in the hand and the other in view."""
        shown = self._until(Act("use", thing, tool), lambda s: s.dial is not None, 5)
        return None if shown is None else shown.dial

    def _read_twice(self, tool: int, thing: int) -> Optional[float]:
        """None if it does not say the same twice."""
        first, again = self._dial(tool, thing), self._dial(tool, thing)
        return None if first is None or again is None or abs(first - again) > SAME_DIAL else (first + again) / 2

    # -- Comparing ----------------------------------------------------------------------

    def _bring_most(self, words: str, kind: str) -> None:
        while self._look_further(cupboards=False):
            pass
        user = self.mind.tools.tools
        _, quality, direction = user.understand(words)
        alike = [i for i, t in self.things.items() if t.word == kind and self._is_known(t)]
        alike = alike if len(alike) > 1 else [i for i, t in self.things.items() if t.word == kind]
        own: Dict[int, float] = {}
        said: Dict[int, Dict[str, float]] = {i: {} for i in alike}
        used: Set[str] = set()
        closest = 0.0                                       # how closely the tool goes with it that `said` is from
        while len(alike) > 1:
            best = max(alike, key=lambda i: own.get(i, 0.0))
            view = dict(own=own.get(best, 0.0), said=said[best])
            in_view = {best, max(alike, key=lambda i: said[i].get("tool", 0.0))}
            options = [Option(ANSWER, i, own.get(i, 0.0), said[i], acts=self._to_bring(i)) for i in sorted(in_view)]
            if not own:
                options.append(Option("look", **view))
            tools = {t: i for t, i in self._tools_here().items() if t not in used}
            options += [Option("tool", t, **view, fits=abs(float(user.tells(t)[quality]))) for t in tools]
            pick = self._choose("comparing", options)
            if pick.means == ANSWER:
                self._give(pick.what)
                alike.remove(pick.what)                     # it cannot be had
            elif pick.means == "look":
                levels = {i: direction * self._feel_twice(i, quality) for i in self._round(alike)}
                own = dict(zip(alike, ahead([levels[i] for i in alike], HAND_WOBBLE)))
            else:
                used.add(pick.what)
                up = direction * np.sign(user.tells(pick.what)[quality])
                shown = self._carry_round(tools[pick.what], alike)
                if shown is None:
                    self.chooser.proved(pick.what, False)
                    for i in alike:
                        said[i].setdefault("tool", 0.0)
                elif pick.fits > closest:
                    closest = pick.fits
                    for i, speaks in zip(alike, ahead([up * shown[i] for i in alike], DIAL_WOBBLE)):
                        said[i]["tool"] = speaks * pick.fits
                    if pick.fits >= FITTING:
                        self._claims[pick.what] = max(alike, key=lambda i: said[i]["tool"])
        for i in alike:
            self._give(i)

    def _round(self, things: Sequence[int]) -> Iterator[int]:
        left = list(things)
        while left:
            nearest = min(left, key=self._far_to)
            left.remove(nearest)
            yield nearest

    def _feel_twice(self, thing: int, quality: int) -> float:
        """How strong a quality seems in the hand."""
        if not self._get(thing):
            return 0.5
        takes = []
        for _ in range(2):
            self._until(Act("listen"), lambda s: s.felt is not None and "sound" in s.felt, 6)
            takes.append({**self._usual(self.things[thing]), **self.things[thing].felt})
        return float(self.mind.tools.tools.feel(takes)[0][quality])

    def _carry_round(self, tool: int, alike: Sequence[int]) -> Optional[Dict[int, float]]:
        """What the tool shows on each of them; None if it contradicts itself on the first."""
        shown: Dict[int, float] = {}
        if not self._get(tool):
            return None
        for i in self._round(alike):
            self._go(self.things[i].place)
            dial = self._dial(tool, i) if shown else self._read_twice(tool, i)
            if dial is None:
                return None
            shown[i] = dial
        return shown

    # -- A name it has never heard ---------------------------------------------------------

    def _bring_named(self, name: str) -> None:
        opened = asked = False
        told: Dict[int, Dict[str, float]] = {}           # what the person said of a thing: that it is there, that it is called so
        pages: Dict[int, float] = {}
        sketches, there = None, None
        while True:
            for i, t in self.things.items():
                if sketches is not None and i not in pages:
                    unlike = self.explorer.closest(t.looks, among={name: sketches})[1]
                    pages[i] = float(np.clip((min(self.explorer.NEW_ABOVE, t.strangeness) - unlike) / self.explorer.NEW_ABOVE, -1, 1))
                if there is not None and "where" not in (t_ := told.setdefault(i, {})):
                    t_["where"] = -1.0 if t.place != there else 0.5 if self._is_known(t) else 1.0
            open_ = [i for i, t in self.things.items() if not t.given_up]

            def option(means: str, i: Optional[int], what: object = None, **more: float) -> Option:
                said = {}
                if i is not None:
                    if opened:
                        said["notebook"] = pages.get(i, 0.0)
                    if told.get(i):
                        said["person"] = sum(told[i].values()) / 2
                    elif asked:
                        said["person"] = 0.0
                own = -0.5 if i is not None and self._is_known(self.things[i]) else 0.0     # that it is new says little
                return Option(means, what, own, said, **more)

            speaks = lambda i: (pages.get(i, 0.0) + sum(told.get(i, {}).values()), self.things[i].strangeness)
            ranked = sorted(open_, key=speaks, reverse=True)
            best = ranked[0] if ranked else None
            options = [option(ANSWER, i, i, acts=self._to_bring(i)) for i in ranked[:2]]
            book = next((i for i, t in self.things.items() if t.word == "notebook" and self._is_known(t)), None)
            if not opened and book is not None:
                options.append(option("notebook", best, "notebook", acts=self._far_to(book) + 1))
            if self.person_at is not None and not asked:
                options.append(option("person", best, "person", acts=self._to_person() + 1))
            if self.person_at is not None and best is not None and "called" not in told.get(best, {}):
                options.append(option("call", best, best, acts=self._to_bring(best) + 1))
            if left := self._left_to_see():
                options.append(option("look", best, fits=left))
            if not options:
                return
            pick = self._choose("a name", options)
            if pick.means == ANSWER:
                self._give(pick.what)
                self.things[pick.what].given_up = True      # it cannot be had
            elif pick.means == "look":
                self._look_further()
            elif pick.means == "notebook":
                opened = True
                if self._go(self.things[book].place):
                    read = self._until(Act("read", using=book), lambda s: s.notes is not None, 5)
                    page = read.notes.page(name) if read is not None else None
                    sketches = page.sketches if page is not None else None
            elif pick.means == "person":
                asked = True
                if self._go(self.person_at):
                    heard = self.home.ask(f"where is the {name} ?").heard
                    if "have" in heard and self.held is not None:
                        told.setdefault(self.held, {})["where"] = 1.0
                    else:
                        there = self._led_to(heard)
            elif self._get(pick.what) and self._go(self.person_at):
                heard = self.home.ask("what is this ?", pick.what).heard
                told.setdefault(pick.what, {})["called"] = 1.0 if name in heard else 0.0 if not heard or "know" in heard else -1.0
            else:
                self.things[pick.what].given_up = True

    def _left_to_see(self) -> float:
        """The share of rooms not seen today, or of cupboards; what is behind a lid counts little."""
        rooms = self._far(self.place)
        unseen = sum(p not in self.visited for p in rooms) / len(rooms)
        return unseen or 0.05 * sum(l in ("shut", "locked") for l in self.lids.values())

    def _led_to(self, heard: Sequence[str]) -> Optional[int]:
        """Go where it was told, opening the cupboard if the thing is in it. The place, or None if it was told none."""
        if not heard or "know" in heard:
            return None
        place = self.place
        for word in heard:
            place = self.doors.get((place, word), place)
        self._go(place)
        if "cupboard" in heard and self.lids.get(place) in ("shut", "locked"):
            if self.lids[place] == "locked":
                while not (key := [i for i, t in self.things.items() if t.word == KEY]) and self._look_further(cupboards=False):
                    pass
                if not key or not self._get(key[0]):
                    return place
            self._go(place)
            self._until(Act("open"), lambda s: self.lids[place] == "open", 5)
        return place

    # -- A wish -----------------------------------------------------------------------------

    def _bring_wanted(self, goal: Goal) -> None:
        self._left: Dict[int, Tuple[float, Dict[str, float]]] = {}
        super()._bring_wanted(goal)
        while self._left:                                    # nothing better was found
            i = max(self._left, key=lambda i: self.chooser.choose("a wish", [Option(ANSWER, i, *self._left[i])]).hope)
            del self._left[i]
            self._choose("a wish", [Option(ANSWER, i)])
            self._give(i)

    def _marks(self, goal: Goal, state: State) -> Dict[str, float]:
        """For each thing wished for, how clearly it is so."""
        profile = profile_of(self.model, state)
        marks = {q: certainty(profile, q) for q in (*goal.qualities, *([goal.temperature] if goal.temperature else []))}
        if goal.avoid:
            marks["not " + goal.avoid] = -certainty(profile, goal.avoid)
        return marks

    def _prepare(self, thing: int, goal: Goal) -> None:
        """With a thing in the hand: give it, check it, change it, or leave it, until it is given or left."""
        if not self._get(thing):
            return
        state, said, checked, changes = self._sense_all(), {}, set(), 0
        while True:
            marks = self._marks(goal, state)
            weakest = min(marks, key=marks.get, default=None)
            clear = marks[weakest] if weakest else 1.0
            view = dict(own=clear * 1.5, said=dict(said))
            options = [Option(ANSWER, thing, **view, acts=self._to_person())]
            if self.person_at is not None and marks and "person" not in said:
                options.append(Option("person", "person", **view, acts=self._to_person() + len(marks)))
            for t, i in self._tools_here().items() if marks and "tool" not in said else ():
                quality, _ = self.mind.tools.tools.imagine(t, 0.5)
                about = [q for q in marks if self._felt_as(q) == quality]
                if about and i != thing:
                    options.append(Option("tool", t, **view, fits=abs(float(self.mind.tools.tools.tells(t)[quality])), acts=2 * self._far_to(i) + 4))
            steps = self._way_on(goal, state, max(SURE, clear + MORE) if clear > 0 else SURE) if changes < 5 else None
            if steps:
                options.append(Option("change", steps[0], **view))
            options.append(Option("leave", **view, fits=max(self._left_to_see(), min(1.0, 0.2 * self._others_open(thing)))))
            pick = self._choose("a wish", options)
            if pick.means == ANSWER:
                self._give(thing)
                return
            if pick.means == "leave":
                self._left[thing] = clear * 1.5, dict(said)
                return
            if pick.means == "person":
                said["person"] = self._is_it(thing, list(marks))
                if said["person"] > 0:
                    self._claims["person"] = thing
            elif pick.means == "tool":
                state, said["tool"] = self._check(thing, pick.what, goal, state)
            else:
                changes, said = changes + 1, {}
                self._claims.pop("person", None)
                if not self._cause(thing, steps[0]):
                    return
                state = self._sense_all()

    def _others_open(self, thing: int) -> int:
        return sum(not t.given_up and self._is_known(t) for i, t in self.things.items() if i != thing)

    def _felt_as(self, quality: str) -> Optional[int]:
        return self.mind._felt_as(quality.removeprefix("not "))

    def _way_on(self, goal: Goal, state: State, sure: float) -> Optional[Tuple[str, ...]]:
        known = self.model.consequences
        if known is None:
            return None
        steps = known.ways_to(state, lambda s: min(self._marks(goal, s).values(), default=1.0) - sure, 2)
        return steps if steps and all(self._device(e) is not None or e == "drop" for e in steps) else None

    def _cause(self, thing: int, event: str) -> bool:
        if event == "drop":
            self._until(Act("drop"), lambda s: s.held is None)
            return self._get(thing)
        device = self._device(event)
        if not self._get(thing) or not self._go(self.furniture[device]):
            return False
        before = self.things[thing].felt["touch"]
        self._until(Act("use", thing, device), lambda s: s.felt is not None and np.abs(s.felt["touch"] - before).max() > 0.2)
        return True

    def _is_it(self, thing: int, wanted: Sequence[str]) -> float:
        """Ask the person about everything wished for, until something is not so."""
        if not self._get(thing) or not self._go(self.person_at):
            return 0.0
        speaks = 1.0
        for q in wanted:
            heard = self.home.ask(f"is it {q.removeprefix('not ')} ?", thing).heard
            if heard[:1] not in (("yes",), ("no",)):
                speaks = 0.0
            elif (heard[0] == "yes") == q.startswith("not "):
                return -1.0
        return speaks

    def _check(self, thing: int, name: str, goal: Goal, state: State) -> Tuple[State, float]:
        """Read the tool on it, and take what the dial says for what is felt."""
        tool, user = self._tools_here()[name], self.mind.tools.tools
        self._put()
        shown = self._read_twice(tool, thing) if self._get(tool) and self._go(self.things[thing].place) else None
        self._get(thing)
        if shown is None:
            self.chooser.proved(name, False)
            return state, 0.0
        read = user.with_reading(state, name, shown)
        state = {s: read[s] for s in state}
        speaks = min(m for q, m in self._marks(goal, state).items() if self._felt_as(q) == user.imagine(name, shown)[0])
        return state, float(np.clip(speaks * 1.5, -1, 1))


def choosing_housekeeper(seed: int, folder, errands: int = PRACTICE) -> ChoosingHousekeeper:
    """For `help_benchmark --player neurogenesis.benchmarks.choosing_player:choosing_housekeeper`."""
    from neurogenesis.benchmarks.carry_over_benchmark import raise_mind
    from neurogenesis.mind.benchmark import JOINED, get_mind

    raise_mind(seed, folder)
    player = ChoosingHousekeeper(get_mind(seed, JOINED, folder), LivingHome(seed))
    player.move_in()
    player.practise(errands)
    return player
