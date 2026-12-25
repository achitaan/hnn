"""
Finding out by playing what unknown things are good for, and then using them.

`Discoverer` is the `Resident` of `brain.living` with two more sorts of goals of its own. PLAY: it takes something
that lies about and uses it on something else. PRY: it tries to open with it what is locked. Both only to see what comes of
it. Anything that can be carried will do, a bread as well as a thing it has never seen, as long as it turns up day after day.
What came of it goes into the diary, and from then on that is one more thing it can do:

  something felt different afterwards     an event of `Consequences`, learned at night like what a stove does, and from then on
                                          part of every plan and every wish, beside stove and sink
  a dial showed something                 dial and feelings get linked (`ToolUser.play`), and the tool is one more option when
                                          things are compared
  a lid came open                         a key: what is locked can be opened when something is missing

Nobody names these things to it. It knows them again by their looks: whatever it does not recognise is compared with
sketches of the strange things of earlier days. What only looks like something it knows gives itself away once it is tasted.

Which thing to play with, and on what, is chosen by the circuit that chooses all help (`Chooser`). Its cells see how strange a
thing looks, what came of it lately, how often it has played with it, and how unlike all that it has used it on this one feels. What it hopes for is a
surprise: something it did not foresee, but not a dial that says something else each time it is read. So it learns
which sort of thing is worth playing with, and loses interest once it knows what a thing does.

Written by hand: that using and opening are what one can do with a thing, what counts as a surprise, that something carried
does the same in every room, that everything is tried on a lock once before anything is tried twice, and how a plan is carried out.
A tool that lets it down loses its trust (`Chooser.trust`), and is left alone from then on.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Any, Deque, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.brain.choosing import Decision, Option, same_twice
from neurogenesis.brain.consequences import Consequences
from neurogenesis.brain.living import NAME, Aim, Resident
from neurogenesis.shared.experience import Episode, Fact, Moment, join, split
from neurogenesis.shared.interfaces import Act, Sensed
from neurogenesis.world.home_world import Goal

PLAY, PRY = "play", "pry"           # two more sorts of goals: use anything on anything, and open what is locked with anything
STRANGE = "strange {}"              # what it calls them; the number says only in which order it met them
HELD: FrozenSet[Fact] = frozenset({("thing", "held"), ("hand", "full")})      # as things are when it uses something carried on them
OPEN, USE = "open", "use"


def sketch(look: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Only what it looks like: how it feels may change."""
    return {"image": look["image"], "touch": None, "taste": None, "sound": None}


class Reading(NamedTuple):
    takes: List[Dict[str, np.ndarray]]      # how the thing felt
    shown: float


class Discoverer(Resident):
    SKETCHES = 6              # of each strange thing
    UNLIKE = 12.0             # times the usual mismatch; one bread tastes and sounds up to 5 times as different from another here
    FORGETS = 3               # days after which something seen on one day only is forgotten
    UNLIKE_ANY = 0.35         # average difference in feeling at which a thing is nothing like another
    PLAYS_ON = 5              # things that it thinks of using something on at a time
    RECENT = 6                # readings of a dial that a new one is compared with
    OFF = 0.15                # a dial that misleads by more than this is still a riddle
    KNOWS_DIAL = 8            # readings before it goes by a dial that it found out about by itself; until then each is news
    WHIM = 0.1                # how often it plays with just anything, so that it does not give up on a tool after one dull try
    ASKS = 0.15               # how often it would rather hear a name than play
    ENOUGH = 2                # times that it tries the same on locks
    TRUSTED = 0.45            # a tool that let it down more often is left alone
    ANY_WORTH = 0.4           # for comparison: how much it hopes for when it plays at random
    plays = True
    picks = "learned"         # or "any": for comparison, anything on anything

    def __init__(self, *args: Any, **more: Any):
        self.sketches: Dict[str, List[Dict[str, np.ndarray]]] = {}
        self.met_on: Dict[str, Set[int]] = {}
        self.came_of: Dict[str, List[float]] = {}                # for each thing it played with, what was a surprise
        self.readings: Dict[str, Deque[Reading]] = {}
        self.n_readings: Dict[str, int] = {}
        self.used_on: List[Tuple[str, np.ndarray]] = []
        self.keys: Dict[str, List[bool]] = {}                    # what it held when something was locked, and whether that opened it
        self._with: Optional[str] = None
        self._shown: List[float] = []
        self._strange = 0
        super().__init__(*args, **more)
        self.taught_lately.update({PLAY: 1.0, PRY: 1.0})
        self._decided: Dict[str, Decision] = {}

    # -- Knowing things again ------------------------------------------------------------

    def _wake(self) -> None:
        self.kinds: Dict[int, str] = {}
        super()._wake()

    def _notice(self, sensed: Sensed) -> Sensed:
        new = [i for i in sensed.seen if i not in self.things]
        super()._notice(sensed)
        if sensed.dial is not None:
            self._shown.append(sensed.dial)
        for i in new:
            if i in self.things and i not in self.kinds:
                self.kinds[i] = self._kind(i)
        return sensed

    def _kind(self, i: int) -> str:
        """
        Its word for an everyday thing, or its own name for a strange one that it has met before, or a new name. At a glance
        a strange thing may pass for a cactus; then it goes by which of the two it looks more like.
        """
        thing = self.things[i]
        everyday = thing.strangeness if thing.word not in self.taught else np.inf
        name, strangeness = self.explorer.closest(thing.looks, among=self.sketches) if self.sketches else ("", np.inf)
        if strangeness > self.explorer.NEW_ABOVE or strangeness >= everyday:
            if everyday <= self.explorer.NEW_ABOVE:
                return thing.word
            name = ""
        return self._is_strange(i, name)

    def _is_strange(self, i: int, name: str = "") -> str:
        thing = self.things[i]
        if not name:
            self._strange += 1
            name = STRANGE.format(self._strange)
            self.sketches[name] = []
        if thing.word not in self.taught:
            thing.strangeness = max(thing.strangeness, 2 * self.explorer.NEW_ABOVE)
        self.sketches[name] = (self.sketches[name] + [sketch(look) for look in thing.looks])[:self.SKETCHES]
        self.met_on.setdefault(name, set()).add(self.days)
        return name

    def _sense_all_truly(self, thing: int) -> None:
        """What passed for a cactus, but tastes and sounds like nothing it knows, is something strange."""
        first = thing not in self.tried and thing not in self.whole
        super()._sense_all_truly(thing)
        kind, felt = self.kinds.get(thing), split(self.whole[thing])
        if first and kind is not None and kind not in self.sketches and not np.isnan(self.whole[thing]).any():
            if self.explorer.closest([{s: felt[s] for s in ("taste", "sound")}] * 2)[1] > self.UNLIKE:
                self.kinds[thing] = self._is_strange(thing)

    def sleep(self) -> None:
        super().sleep()
        for name in [n for n, days in self.met_on.items() if len(days) == 1 and self.days - max(days) >= self.FORGETS]:
            del self.sketches[name], self.met_on[name]

    # -- What it could use -----------------------------------------------------------------

    def _nearest(self, kind: str) -> Optional[int]:
        there = [i for i, k in self.kinds.items() if k == kind and i in self.things and i not in self.furniture and not self.things[i].given_up]
        return min(there, key=self._far_to, default=None)

    def _spot(self, using: str) -> Optional[Tuple[int, int]]:
        if using.startswith("thing "):
            return super()._spot(using)
        i = self._nearest(using)
        return None if i is None else (i, self.place if i == self.held else self.things[i].place)

    def _facts(self) -> FrozenSet[Fact]:
        facts = super()._facts()
        return facts if self._with is None else frozenset(f for f in facts if f[0] != "place")

    def _events(self) -> List[str]:
        trust, known = self.chooser.trust, self.mind.model.consequences
        return [e for e in super()._events() if trust.get(str(known.step(e).using), 1.0) >= self.TRUSTED]

    def _change(self, thing: int, action: str, using: Optional[str]) -> Optional[bool]:
        """As before; something carried is also trusted less when nothing comes of it that should have."""
        if using is None or using.startswith("thing "):
            return super()._change(thing, action, using)
        if self.kinds.get(thing) == using:
            return None
        self._with, self._shown = using, []
        try:
            surprised = super()._change(thing, action, using)
        finally:
            self._with = None
        known = self.mind.model.consequences
        event = known.known_as(action, using, HELD) if known is not None else None
        if surprised is not None and event is not None and thing in self.whole:
            before = self.tried[thing][-1][0]
            felt = lambda after: bool((np.abs(np.nan_to_num(after - before)) >= Consequences.SAME).any())
            if felt(np.concatenate(list(self._foresee(split(before), event).values()))):
                works = felt(self.whole[thing])
                self._proved(using, works)
                if not works and (tool := self._nearest(using)) is not None:
                    self.kinds[tool] = f"not {using}"           # or it only looks like it
        return surprised

    def _proved(self, using: str, good: bool) -> None:
        """Trust goes up and down within an exam too, as with any help."""
        self.chooser.proved(using, good)

    def _tools_here(self) -> Dict[str, int]:
        here, known = super()._tools_here(), self.mind.tools.tools.tools if self.mind.tools is not None else {}
        for i, kind in self.kinds.items():
            if kind in known and self.n_readings.get(kind, 0) >= self.KNOWS_DIAL and i not in here.values() and not self.things[i].given_up:
                here[kind] = i
        return here

    def any_of_a_sort(self, aims: List[Aim]) -> Aim:
        """
        As before, but it plays more as long as it hopes that something will come of it, and now and then it first
        asks what something is called that keeps turning up. Without that, playing leaves it no time to learn what a notebook is.
        """
        names = [a for a in aims if a.sort == NAME and len(self.met_on.get(self.kinds.get(a.thing, ""), ())) > 1]
        if names and self.rng.random() < self.ASKS:
            return names[int(self.rng.integers(len(names)))]
        play = [a for a in aims if a.sort == PLAY]
        return play[0] if play and self.rng.random() < play[0].worth else super().any_of_a_sort(aims)

    # -- Playing -------------------------------------------------------------------------------

    def aims(self) -> List[Aim]:
        return [*super().aims(), *(self._plays() if self.plays else ())]

    def _novelty(self, using: str, felt: np.ndarray) -> float:
        """How unlike everything that it has used this on so far, from 0 to 1. What does nothing to bread may do something to a rock."""
        unlike = [float(np.nanmean(np.abs(f - felt))) for u, f in self.used_on if u == using]
        return min(1.0, min(unlike, default=1.0) / self.UNLIKE_ANY)

    def _plays(self) -> List[Aim]:
        """What it would play with next, if it felt like playing."""
        far = {p: n for p, (n, _) in self._far(self.place).items()}
        near = [i for i, t in self.things.items() if not t.given_up and (i == self.held or t.place in far) and i in self.kinds]
        toys = {k: i for k in sorted({self.kinds[i] for i in near}) if (i := self._nearest(k)) is not None and i in near
                and len(self.met_on.get(k, (0, 0))) > 1 and not k.startswith("not ")}         # what is gone tomorrow is of no use
        if not toys or len(near) < 2:
            return []
        room = lambda i: self.place if i == self.held else self.things[i].place
        plays: List[Tuple[Aim, Option]] = []
        for i in self.rng.permutation(near)[:self.PLAYS_ON]:
            i, known = int(i), self.things[int(i)]
            felt = join({**self._usual(known), **(known.felt or {})})
            for kind, toy in toys.items():
                if kind != self.kinds[i]:
                    acts = far[room(i)] + self._between(room(i), room(toy)) + self.EFFORT
                    plays.append((Aim(PLAY, 0.0, thing=i, steps=(kind,)), self._as_option(PLAY, kind, self.came_of.get(kind, []), self._novelty(kind, felt), acts)))
        pries: List[Tuple[Aim, Option]] = []
        untried = min((len(self.keys.get(k, ())) for k in toys), default=0)                     # first everything once
        for place, lid in self.lids.items() if not any(map(any, self.keys.values())) else ():
            for kind, toy in toys.items() if lid in ("locked", "stuck") and place in far else ():
                tries = self.keys.get(kind, [])
                if len(tries) == untried < self.ENOUGH:
                    acts = far[room(toy)] + self._between(room(toy), place) + 2
                    pries.append((Aim(PRY, 0.0, place=place, steps=(kind,)), self._as_option(PRY, kind, tries, 1.0 / (1 + len(tries)), acts)))
        return [self._pick(some) for some in (plays, pries) if some]

    def _pick(self, some: Sequence[Tuple[Aim, Option]]) -> Aim:
        if self.picks == "any":
            return replace(some[int(self.rng.integers(len(some)))][0], worth=self.ANY_WORTH)
        self.chooser.curiosity = self.WHIM
        decision = self.chooser.choose(some[0][0].sort, [option for _, option in some])
        self.chooser.curiosity = 0.0
        self._decided[some[0][0].sort] = decision
        return next(replace(aim, worth=decision.hope) for aim, option in some if option is decision.option)

    def _as_option(self, sort: str, kind: str, came: Sequence[float], novelty: float, acts: float) -> Option:
        """What has come of it often says more than what came of it once. `fits`: how fresh it still is."""
        lately = came[-self.RECENT:]
        said = {"tool": 2 * (float(np.sum(lately)) + 1) / (len(lately) + 2) - 1} if lately else {}
        return Option(sort, kind, own=0.8 if kind in self.sketches else -0.8, said=said, unsure=novelty, fits=3.0 / (3.0 + len(came)), acts=acts)

    def _heard(self, sort: str, news: Optional[float], start: int) -> float:
        decision = self._decided.pop(sort, None)
        if news is None:
            return 0.0
        if decision is not None:
            decision.acts = self.acts - start
            self.chooser.hear([decision], news > 0.5)
        return news

    def _pursue_play(self, aim: Aim) -> float:
        start = self.acts
        return self._heard(PLAY, self._try_using(aim.thing, aim.steps[0]), start)

    def _pursue_pry(self, aim: Aim) -> float:
        start = self.acts
        return self._heard(PRY, self._try_to_open(aim.place, aim.steps[0]), start)

    def _try_using(self, thing: int, kind: str) -> Optional[float]:
        toy = self._nearest(kind)
        if kind not in self.sketches and (self._whole(toy) is None or self.kinds[toy] != kind):
            return 0.0 if self.kinds[toy] != kind else None     # not what it looks like
        surprised = self._change(thing, USE, kind)
        if surprised is None:
            return None
        episode, today = self.mind.diary.episodes[-1], self.mind.diary.episodes[self.nights[-1] if self.nights else self._moved_in:-1]
        self.used_on.append((kind, episode.before.felt))
        news = float(surprised and not any(self._same_came(e, episode) for e in today if e.using == kind))
        if self._shown:
            news = max(news, self._read_dial(thing, kind, episode))
        self.came_of.setdefault(kind, []).append(news)
        return news

    @staticmethod
    def _same_came(earlier: Episode, now: Episode) -> bool:
        """It sleeps over what it lived through before it foresees it, but it does remember what it saw a moment ago."""
        with np.errstate(invalid="ignore"):
            changed = np.abs(now.after.felt - now.before.felt) >= Consequences.SAME
            return bool((np.abs(now.after.felt - earlier.after.felt)[changed] < Consequences.SAME).all()
                        and (np.abs(earlier.after.felt - earlier.before.felt) >= Consequences.SAME).any())

    def _read_dial(self, thing: int, kind: str, episode: Episode) -> float:
        """A dial moved: link what it showed with how the thing feels. Returns 1 if that is not what it would have thought."""
        shown = same_twice(self._shown[0], self._shown[1] if len(self._shown) > 1 else self._dial(self._nearest(kind), thing))
        if shown is None:
            return 0.0                     # it says one thing and then another
        felt = [split(m.felt) for m in (episode.before, episode.after)]
        usual, looks = self._usual(self.things[thing]), (self.things[thing].looks * 2)[:2]
        takes = [{**look, **{s: np.where(np.isnan(f[s]), usual[s], f[s]) for s in f}} for look, f in zip(looks, felt)]
        user, n = self.mind.tools.tools, self.n_readings.get(kind, 0)
        riddle = n < self.KNOWS_DIAL
        if not riddle:
            quality, level = user.imagine(kind, shown)
            riddle = abs(level - float(user.feel(takes)[0][quality])) > self.OFF
        for other in self.readings.setdefault(kind, deque(maxlen=self.RECENT)):
            user.play(kind, other.takes, takes, (other.shown, shown))
        self.readings[kind].append(Reading(takes, shown))
        self.n_readings[kind] = n + 1
        return float(riddle)

    # -- Locks -----------------------------------------------------------------------------------

    def _try_to_open(self, place: int, kind: str) -> Optional[float]:
        thing = self._nearest(kind)
        if thing is None or not self._get(thing) or not self._go(place):
            return None
        facts = frozenset({("lid", self.lids[place]), ("thing", "held")})
        opened = self._until(Act("open"), lambda s: self.lids[place] == "open") is not None
        nothing = np.full(24, np.nan, np.float32)
        if self.learning:
            before = self.keys.setdefault(kind, [])
            news = float(opened and not any(before))
            before.append(opened)
            self.mind.diary.add(Episode(Moment(nothing, facts), OPEN, Moment(nothing, frozenset({("lid", self.lids[place]), ("thing", "held")})), self.where, kind))
            return news
        self._proved(kind, opened)
        if not opened:
            self.kinds[thing] = f"not {kind}"
        return 0.0

    def _look_further(self, cupboards: bool = True) -> bool:
        """Rooms, doors and shut cupboards as before; what is locked with whatever has opened a lock."""
        far = self._far(self.place)
        shut_or_new = any(p not in self.visited or any((p, d) not in self.doors for d in ("north", "south", "east", "west")) for p in far)
        if shut_or_new or not cupboards or any(l == "shut" and p in far for p, l in self.lids.items()):
            if super()._look_further(cupboards):
                return True
        if not cupboards:
            return False
        for kind in sorted((k for k, tries in self.keys.items() if any(tries)), key=lambda k: -float(np.mean(self.keys[k]))):
            if self.chooser.trust.get(kind, 1.0) < self.TRUSTED:
                continue
            for place in sorted((p for p, l in self.lids.items() if l in ("locked", "stuck") and p in far), key=lambda p: far[p][0]):
                while self.lids[place] != "open" and self._try_to_open(place, kind) is not None and not self.learning:
                    pass                                     # some other thing may be the one that it takes for the key
                if self.lids[place] == "open":
                    return True
        return False

    # -- Wishes ------------------------------------------------------------------------------------

    def _prepare(self, thing: int, goal: Goal) -> None:
        if self._whole(thing) is not None and self._is_known(self.things[thing]):      # it may not be what it looked like
            super()._prepare(thing, goal)

    def _bring_wanted(self, goal: Goal) -> None:
        """
        As before, but what can be done depends on what lies about today, so it thinks of ways once it has seen the rooms,
        and again whenever something turns up that it can use.
        """
        plans: Dict[int, Optional[Tuple[str, ...]]] = {}
        able: List[str] = []
        while True:
            looked = [i for i, t in self.things.items() if self._is_known(t) and not t.given_up]
            fine = [i for i in looked if self._fit(self.things[i], goal)({**self._usual(self.things[i]), **(self.things[i].felt or {})}) > 0]
            if not fine and self._look_further(cupboards=False):
                continue
            if (now := self._events()) != able:
                plans, able = {}, now
            for i in looked:
                if i not in plans:
                    plans[i] = () if i in fine else self._plan(i, goal)
            open_ = {i: plans[i] for i in looked if plans[i] is not None}
            if open_:
                far = self._far(self.place)
                i = min(open_, key=lambda i: (len(open_[i]), far.get(self.things[i].place, (0,))[0]))
                self._prepare(i, goal)
                self.things[i].given_up = True
            elif not self._look_further():
                break
        self._try_anyway(goal)
        self._stuck()
