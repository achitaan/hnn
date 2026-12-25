"""
Living in a home alone, without lessons.

`Dweller` gets a body and a brain that was brought up elsewhere: it knows everyday things, words and
tools, but nothing of this home, and it has never seen anything heated, cooled, soaked or dropped. From
then on nobody tells it what to do. It wakes up, sets itself one goal after another, and sleeps:

  go      through a door that it has not tried, or to a room that it has not seen today
  do      something to a thing (drop it, use it with something that always stands there) to see what comes of it
  make    a thing into something of which it can not tell whether a person would call it cold, or sharp, and ask
  name    find out what something is that it does not know

All four are weighed in the same way: how unsure it is of the outcome, times how much goals of this sort
have taught it lately, by the effort it takes. What it can already do for sure, and what it sees no way to do, is not
worth trying. At night it learns from its diary, and goes over the day together with older days.

When it is stuck it asks. In an errand that is: before it gives something that may not be as wished.

What it learns by living:

  doors, furniture, who the person is    remembered as numbers
  what comes of doing things             `Consequences`, spiking, from the diary
  what people call cold, sharp, ...      `Standards`, spiking, from "yes" and "no", and from what is accepted
  names of tools and the notebook        `teach_concept_online`
  new words for qualities                the shared store (`shared.words.Meanings`), from "yes" and "no"

Written by hand: the four sorts of goals and how they are weighed, how each is carried out, asking when
unsure, trying what comes nearest when it foresees no way, that a coin opens locked cupboards, and the way
errands are done (`home_player.Housekeeper`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Collection, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.benchmarks.choosing_player import ChoosingHousekeeper
from neurogenesis.benchmarks.home_player import WAYS, Housekeeper, Known, Over
from neurogenesis.brain.choosing import Chooser
from neurogenesis.brain.consequences import Consequences, State
from neurogenesis.brain.tool_use import ValueCircuit
from neurogenesis.conversation.conversation import NEW
from neurogenesis.mind.mind import Mind
from neurogenesis.shared.experience import Diary, Episode, Fact, Moment, join, split
from neurogenesis.shared.interfaces import Act, Sensed
from neurogenesis.shared.words import Meanings
from neurogenesis.transformer.reasoning import certainty, profile_of
from neurogenesis.transformer.spiking_transformer import _HEAD_OF
from neurogenesis.world.home_world import Goal
from neurogenesis.world.living_home import LivingHome
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, SensorySample

NEW_HOME = "home {}"          # in the diary; the number is that of the home
GO, DO, MAKE, NAME = "go", "do", "make", "name"
SORTS = (GO, DO, MAKE, NAME)
_FELT_HEADS = ("tactile", "taste", "acoustic")
Wanted = FrozenSet[str]             # qualities, and the name of the thing if that matters


class Bedtime(Exception):
    """The day is over."""


class Standards:
    """
    Will people say that this is cold? For each word a row of cells, tuned to how clearly the thing has the
    quality, drives neurons that fire sooner the more likely a "yes" is (`ValueCircuit`). An answer is a
    surprise if something else was hoped for, and changes the synapses that were active. At first it takes
    everything for cold that seems colder than not.
    """
    LEVELS = np.linspace(-0.6, 0.6, 13)
    YES, NO = 1.0, 0.3               # strength of a synapse at first; below 0.3 the neurons do not fire in time

    def __init__(self, words: Sequence[str], seed: int = 0):
        self.words = list(words)
        self.circuit = ValueCircuit(len(self.words) * len(self.LEVELS), seed + 99_000)
        net, group = self.circuit.net, self.circuit.net.groups["OPTION->VALUE"].slice
        level = net.syn_pre[group] % len(self.LEVELS)
        net.syn_weight[group] = np.where(self.LEVELS[level] > 0.05, self.YES, self.NO)
        self._hopes: Dict[int, float] = {}

    def _cells(self, word: str, clearly: float) -> np.ndarray:
        n, cells = len(self.LEVELS), np.zeros(self.circuit.n_cells)
        at = float(np.interp(clearly, self.LEVELS, np.arange(n)))
        low = min(int(at), n - 2)
        start = self.words.index(word) * n + low
        cells[start:start + 2] = 1 - (at - low), at - low
        return cells

    def _hope(self, cell: int) -> float:
        if cell not in self._hopes:
            self._hopes[cell] = self.circuit.hope(np.eye(self.circuit.n_cells)[cell])[0]
        return self._hopes[cell]

    def likely(self, word: str, clearly: float) -> float:
        """How likely people are to agree, from 0 to 1."""
        cells = self._cells(word, clearly)
        hoped = sum(cells[i] * self._hope(int(i)) for i in np.flatnonzero(cells))
        return float(np.clip((hoped - self.NO) / (self.YES - self.NO), 0.0, 1.0))

    def begins(self, word: str) -> float:
        """How clearly a thing must have the quality before people are more likely to agree than not."""
        agree = np.array([self.likely(word, at) for at in self.LEVELS])
        if agree.max() <= 0.5 or agree.min() > 0.5:
            return float(self.LEVELS[-1] if agree.max() <= 0.5 else self.LEVELS[0])
        i = int(np.flatnonzero(agree > 0.5)[0])           # the first one above, and how far before it the line is crossed
        return float(np.interp(0.5, agree[i - 1:i + 1], self.LEVELS[i - 1:i + 1])) if i else float(self.LEVELS[0])

    def learn(self, word: str, clearly: float, yes: bool) -> None:
        cells = self._cells(word, clearly)
        self.circuit.learn(cells, (self.YES - self.NO) * (float(yes) - self.likely(word, clearly)))
        for i in np.flatnonzero(cells):
            self._hopes.pop(int(i), None)


@dataclass(frozen=True)
class Aim:
    """Something to do with itself. `steps` are events of `Consequences`; for `do` one (action, using) instead."""
    sort: str
    worth: float
    thing: Optional[int] = None
    steps: Tuple[Any, ...] = ()
    place: Optional[int] = None


class Dweller(Housekeeper):
    UNSURE = 0.15            # below this chance, or above 1 minus this, it does not ask
    ALIKE = 0.12             # average difference in feeling below which things feel alike
    SAME = 0.08              # and below which one thing feels as it did before
    EFFORT = 8.0             # acts that any goal takes, besides walking
    LOOKS_AT = 5             # things that it thinks of changing at a time
    LATELY = 0.1             # how fast it notices that a sort of goal teaches it nothing any more
    AT_LEAST = 0.05
    REMINDERS, ROUNDS = 30, 4    # episodes of earlier days that it dreams of at night, and how often it goes over all
    HEARD, CONTRASTS, IMAGINED = 12, 6, 400    # answers before a new word is taken to mean anything; how many earlier ones it recalls
    EXPLAINS = 0.8           # share of the answers that a meaning must agree with
    STEADY = 3               # days that something stood in the same place before it is taken for furniture

    def __init__(self, mind: Mind, home: LivingHome, meanings: Optional[Meanings] = None, seed: int = 0,
                 barred: Collection[Wanted] = ()):
        """`barred` are wishes that it must not set itself, because they are kept for a test."""
        self.rng = np.random.default_rng(seed + 240_000)
        self.meanings = meanings
        self.barred = frozenset(barred)
        self.words = [w for w in ATTRIBUTE_WORDS if _HEAD_OF[w] in _FELT_HEADS]
        self.standards = Standards(self.words, seed)
        self.wondering: Dict[str, List[Tuple[np.ndarray, bool]]] = {}   # new words, and the answers so far
        self.means: Dict[str, str] = {}                                 # those that it has found out
        self.learning = True
        self.chooses: Callable[[List[Aim]], Aim] = self.any_of_a_sort     # as good as `most_worth`, and simpler
        self.taught_lately = {sort: 1.0 for sort in SORTS}
        self.done: List[Tuple[np.ndarray, str, Optional[str]]] = []     # what it did, and what the thing felt like
        self.stood: Dict[int, Tuple[int, Set[int]]] = {}                # where something always was, and on which days
        self.who: Optional[Set[int]] = None                             # who may have answered
        self.silent: Set[int] = set()                                   # rooms where nobody answered today
        self.no_use: Set[str] = set()                                   # words that people do not answer about
        self.nights: List[int] = []                                     # how much was in the diary each night
        self.dreams = True
        # It may have lived elsewhere before. The doors, rooms and things of that home are not here
        self.where = NEW_HOME.format(home.seed)
        self._moved_in = len(mind.diary)
        known = mind.model.consequences
        self.elsewhere = frozenset() if known is None else frozenset(known.doings)
        self.days = self.acts = self.errands = 0
        self.bedtime: Optional[int] = None
        self._foreseen: Dict[Tuple[bytes, str], State] = {}
        self._profile: Tuple[Optional[State], np.ndarray] = None, np.empty(0)      # of what it thought of last
        self.log: List[Tuple[int, Aim, float]] = []
        super().__init__(mind, home)
        if meanings is not None:
            self.imagine_words()

    # -- Noticing --------------------------------------------------------------------

    def _wake(self) -> None:
        self.answers: Dict[Tuple[int, str], bool] = {}
        self.whole: Dict[int, np.ndarray] = {}           # what a thing felt like by all senses, until something is done to it
        self.asked_names: Set[int] = set()
        self.silent = set()
        self.tried: Dict[int, List[Tuple[np.ndarray, Optional[str]]]] = {}
        self.lost: Set[int] = set()                      # what it could not get hold of again
        self.odd: Set[int] = set()                       # what does not feel like what it looks like
        super()._wake()

    def _notice(self, sensed: Sensed) -> Sensed:
        came, met = sensed.place not in self.visited, self.person_at is not None
        for i in sensed.seen:
            if i == sensed.held:
                self.stood.pop(i, None)
                self.furniture.pop(i, None)
            elif i not in sensed.lids:
                place, days = self.stood.get(i, (sensed.place, set()))
                if place != sensed.place:
                    days = set()
                    self.furniture.pop(i, None)
                self.stood[i] = sensed.place, days | {self.days}
                if len(self.stood[i][1]) >= self.STEADY and i != self.person:
                    self.furniture[i] = sensed.place
                    self.things.pop(i, None)
        super()._notice(sensed)
        if came and self.person_at is None and self.person is None or self.learning and not met and self.person_at is not None:
            self._call_out()
        return sensed

    def _do(self, act: Act) -> Sensed:
        if self.bedtime is not None and self.acts >= self.bedtime:
            raise Bedtime
        self.acts += 1
        start = self.place
        sensed = super()._do(act)
        if act.name in WAYS and self.place != start:
            self.doors[start, act.name] = self.place
        return sensed

    def _say(self, words: str, about: Optional[int] = None) -> Tuple[str, ...]:
        if self.home.task is not None and self.home.done is not None:
            raise Over
        if self.bedtime is not None and self.acts >= self.bedtime:
            raise Bedtime
        self.acts += 1
        return self.home.ask(words, about).heard

    def _call_out(self) -> None:
        """Is anybody here? Whoever is always there when somebody answers is the one."""
        here = {i for i in self.home.look().seen if i not in self.lids_of(self.place) and i != self.held}
        heard = self._say("what do you want ?")
        if heard:
            self._wonder(heard)
            self.person_at = self.place
            self.who = here if self.who is None else self.who & here
            if len(self.who) == 1:
                self.person = next(iter(self.who))
                self.furniture.pop(self.person, None)
                self.things.pop(self.person, None)
        else:
            self.silent.add(self.place)

    def lids_of(self, place: int) -> Set[int]:
        return {i for i, p in self.furniture.items() if p == place and p in self.lids}

    def _look_further(self, cupboards: bool = True) -> bool:
        """As before, but it also goes through doors that it does not know yet."""
        far = self._far(self.place)
        rooms = [(n, 0, p) for p, (n, _) in far.items() if p not in self.visited]
        untried = [(n, 1, p) for p, (n, _) in far.items() if any((p, d) not in self.doors for d in WAYS)]
        if not rooms and untried:
            return self._try_door(min(untried)[2])
        return super()._look_further(cupboards)

    def _try_door(self, place: int) -> bool:
        if not self._go(place):
            return False
        way = next((d for d in WAYS if (place, d) not in self.doors), None)
        if way is not None and self._until(Act(way), lambda s: s.place != place) is None:
            self.doors[place, way] = place
        return True

    # -- Feeling and changing things ---------------------------------------------------

    def _whole(self, thing: int) -> Optional[np.ndarray]:
        """What it feels like by all senses; NaN for a sense that failed."""
        if not self._get(thing):
            return None
        if thing not in self.whole:
            self._sense_all_truly(thing)
        return self.whole.get(thing)

    def _sense_all_truly(self, thing: int) -> None:
        known = self.things[thing]
        known.felt = None
        for act, sense in (("taste", "taste"), ("listen", "sound")):
            self._until(Act(act), lambda s: s.felt is not None and sense in s.felt)
        self.whole[thing] = join(known.felt or {})
        if self.learning and thing not in self.odd | self.asked_names and not np.isnan(self.whole[thing]).any():
            if self.explorer.closest([{**look, **known.felt} for look in (known.looks * 2)[:2]])[1] > self.explorer.NEW_ABOVE:
                self.odd.add(thing)
        usual = self._usual(known)
        known.felt = {**usual, **(known.felt or {})}

    def _facts(self) -> FrozenSet[Fact]:
        held = self.held is not None
        return frozenset({("place", self.place), ("thing", "held" if held else "here"), ("hand", "full" if held else "free")})

    def _change(self, thing: int, action: str, using: Optional[str]) -> Optional[bool]:
        """
        Do something to a thing, feel it before and after, and remember it. Returns whether that was a
        surprise, or None if it could not be done.
        """
        before = self._whole(thing)
        if before is None:
            return None
        device = None if using is None else int(using.split()[1])
        if device is not None and not self._go(self.furniture.get(device)):
            return None
        facts, known = self._facts(), self.mind.model.consequences
        event = known.known_as(action, using, facts) if known is not None else None
        expected = join(self._foresee(split(before), event)) if event is not None else before
        for _ in range(2):                                # one act may slip
            self._do(Act(action, thing, device))
            if self.held is None:
                self._until(Act("grab", thing), lambda s: self.held == thing or s.hurt, 4)
                break
            felt = self.things[thing].felt["touch"]
            if np.nanmax(np.abs(felt - before[:len(felt)])) > 0.2:
                break
        self.tried.setdefault(thing, []).append((before, event))
        self.whole.pop(thing, None)
        self.answers = {k: v for k, v in self.answers.items() if k[0] != thing}
        if self.held != thing:
            self.things[thing].given_up = True
            return None
        self._sense_all_truly(thing)
        after = self.whole[thing]
        if self.learning:
            self.done.append((before, action, using))
            self.mind.diary.add(Episode(Moment(before, facts), action, Moment(after, self._facts()), self.where, using))
        with np.errstate(invalid="ignore"):
            return bool((np.abs(after - expected) >= Consequences.SAME).any())

    def _has_tried(self, thing: int, state: State, event: str) -> bool:
        """Whether it did this today to the same thing while it felt the same. That will not become any better."""
        felt = join(state)
        return any(e == event and np.nanmean(np.abs(f - felt)) < self.SAME for f, e in self.tried.get(thing, ()))

    def _foresee(self, state: State, event: str) -> State:
        key = join(state).tobytes(), event
        if key not in self._foreseen:
            self._foreseen[key] = self.mind.model.consequences.foresee(state, event)
        return self._foreseen[key]

    def _works(self, event: str) -> float:
        """How often that came to anything."""
        doing = self.mind.model.consequences.doings.get(event)
        return 1.0 if doing is None else doing.reliable

    def _events(self) -> List[str]:
        """What it knows how to bring about in this home."""
        known = self.mind.model.consequences
        if known is None:
            return []
        steps = {e: known.step(e) for e in known.events if e not in self.elsewhere and (e not in known.doings or known.doings[e].reliable > known.TRUST)}
        return [e for e, s in steps.items() if (s.action in self.home.actions if s.using is None else int(s.using.split()[1]) in self.furniture)]

    # -- What people call cold ----------------------------------------------------------

    def _chance(self, word: str, state: State, thing: Optional[int] = None) -> float:
        """That somebody will agree that a thing which feels so is `word`."""
        if thing is not None and (thing, word) in self.answers:
            return float(self.answers[thing, word])
        if word in self.wondering:
            return 0.5
        return self.standards.likely(word, self._clearly(word, state))

    def _clearly(self, word: str, state: State) -> float:
        """How clearly something that feels so has this quality, before asking what people think of it."""
        last, profile = self._profile
        if last is not state:
            profile = profile_of(self.mind.model, state)
            self._profile = state, profile
        return certainty(profile, word)

    def _ask_whether(self, thing: int, word: str) -> Optional[bool]:
        """Ask the person, who is here, about what is in the hand. Returns the answer."""
        heard = self._say(f"is it {word} ?", thing)
        if not heard or heard[0] not in ("yes", "no"):
            if heard:
                self.no_use.add(word)
            return None
        yes = heard[0] == "yes"
        self.answers[thing, word] = yes
        self._hear_judged(thing, word, yes)
        return yes

    def _hear_judged(self, thing: int, word: str, yes: bool) -> None:
        if not self.learning or self.things[thing].felt is None:
            return
        state = self.things[thing].felt
        if word not in self.wondering:
            self.standards.learn(word, self._clearly(word, state), yes)
            return
        heard = self.wondering[word]
        heard.append((join(state), yes))
        for other, was in heard[:-1][-self.CONTRASTS:]:          # what sets apart that which is so from that which is not
            if was is not yes:
                this, that = (heard[-1][0], other) if yes else (other, heard[-1][0])
                self.meanings.hear((word,), Moment(that), Moment(this))
        found = self.meanings.like(word, self.words) if len(heard) >= self.HEARD else None
        agree = [(self._chance(found, split(felt)) > 0.5) is was for felt, was in heard] if found is not None else []
        if agree and np.mean(agree) >= self.EXPLAINS:            # otherwise it goes on asking
            self.means[word] = found
            del self.wondering[word]

    def _wonder(self, heard: Sequence[str]) -> None:
        """Words that somebody said and that it does not know; it will ask about them."""
        if self.meanings is None or not self.learning:
            return
        for w in heard:
            if w.isalpha() and w not in self.means and w not in self.wondering and self.mind.listener.sort_of(w) == NEW:
                self.wondering[w] = []

    def imagine_words(self) -> None:
        """
        Words for qualities that mean nothing in the shared store yet, as in a brain whose skills never shared any:
        it pictures things that are so and things that are not.
        """
        if not (words := [w for w in self.words if not self.meanings.sure(w)]):
            return
        things = [self._usual(Known(None, [], w, 0.0)) for w in sorted(self.model.sensory_brain.noun_word_to_slot)]
        for word in words:
            so = [self._chance(word, s) > 0.5 for s in things]
            for i, j in self.rng.integers(len(things), size=(self.IMAGINED, 2)):
                if so[i] and not so[j]:
                    self.meanings.hear((word,), Moment(join(things[j])), Moment(join(things[i])))

    # -- Goals of its own ---------------------------------------------------------------

    def live(self, days: int, acts: int = 200, errands: Optional[Callable[[int], Tuple[str, int]]] = None) -> None:
        """
        So many days of so many acts each, and the nights after them. With `errands` it does not choose
        for itself: that gives the kind and number of the n-th task that somebody sets it.
        """
        for _ in range(days):
            self.days += 1
            self.bedtime = self.acts + acts
            try:
                if errands is None:
                    self.home.new_day()
                    self._wake()
                    while True:
                        self._pursue(self.chooses(self.aims()))
                while True:
                    self.home.begin(*errands(self.errands))
                    self.errands += 1
                    self.do_task()
            except Bedtime:
                pass
            self.bedtime = None
            self.sleep()

    def sleep(self) -> None:
        """Learn from the day, and go over it together with some of what happened on earlier days."""
        diary, yesterday = self.mind.diary, self.nights[-1] if self.nights else self._moved_in
        if self.mind.model.consequences is None:
            self.mind.model.consequences = Consequences(self.mind.model.seed, backend=self.mind.model.backend)
        known, new = self.mind.model.consequences, diary.episodes[yesterday:]
        earlier = [e for e in diary.episodes[self._moved_in:yesterday] if e.where == self.where]
        for episode in new:
            known.live(episode)
        kept = list(known.lived)
        if self.dreams:
            known.go_over([*new, *Diary(earlier).sample(self.REMINDERS, self.rng)], self.rng, self.ROUNDS, remembered=[*earlier, *new])
        known.lived = kept      # the diary has these days; here they would crowd out what it remembers of the workbench
        self.nights.append(len(diary))
        self.mind._learned_from = len(diary)            # so that `Mind.sleep` does not take it all in again
        self._foreseen.clear()

    def most_worth(self, aims: List[Aim]) -> Aim:
        return max(aims, key=lambda a: a.worth)

    def any_of_a_sort(self, aims: List[Aim]) -> Aim:
        """Whichever sort of goal, and whichever goal of that sort."""
        sorts = sorted({a.sort for a in aims})
        sort = sorts[self.rng.integers(len(sorts))]
        some = [a for a in aims if a.sort == sort]
        return some[self.rng.integers(len(some))]

    def aims(self) -> List[Aim]:
        far = {p: n for p, (n, _) in self._far(self.place).items()}

        def aim(sort: str, unsure: float, walk: float, **what: Any) -> Aim:
            lately = max(self.taught_lately[sort], self.AT_LEAST)
            return Aim(sort, unsure * lately / (self.EFFORT + walk), **what)

        out = []
        for p, n in far.items():
            if any((p, d) not in self.doors for d in WAYS):
                out.append(aim(GO, 1.0, n, place=p))
            elif p not in self.visited:
                out.append(aim(GO, 0.5, n, place=p))
        for p, lid in self.lids.items():
            if lid == "shut" and p in far:
                out.append(aim(GO, 0.5, far[p], place=p))
        loose = [i for i, t in self.things.items() if not t.given_up and (i == self.held or t.place in far)]
        where = lambda i: self.place if i == self.held else self.things[i].place
        talks = self.person_at in far
        for i in self.rng.permutation(loose)[:self.LOOKS_AT] if loose else ():
            i = int(i)
            known, start = self.things[i], far[where(i)]
            state = {**self._usual(known), **(known.felt or {})}
            felt = join(state)
            for action, using in self._doable():
                walk = start if using is None else start + self._between(where(i), self.furniture[int(using.split()[1])])
                times = sum(a == action and u == using and np.nanmean(np.abs(f - felt)) < self.ALIKE for f, a, u in self.done)
                out.append(aim(DO, 1.0 / (1 + times), walk, thing=i, steps=(action, using)))
            if not talks:
                continue
            to_person = self._between(where(i), self.person_at)
            if (not self._is_known(known) or i in self.odd) and i not in self.asked_names:
                out.append(aim(NAME, 1.0, start + to_person, thing=i))
            for steps, end, sure, walk in self._ways_from(where(i), state):
                unsure = sum(sure * 4 * p * (1 - p) for q in self._askable(known.word) for p in (self._chance(q, end, i if not steps else None),)
                             if self.UNSURE < p < 1 - self.UNSURE)
                if unsure > 0:
                    out.append(aim(MAKE, min(unsure, 1.0), start + walk, thing=i, steps=steps))
        return out or [Aim(GO, 0.0, place=int(self.rng.choice(sorted(far))))]

    def _between(self, start: Optional[int], end: Optional[int]) -> int:
        return self._far(start).get(end, (20,))[0] if start is not None else 20

    def _doable(self) -> List[Tuple[str, Optional[str]]]:
        return [("drop", None), *(("use", f"thing {d}") for d in sorted(self.furniture))]

    def _askable(self, name: str) -> List[str]:
        """Words that it may ask about for this thing; not those that are kept for a test."""
        return [*self.wondering, *(q for q in self.words if q not in self.no_use and frozenset({name, q}) not in self.barred)]

    def _ways_from(self, place: Optional[int], state: State) -> Iterable[Tuple[Tuple[str, ...], State, float, int]]:
        """What could be made of it: as it is, by any one event, and by a few pairs of events."""
        yield (), state, 1.0, self._between(place, self.person_at)
        events = self._events()
        for e in events:
            yield (e,), self._foresee(state, e), self._works(e), self._walk(place, (e,))
        if len(events) > 1:
            for _ in range(3):
                pair = tuple(str(e) for e in self.rng.choice(events, 2, replace=False))
                after = self._foresee(self._foresee(state, pair[0]), pair[1])
                yield pair, after, self._works(pair[0]) * self._works(pair[1]), self._walk(place, pair)

    def _walk(self, place: Optional[int], steps: Sequence[str]) -> int:
        walk = 0
        for e in steps:
            using = self.mind.model.consequences.step(e).using
            if using is not None:
                room = self.furniture[int(using.split()[1])]
                walk, place = walk + self._between(place, room), room
        return walk + self._between(place, self.person_at) + 4 * len(steps)

    def _pursue(self, aim: Aim) -> None:
        before = self.acts
        taught = {GO: self._pursue_go, DO: self._pursue_do, MAKE: self._pursue_make, NAME: self._pursue_name}[aim.sort](aim)
        self.log.append((self.days, aim, taught))
        self.taught_lately[aim.sort] += self.LATELY * (taught - self.taught_lately[aim.sort])
        if self.acts == before:                    # nothing came of it; do not think of the same again and again
            if aim.thing is not None:
                self.things[aim.thing].given_up = True
            self._do(Act(str(self.rng.choice(WAYS))))

    def _pursue_go(self, aim: Aim) -> float:
        if any((aim.place, d) not in self.doors for d in WAYS):
            self._try_door(aim.place)
            return 1.0
        if not self._go(aim.place):
            return 0.0
        if self.lids.get(aim.place) == "shut" and self._until(Act("open"), lambda s: self.lids[aim.place] == "open") is None:
            self.lids[aim.place] = "stuck"
        return 0.5

    def _pursue_do(self, aim: Aim) -> float:
        action, using = aim.steps
        return float(bool(self._change(aim.thing, action, using)))

    def _pursue_make(self, aim: Aim) -> float:
        for event in aim.steps:
            step = self.mind.model.consequences.step(event)
            if self._change(aim.thing, step.action, step.using) is None:
                return 0.0
        if self._whole(aim.thing) is None or not self._go(self.person_at):
            return 0.0
        thing, taught = self.things[aim.thing], 0.0
        for word in self._askable(thing.word):
            chance = self._chance(word, thing.felt, aim.thing)
            if self.UNSURE < chance < 1 - self.UNSURE:
                yes = self._ask_whether(aim.thing, word)
                if yes is not None:
                    taught = max(taught, abs(float(yes) - chance))
        return taught

    def _pursue_name(self, aim: Aim) -> float:
        """Bring it to the person and ask. A name heard on two days is worth learning. Something known may only have been hot."""
        i, known = aim.thing, self.things[aim.thing]
        self.asked_names.add(i)
        if not self._get(i):
            return 0.0
        looked_like = known.word
        self._look_closer(i)
        if self._is_known(known) or not self._go(self.person_at):
            return 0.0
        said = self._say("what is this ?", i)
        if len(said) != 5 or said[:3] != ("it", "is", "a"):
            return 0.0
        word, nouns = said[3], self.model.sensory_brain.noun_word_to_slot
        if word in nouns:
            known.word, known.strangeness = word, 0.0
            return float(word != looked_like)
        self.names[word] += 1
        if self.names[word] < 2:
            return 0.0
        self.model.teach_concept_online(word, views=[SensorySample(concept=word, words=(word,), **take) for take in known.takes])
        self.mind.listener.little.discard(word)
        self.taught.add(word)
        return 1.0

    # -- Errands --------------------------------------------------------------------------

    def _unknown_name(self, words: str) -> Optional[str]:
        return None if any(w in self.means for w in words.split()) else super()._unknown_name(words)

    def _wish(self, words: str) -> Goal:
        return super()._wish(" ".join(self.means.get(w, w) for w in words.split()))

    def _bring_wanted(self, goal: Goal) -> None:
        super()._bring_wanted(goal)
        self._try_anyway(goal)
        self._stuck()

    def _bring_most(self, words: str, kind: str) -> None:
        super()._bring_most(words, kind)
        self._stuck()

    def _bring_named(self, name: str) -> None:
        super()._bring_named(name)
        self._stuck()

    def _try_anyway(self, goal: Goal) -> None:
        """
        It foresees no way that will do. What it foresees may be wrong, so it tries what comes nearest, feels
        what became of the thing, and gives it if it is as wished after all.
        """
        while True:
            hopes = {i: self._nearest_way(i, goal) for i, t in self.things.items()
                     if i not in self.lost and self._is_known(t) and goal.thing in (None, t.word)}
            if not (hopes := {i: h for i, h in hopes.items() if h is not None}):
                return
            thing = max(hopes, key=lambda i: hopes[i][0])
            step = self.mind.model.consequences.step(hopes[thing][1][0])
            if self._change(thing, step.action, step.using) is None:
                self.lost.add(thing)
            elif self._plan(thing, goal) is not None:
                self._prepare(thing, goal)

    def _nearest_way(self, i: int, goal: Goal) -> Optional[Tuple[float, Tuple[str, ...]]]:
        """The one or two events that bring it nearest to what is wished, and how near."""
        thing = self.things[i]
        state = {**self._usual(thing), **(thing.felt or {})}
        wanted = [*goal.qualities, *([goal.temperature] if goal.temperature else [])]

        def near(state: State) -> float:
            return min([self._clearly(q, state) for q in wanted] + [-self._clearly(q, state) for q in (goal.avoid,) if q], default=0.0)
        ways = [((e,), self._foresee(state, e)) for e in self._events() if not self._has_tried(i, state, e)]
        ways += [((*done, e), self._foresee(s, e)) for done, s in ways for e in self._events()]
        return max(((near(s), done) for done, s in ways), key=lambda w: (w[0], -len(w[1])), default=None)

    def _stuck(self) -> None:
        """It knows no way to do what it was asked. The rest of the time it tries things out, to know better next time."""
        while self.learning:
            self._pursue(self.chooses([a for a in self.aims() if a.sort in (GO, DO, NAME)] or self.aims()))

    def _fit(self, thing: Known, goal: Goal) -> Callable[[State], float]:
        """How sure it is that a thing which feels so will be taken for what was asked for."""
        i = next((n for n, t in self.things.items() if t is thing), None)
        now = {**self._usual(thing), **(thing.felt or {})}
        wanted = [*goal.qualities, *([goal.temperature] if goal.temperature else [])]

        def fit(state: State) -> float:
            if goal.thing not in (None, thing.word):
                return -1.0
            own = i if state is now or all(np.array_equal(state[s], now[s]) for s in now) else None
            chances = [self._chance(q, state, own) for q in wanted]
            if goal.avoid:
                chances.append(1 - self._chance(goal.avoid, state, own))
            return min(chances, default=1.0) - 0.5
        return fit

    def _plan(self, i: int, goal: Goal) -> Optional[Tuple[str, ...]]:
        thing = self.things[i]
        state = {**self._usual(thing), **(thing.felt or {})}
        fit = self._fit(thing, goal)
        if fit(state) > 0:
            return ()
        if goal.thing not in (None, thing.word):
            return None
        reached: List[Tuple[Tuple[str, ...], State]] = [((), state)]
        for _ in range(2):
            reached = [((*done, e), self._foresee(s, e)) for done, s in reached for e in self._events()
                       if done or not self._has_tried(i, state, e)]
            best = max(reached, key=lambda r: fit(r[1]), default=None)
            if best is not None and fit(best[1]) > 0:
                return best[0]
        return None

    def _prepare(self, thing: int, goal: Goal) -> None:
        """Take it, feel it, change it step by step while feeling again, and bring it once it seems as wished."""
        wanted = [*goal.qualities, *([goal.temperature] if goal.temperature else []), *([goal.avoid] if goal.avoid else [])]
        for _ in range(6):
            if self._whole(thing) is None:
                return
            steps = self._plan(thing, goal)
            if steps is None:
                return
            if steps:
                step = self.mind.model.consequences.step(steps[0])
                if self._change(thing, step.action, step.using) is None:
                    return
                continue
            state = self.things[thing].felt
            unsure = [q for q in wanted if (thing, q) not in self.answers and self.UNSURE < self._chance(q, state, thing) < 1 - self.UNSURE]
            if not unsure:
                self._give(thing)
                return
            while self.person_at is None and self._look_further(cupboards=False):
                pass
            if not self._go(self.person_at):
                return
            if self._ask_whether(thing, unsure[0]) is None:          # nobody answers
                self._give(thing)
                return

    def _give(self, thing: int) -> bool:
        try:
            return super()._give(thing)
        except Over:
            if self.learning and self.home.task.goal is not None and self.things[thing].felt is not None:
                self._learn_from_gift(thing, self.home.task.words, bool(self.home.done))
            raise

    def _learn_from_gift(self, thing: int, words: str, accepted: bool) -> None:
        """If it was right, all that was wished for was; if not, the least sure of it was wrong."""
        goal = self._wish(words)
        state = self.things[thing].felt
        said = {q: True for q in (*goal.qualities, *((goal.temperature,) if goal.temperature else ()))}
        if goal.avoid:
            said[goal.avoid] = False
        if not accepted:
            chance = {q: self._chance(q, state) if yes else 1 - self._chance(q, state) for q, yes in said.items() if (thing, q) not in self.answers}
            if goal.thing is not None or not chance:         # it may have been the wrong thing altogether
                return
            least = min(chance, key=chance.get)
            said = {least: not said[least]}
        for q, yes in said.items():
            self._hear_judged(thing, q, yes)

    def _strangest(self, place: Optional[int] = None) -> List[int]:
        return [i for i in super()._strangest(place) if i not in self.furniture]


class Resident(Dweller, ChoosingHousekeeper):
    """
    The brain with every skill, living alone: what it finds out by living as `Dweller` does, and when it is sent on an
    errand, the circuit that it learned to choose help with (`Mind.chooser`) decides what to go by. Practising that
    takes errands, so it has to be done before (`ChoosingHousekeeper.practise`), in another home.

    In a wish, how clearly a thing is cold counts from where people here begin to call things cold (`Standards`).
    """
    FORESEES_ONCE = False           # it goes on learning

    def __init__(self, mind: Mind, home: LivingHome, meanings: Optional[Meanings] = None, seed: int = 0,
                 barred: Collection[Wanted] = ()):
        super().__init__(mind, home, meanings if meanings is not None else mind.meanings, seed, barred)
        if mind.chooser is not None:
            self.chooser = mind.chooser
        else:
            mind.chooser = self.chooser

    def _marks(self, goal: Goal, state: State) -> Dict[str, float]:
        marks = {q: self._clearly(q, state) - self.standards.begins(q) for q in (*goal.qualities, *([goal.temperature] if goal.temperature else []))}
        if goal.avoid:
            marks["not " + goal.avoid] = self.standards.begins(goal.avoid) - self._clearly(goal.avoid, state)
        return marks

    def _prepare(self, thing: int, goal: Goal) -> None:
        ChoosingHousekeeper._prepare(self, thing, goal)

    def _feels(self, thing: int) -> State:
        self._whole(thing)
        return self.things[thing].felt

    def _way_on(self, goal: Goal, state: State, sure: float) -> Optional[Tuple[str, ...]]:
        fit = lambda s: min(self._marks(goal, s).values(), default=1.0) - sure
        reached: List[Tuple[Tuple[str, ...], State]] = [((), state)]
        for _ in range(2):
            reached = [((*done, e), self._foresee(s, e)) for done, s in reached for e in self._events()
                       if done or not self._has_tried(self.held, state, e)]
            best = max(reached, key=lambda r: fit(r[1]), default=None)
            if best is not None and fit(best[1]) > 0:
                return best[0]
        return None

    def _cause(self, thing: int, event: str) -> bool:
        step = self.mind.model.consequences.step(event)
        return self._change(thing, step.action, step.using) is not None

    def _is_it(self, thing: int, wanted: Sequence[str]) -> float:
        if not self._get(thing) or not self._go(self.person_at):
            return 0.0
        speaks = 1.0
        for q in wanted:
            word = q.removeprefix("not ")
            yes = self.answers[thing, word] if (thing, word) in self.answers else self._ask_whether(thing, word)
            if yes is None:
                speaks = 0.0
            elif yes == q.startswith("not "):
                return -1.0
        return speaks
