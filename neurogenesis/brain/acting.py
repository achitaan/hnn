"""
Acting towards goals: learn by trying what one's actions do, then imagine a way to the goal.

`ConsequenceNet` learns what follows from each action and what that depends on. Every kind of
change that the brain witnesses gets its own neuron. It links to the action and to the facts that
were true each time, and fires when all of them are true again.

`SituationMap` holds the situations that the brain has been in or can imagine by chaining
consequences. A goal is a set of situations. Activity spreads from them backwards along the
links, one spike at a time, and the first link to fire at the present situation is the first
step of the shortest way.

`Actor` joins these to the senses. It recognises what it sees, recalls what that feels and tastes
like, remembers where things are, and searches where it has not looked yet.

Learning uses only what the two ends of a synapse did. The map's bookkeeping (which situations have
a neuron, which facts describe a situation) is computed directly, not by spiking neurons.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork, SimulationResult
from neurogenesis.world.home_world import ACTIONS, N_PLACES, Event, Goal, HomeWorld
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS

HAND = "hand"
WARMTH: Tuple[str, ...] = ("cold", "mild", "hot")
_GROUPS: Dict[str, Tuple[Any, ...]] = {
    "place": tuple(range(N_PLACES)),
    "thing": ("held", "here", "away"),
    "hand": ("free", "full"),
    "warmth": WARMTH,
    "lid": ("none", "shut", "open"),
    "harm": (False, True),
    "sensed": ("taste", "listen"),
}
Fact = Tuple[str, Any]
FACTS: Tuple[Fact, ...] = tuple((g, v) for g, values in _GROUPS.items() for v in values)
_FACT_INDEX: Dict[Fact, int] = {f: i for i, f in enumerate(FACTS)}


class Situation(NamedTuple):
    """The present as it matters for one thing that the brain has in mind."""
    place: int
    where: Any                    # a room, HAND, or None when unknown
    hand: str
    warmth: str
    lid: str                      # of the thing in mind, if that is a cupboard
    harm: bool
    sensed: Optional[str] = None  # what the last action made the brain sense of it

    def facts(self) -> FrozenSet[Fact]:
        thing = "held" if self.where == HAND else "here" if self.where == self.place else "away"
        return frozenset({
            ("place", self.place), ("thing", thing), ("hand", self.hand),
            ("warmth", self.warmth), ("lid", self.lid), ("harm", self.harm),
        })

    def after(self, effects: Sequence[Fact]) -> "Situation":
        out = self._replace(sensed=None)
        for group, value in effects:
            if group == "thing":
                out = out._replace(where=HAND if value == "held" else self.place)
            else:
                out = out._replace(**{group: value})
        return out


def _check(result: SimulationResult) -> SimulationResult:
    if not result.is_strictly_sequential():
        raise AssertionError("simultaneous spikes")
    return result


class ConsequenceNet:
    N_SPARE = 160
    ALWAYS = 0.95        # share of the times a change happened that a fact must have held to matter
    TRUST = 0.5          # least share of predictions that must have come true
    THRESHOLD = 1.95     # the action gives 1, all needed facts together give 1
    HUNCH = 1.80         # lower threshold, at which a fact may be missing if it says little

    def __init__(self, seed: int = 0):
        n = self.N_SPARE
        self.net = net = EventDrivenSpikingNetwork(seed)
        quiet = dict(tau_m=200.0, tau_ref=50.0, heterogeneity=0.0)
        net.add_population("fact", "PFC", len(FACTS), is_input=True, **quiet)
        net.add_population("action", "PMC", len(ACTIONS), is_input=True, **quiet)
        net.add_population("change", "PFC", n, theta_base=self.THRESHOLD, **quiet)
        net.add_population("next_fact", "PFC", len(FACTS), **quiet)
        for name, pre, post, size in (
            ("fact->change", "fact", "change", (len(FACTS), n)),
            ("action->change", "action", "change", (len(ACTIONS), n)),
            ("change->next_fact", "change", "next_fact", (n, len(FACTS))),
        ):
            net.add_projection(name, pre, post, w_max=1.5, weights_matrix=np.ones(size, np.float32))
        net.compile()
        net.syn_weight[:] = 0.0
        self.strength = np.zeros((len(FACTS), n), np.float32)   # how reliably a fact went with the change
        self.usual = np.full(len(FACTS), 0.5, np.float32)       # how often each fact holds anyway
        self.lived = 0
        self.seen = np.zeros(n, np.int32)
        self.fired = np.zeros(n, np.int32)
        self.right = np.zeros(n, np.int32)
        self.neuron_for: Dict[Tuple[str, Fact], int] = {}
        self.effect_of: List[int] = []
        self._belief: Dict[int, Tuple[bytes, bool]] = {}
        self.version = 0             # rises when predictions may have changed

    def _weights(self, name: str, shape: Tuple[int, int]) -> np.ndarray:
        return self.net.syn_weight[self.net.groups[name].slice].reshape(shape)

    def _trusted(self, j: int) -> bool:
        """It takes two failures, not one, to lose faith in something seen to work once."""
        return (self.right[j] + 2) / (self.fired[j] + 2) > self.TRUST

    def _run(self, facts: FrozenSet[Fact], action: str) -> SimulationResult:
        ids = [_FACT_INDEX[f] for f in sorted(facts, key=_FACT_INDEX.get)]
        ids.append(self.net.populations["action"].start_idx + ACTIONS.index(action))
        times = 0.5 + 0.05 * np.arange(len(ids))
        return _check(self.net.run(
            times, np.array(ids, np.int32), np.full(len(ids), 2.5, np.float32), t_max=12.0,
        ))

    def predict(self, facts: FrozenSet[Fact], action: str, hunch: bool = False) -> Tuple[Fact, ...]:
        """
        What the action is expected to change. Of rival expectations, the first to fire counts.
        With `hunch`, neurons are more excitable: heating has only been seen to work on mild
        things, but most things are mild, so perhaps it works on cold ones too.
        """
        change = self.net.populations["change"].slice
        self.net.theta_base[change] = self.HUNCH if hunch else self.THRESHOLD
        try:
            result = self._run(facts, action)
        finally:
            self.net.theta_base[change] = self.THRESHOLD
        offset = self.net.populations["next_fact"].start_idx
        out: Dict[str, Any] = {}
        for neuron in result.spike_neurons:
            if neuron >= offset:
                group, value = FACTS[neuron - offset]
                out.setdefault(group, value)
        return tuple(out.items())

    def learn(self, facts: FrozenSet[Fact], action: str, effects: Sequence[Fact]) -> None:
        change = self.net.populations["change"]
        fired = np.flatnonzero(self._run(facts, action).spike_counts[change.slice])
        self.fired[fired] += 1
        active = np.zeros(len(FACTS), np.float32)
        active[[_FACT_INDEX[f] for f in facts]] = 1.0
        self.lived += 1
        self.usual += (active - self.usual) / (self.lived + 1)
        for effect in effects:
            j = self.neuron_for.get((action, effect))
            if j is None:
                j = len(self.neuron_for)
                if j == self.N_SPARE:
                    raise RuntimeError("no spare neurons left for new kinds of change")
                self.neuron_for[action, effect] = j
                self._weights("action->change", (len(ACTIONS), self.N_SPARE))[ACTIONS.index(action), j] = 1.0
                self.effect_of.append(_FACT_INDEX[effect])
            self.seen[j] += 1
            self.strength[:, j] += (active - self.strength[:, j]) / self.seen[j]
            if j in fired:
                self.right[j] += 1
        for j in {*map(int, fired), *(self.neuron_for[action, e] for e in effects)}:
            # The rarer a needed fact is otherwise, the more it says
            matters = self.strength[:, j] > self.ALWAYS
            needed = matters * (1.2 - self.usual)
            trusted = self._trusted(j)
            self._weights("fact->change", (len(FACTS), self.N_SPARE))[:, j] = needed / max(needed.sum(), 1e-6)
            # A neuron that is often wrong keeps listening, so that it can prove itself later
            out = self._weights("change->next_fact", (self.N_SPARE, len(FACTS)))[j]
            out[self.effect_of[j]] = 1.5 if trusted else 0.0
            belief = matters.tobytes(), bool(trusted)
            if self._belief.get(j) != belief:
                self._belief[j] = belief
                self.version += 1

    def explain(self) -> Dict[str, List[str]]:
        """What has been learned, in words: "action: change" and the facts it needs."""
        return {
            f"{action}: {effect[0]} {effect[1]}": [
                f"{g} {v}" for i, (g, v) in enumerate(FACTS) if self.strength[i, j] > self.ALWAYS
            ]
            for (action, effect), j in self.neuron_for.items()
            if self._trusted(j)
        }


class SituationMap:
    HOP = (1.0, 1.01)       # ms per synapse; nearly equal, so that fewer steps arrive first
    MAX_SITUATIONS = 3000

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.neuron: Dict[Situation, int] = {}
        self.links: Dict[Tuple[Situation, str], Situation] = {}
        self.imagined: Set[Situation] = set()
        self._net: Optional[EventDrivenSpikingNetwork] = None
        self._found: Dict[Any, Dict[Situation, Tuple[str, float]]] = {}

    def add(self, situation: Situation, action: str, after: Situation) -> None:
        if situation == after or self.links.get((situation, action)) == after:
            return
        for s in (situation, after):
            self.neuron.setdefault(s, len(self.neuron))
        self.links[situation, action] = after
        self._net = None
        self._found.clear()

    def imagine_from(self, start: Situation, predict: Callable[[Situation, str], Situation]) -> None:
        """Follow every action in thought from `start` to everything that could come of it."""
        queue = deque([start])
        while queue and len(self.neuron) < self.MAX_SITUATIONS:
            here = queue.popleft()
            if here in self.imagined or here.sensed is not None:
                continue
            self.imagined.add(here)
            for action in ACTIONS:
                after = predict(here, action)
                self.add(here, action, after)
                if after != here:
                    queue.append(after)

    def _build(self) -> None:
        self._net = net = EventDrivenSpikingNetwork(0)
        n, m = len(self.neuron), len(self.links)
        once = dict(tau_ref=1e4, heterogeneity=0.0)      # each neuron passes the wave on once
        net.add_population("situation", "HPC", n, **once)
        net.add_population("step", "HPC", m, **once)
        into, out = np.zeros((n, m), np.float32), np.zeros((m, n), np.float32)
        self._steps = list(self.links)
        for k, (link, after) in enumerate(self.links.items()):
            into[self.neuron[after], k] = 1.5
            out[k, self.neuron[link[0]]] = 1.5
        net.add_projection("situation->step", "situation", "step", w_max=1.5, delay_range=self.HOP, weights_matrix=into)
        net.add_projection("step->situation", "step", "situation", w_max=1.5, delay_range=self.HOP, weights_matrix=out)
        net.compile()

    def first_step(self, start: Situation, wanted: Callable[[Situation], bool], key: Any = None,
                   doubted: Callable[[Situation, str], bool] = lambda s, a: False) -> Optional[Tuple[str, float]]:
        """
        The action that begins the shortest known way from `start` to a wanted situation, and how
        long the wave took to come back (longer for longer ways). None if no way is known.
        `key` names what is wanted, so that the same wave is not run twice; leave it out for
        wishes that change. Steps that are `doubted` are silenced.
        """
        if key is None or key not in self._found:
            goals = [i for s, i in self.neuron.items() if wanted(s)]
            found: Dict[Situation, Tuple[str, float]] = {}
            if goals and self.links:
                if self._net is None:
                    self._build()
                net = self._net
                net.is_lesioned[net.populations["step"].slice] = [doubted(*step) for step in self._steps]
                result = _check(net.run(
                    0.5 + 1e-4 * np.arange(len(goals)), np.array(goals, np.int32),
                    np.full(len(goals), 2.5, np.float32), t_max=200.0, max_spikes=net.n_neurons + 10,
                ))
                offset = net.populations["step"].start_idx
                for t, neuron in zip(result.spike_times, result.spike_neurons):
                    if neuron >= offset:
                        situation, action = self._steps[neuron - offset]
                        found.setdefault(situation, (action, float(t)))
            self._found[key] = found
        return self._found[key].get(start)


@dataclass
class Remembered:
    """What the brain believes about a thing it has seen today."""
    word: str
    where: Any
    warmth: str
    harm: bool
    qualities: np.ndarray
    felt: Optional[float] = None      # temperature when it was last felt to change


class Actor:
    """
    `imagines=False` keeps only situations and steps that were lived through, for comparison.
    `model` is a `SpikingCorticalTransformer`, whose senses and memories are used unchanged.
    """

    GOOD_ENOUGH = 0.6      # how strongly every wanted quality must be remembered of a thing
    ENOUGH_TRIES = 2       # one try may have slipped
    PATIENCE = 3           # times an action may fail in the same situation before giving up on the thing
    HARMFUL = 0.5
    WANDERING = 0.3        # share of the time that play is about something out of reach
    NOTICEABLE = 0.2       # the skin gets used to a temperature and answers only to a clear change

    def __init__(self, model: Any, world: HomeWorld, seed: int = 0, *, imagines: bool = True):
        self.model, self.world, self.imagines = model, world, imagines
        self.explorer = model._explorer()
        if self.explorer is None:
            raise ValueError("acting needs a brain with memories of the objects it knows")
        self.rng = np.random.default_rng(seed + 140_000)
        self.consequences = ConsequenceNet(seed)
        self.map = SituationMap()
        self.hunches = SituationMap()
        self.learning = True
        self.tried: Counter = Counter()
        self.pains = 0
        self._predicted: Dict[Tuple[FrozenSet[Fact], str, bool], Tuple[Fact, ...]] = {}
        self._version = 0
        self.wake_up()

    def move_to(self, world: HomeWorld) -> None:
        """Go on in another copy of the same home."""
        self.world = world
        self.wake_up()

    # -- Sensing ------------------------------------------------------------

    def wake_up(self) -> None:
        """A new day: where things were yesterday no longer holds."""
        self.things: Dict[int, Remembered] = {}
        self.lids: Dict[int, str] = {}
        self.looked_in: Set[int] = set()
        self.given_up: Set[Any] = set()
        self.doubted: Set[Tuple[Any, ...]] = set()     # what did not work today, against expectation
        self.failures: Counter = Counter()
        self.look_around()

    def _feels(self, temperature: float) -> str:
        """Which third of the skin's receptors for warmth answers most."""
        encoder = self.model.sensory_brain.touch_encoder
        receptors = np.exp((temperature - encoder.centers) ** 2 * encoder._inv2_sigma2)
        return WARMTH[int(np.argmax(receptors)) * len(WARMTH) // len(receptors)]

    def _recall(self, thing: int, word: str, where: Any, warmth: Optional[str] = None) -> None:
        imagined, qualities = self.model._remember(word)
        self.things[thing] = Remembered(
            word, where, warmth or self._feels(float(imagined.imagined_touch[0])),
            bool(qualities[ATTRIBUTE_WORDS.index("hazard")] > self.HARMFUL), qualities,
        )

    def look_around(self) -> None:
        world = self.world
        self.looked_in.add(world.place)
        lid = world.cupboard_here()
        if lid is not None:
            self.lids[world.place] = lid
        for thing in world.in_view():
            if thing not in self.things:
                self._recall(thing, self.explorer.closest([{"image": world.glance(thing)}])[0], world.place)
            self.things[thing].where = world.place
        if world.held is not None:
            felt = world.feel()
            known = self.things[world.held]
            if known.where != HAND:       # just picked up: the hand can correct the eye
                word = self.explorer.closest([{"image": world.glance(world.held), "touch": felt}])[0]
                self._recall(world.held, word, HAND)
            known = self.things[world.held]
            if known.felt is None or abs(float(felt[0]) - known.felt) > self.NOTICEABLE:
                known.felt = float(felt[0])
                known.warmth = self._feels(known.felt)

    def situation(self, mind: Any) -> Situation:
        """`mind` is a thing, ("cupboard", room), or None."""
        hand = "free" if self.world.held is None else "full"
        if mind is None:
            return Situation(self.world.place, None, hand, "mild", "none", False)
        if isinstance(mind, tuple):
            return Situation(self.world.place, mind[1], hand, "mild", self.lids[mind[1]], False)
        r = self.things[mind]
        return Situation(self.world.place, r.where, hand, r.warmth, "none", r.harm)

    # -- Acting and learning ------------------------------------------------

    def do(self, action: str, mind: Any) -> Event:
        """Act with something in mind, see what changed, and learn from it."""
        before = self.situation(mind)
        event = self.world.act(action, None if isinstance(mind, tuple) else mind)
        self.pains += event.hurt
        self.look_around()
        after = self.situation(mind)
        if after.where != HAND or before.where != HAND:
            # Warmth and harm were only guessed before the thing was in the hand
            before = before._replace(harm=after.harm) if not event.hurt else before
            unfelt = after._replace(warmth=before.warmth)
        else:
            unfelt = after
        if event.sensed and after.where == HAND:
            unfelt = unfelt._replace(sensed=event.sensed)
        self.tried[self._familiar(before), action] += 1
        if unfelt == before:
            self.failures[before, action] += 1
        if self.learning:
            self.consequences.learn(before.facts(), action, self._changes(before, unfelt))
            if not self.imagines:
                self.map.add(before, action, unfelt)
        return event

    @staticmethod
    def _changes(before: Situation, after: Situation) -> List[Fact]:
        out: List[Fact] = [(g, getattr(after, g)) for g in ("place", "hand", "warmth", "lid")
                           if getattr(after, g) != getattr(before, g)]
        if after.where != before.where:
            out.append(("thing", "held" if after.where == HAND else "here"))
        if after.sensed is not None:
            out.append(("sensed", after.sensed))
        return out

    @staticmethod
    def _familiar(s: Situation) -> Tuple[Any, ...]:
        thing = s.warmth if s.where == HAND else s.where == s.place
        return s.place, thing, s.hand, s.lid

    def _in_reach(self) -> List[Any]:
        out: List[Any] = list(self.world.in_view())
        if self.world.held is not None:
            out.append(self.world.held)
        if self.world.place in self.lids:
            out.append(("cupboard", self.world.place))
        return out

    def curious_action(self, mind: Any) -> str:
        """Whatever has been tried least in situations like this one."""
        counts = np.array([self.tried[self._familiar(self.situation(mind)), a] for a in ACTIONS])
        return ACTIONS[self.rng.choice(np.flatnonzero(counts == counts.min()))]

    def play(self, steps: int, *, curious: bool = True, day: int = 40) -> None:
        """Try things without any goal."""
        for step in range(steps):
            if step % day == 0:
                self.world.new_day()
                self.wake_up()
            mind = self._something_to_mind()
            self.do(self.curious_action(mind) if curious else str(self.rng.choice(ACTIONS)), mind)

    def _something_to_mind(self) -> Any:
        """Mostly what is in the hand or in reach, sometimes a thing seen elsewhere, or nothing."""
        if self.rng.random() < self.WANDERING:
            options = [*self.things, None]
        elif self.world.held is not None and self.rng.random() < 0.5:
            return self.world.held
        else:
            options = self._in_reach() or [None]
        return options[self.rng.integers(len(options))]

    # -- Reaching goals -----------------------------------------------------

    def _expect(self, situation: Situation, action: str, hunch: bool = False) -> Situation:
        key = situation.facts(), action, hunch
        if key not in self._predicted:
            self._predicted[key] = self.consequences.predict(*key)
        return situation.after(self._predicted[key])

    def _way(self, mind: Any, wanted: Callable[[Situation], bool], key: Any = None,
             hunch: bool = False) -> Optional[Tuple[str, float]]:
        start, ways = self.situation(mind), self.hunches if hunch else self.map
        if self.imagines:
            if self._version != self.consequences.version:
                self._version = self.consequences.version
                self._predicted.clear()
                self.map.clear()
                self.hunches.clear()
            ways.imagine_from(start, partial(self._expect, hunch=hunch))
        if not self.doubted:
            return ways.first_step(start, wanted, key)
        return ways.first_step(
            start, wanted, key and (key, frozenset(self.doubted)),
            lambda s, a: (self._familiar(s), a) in self.doubted,
        )

    def _experiment(self, thing: int) -> Optional[str]:
        """Take the thing in hand and try with it, all over the home, what has hardly been tried."""
        if self.things[thing].where != HAND:
            way = self._way(thing, lambda s: s.where == HAND, "in hand")
            return way and way[0]

        def untried(s: Situation) -> List[str]:
            if s.where != HAND or s.sensed is not None:
                return []
            return [a for a in ACTIONS if self.tried[self._familiar(s), a] < self.ENOUGH_TRIES]

        here = untried(self.situation(thing))
        if here:
            return here[self.rng.integers(len(here))]
        way = self._way(thing, lambda s: bool(untried(s)))
        return way and way[0]

    @staticmethod
    def promise(thing: Remembered, goal: Goal) -> float:
        """How strongly the weakest of the wanted qualities is remembered of this kind of thing."""
        return float(thing.qualities[[ATTRIBUTE_WORDS.index(q) for q in goal.qualities]].min())

    def decide(self, goal: Goal) -> Tuple[str, Any]:
        """The next action and what it is about."""
        def reached(s: Situation) -> bool:
            sensed = s.where == HAND if goal.sense == "touch" else s.sensed == goal.sense
            return sensed and goal.temperature in (None, s.warmth)

        promise = {t: self.promise(r, goal) for t, r in self.things.items() if t not in self.given_up}
        ranked = sorted(promise, key=promise.get, reverse=True)
        suitable = [t for t in ranked if promise[t] >= self.GOOD_ENOUGH]
        key = goal.sense, goal.temperature
        for thing in suitable:
            way = self._way(thing, reached, key)
            if way:
                return way[0], thing
        for hunch in (False, True) if self.imagines else (False,):
            found = self._search(hunch)
            if found:
                return found
        # There is nowhere left to look, and no sure way is known
        if self.imagines:
            for thing in suitable:
                way = self._way(thing, reached, key, hunch=True)
                if way:
                    return way[0], thing
        for thing in suitable:
            action = self._experiment(thing)
            if action:
                return action, thing
        for thing in ranked[len(suitable):]:
            way = self._way(thing, reached, key)
            if way:
                return way[0], thing
        mind = self._something_to_mind()
        return self.curious_action(mind), mind

    def _search(self, hunch: bool) -> Optional[Tuple[str, Any]]:
        """Go to the nearest room that it has not looked in today, or open the nearest shut cupboard."""
        options = []
        for p in range(N_PLACES):
            if p not in self.looked_in:
                options.append((self._way(None, lambda s, p=p: s.place == p, ("at", p), hunch), None))
        for p, lid in self.lids.items():
            mind = ("cupboard", p)
            if lid == "shut":
                options.append((self._way(
                    mind, lambda s, p=p: s.where == p and s.lid == "open", ("open", p), hunch), mind))
        options = [o for o in options if o[0]]
        if not options:
            return None
        way, mind = min(options, key=lambda o: o[0][1])
        return way[0], mind

    def pursue(self, goal: Goal, budget: int = 40) -> Optional[int]:
        """Act until the goal is reached; returns the number of steps, or None if the budget ran out."""
        for step in range(1, budget + 1):
            action, mind = self.decide(goal)
            before = self.situation(mind)
            event = self.do(action, mind)
            if event.satisfied:
                return step
            now = self.situation(mind)
            disappointed = event.sensed == goal.sense or (
                goal.sense == "touch" and now.where == HAND and goal.temperature in (None, now.warmth))
            if self.failures[before, action] >= self.PATIENCE:
                self.failures[before, action] = 0
                if action == "grab":
                    disappointed = True        # it is the thing that will not come along
                else:
                    self.doubted.add((self._familiar(before), action))
            if isinstance(mind, int) and disappointed:
                self.given_up.add(mind)
        return None
