"""
What happens to a thing when something is done to it.

`Consequences` is a small spiking network that watches an object being heated, cooled, soaked
or dropped, and learns how the way it felt before decides how it feels after. It knows nothing
about which object it is, only how it feels, so what it learns carries over to objects it has
never seen anything happen to. What it foresees can be fed back in, which lets it think several
steps ahead.

  FEELING  how warm, hard, wet, sweet, loud ... the thing is now (5 tuned cells per sensation)
  EVENT    the word for what is being done, one cell per word
  CASE     fires only when its feeling and its event come together
  OUTCOME  per sensation six cells: it stays as it was, or ends up at one of five levels

Only CASE->OUTCOME is plastic, by the engine's spike-timing rule. When an outcome is a surprise,
the cell for what really happened fires just after the cases that led there (they strengthen)
and the wrongly expected one just before (they weaken). Whatever was foreseen clearly is left
alone. The surprise is noticed at each outcome cell separately; no error travels backwards.

It also learns from a `Diary` (`live`), whatever skill wrote it. There the same act can do different
things: at home "use" heats in one room, cools in another and mostly does nothing. So every way of
doing something that changes how things feel gets an EVENT cell of its own (`Doing`), first with all
the facts of that occasion. When the same comes about without one of them, that fact is dropped.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork
from neurogenesis.shared.experience import Episode, Fact, Moment, join, split

State = Dict[str, np.ndarray]
FELT: Tuple[Tuple[str, int], ...] = (("touch", 8), ("taste", 10), ("sound", 6))
N_FELT = sum(n for _, n in FELT)


def _join(state: State) -> np.ndarray:
    return np.concatenate([np.asarray(state[s], dtype=np.float32) for s, _ in FELT])


def _split(v: np.ndarray) -> State:
    ends = np.cumsum([n for _, n in FELT])[:-1]
    return {s: part.astype(np.float32) for (s, _), part in zip(FELT, np.split(v, ends))}


@dataclass
class Doing:
    """An act that changes how things feel, and the facts that it takes."""
    action: str
    using: Optional[str] = None
    needs: FrozenSet[Fact] = frozenset()
    done: float = 0.0            # how often lately it was expected to change something, or did ...
    worked: float = 0.0          # ... and how often it did
    like: Optional[str] = None   # another event that it was found to do the same as

    @property
    def reliable(self) -> float:
        return (self.worked + 1) / (self.done + 1)


class Step(NamedTuple):
    """Something to do in a plan. `needs` are the facts that have to be true for it to work."""
    action: str
    using: Optional[str] = None
    needs: FrozenSet[Fact] = frozenset()


class Consequences:
    MAX_EVENTS = 8       # at first; there is room for twice as many whenever it runs out
    TUNED = 5            # cells per sensation, evenly spread from none to full
    THETA = 10.0         # evidence and push are far above the 0.003 below which the engine ignores a spike
    ENDS = 6             # outcome cells per sensation: stays, and one per level
    WIDTH = 0.14         # how broadly each is tuned
    VOLLEYS = 4          # spikes of a cell whose favourite value is felt
    SAME = 0.20          # a change smaller than this goes unnoticed
    LEVELS = np.linspace(0.0, 1.0, 5)   # how strong a sensation can end up
    NEAR = 0.15          # a level this close to what was felt describes it
    LR = 0.05
    LEAD_MS = 3.0        # an outcome is foreseen clearly when it comes this far ahead of the others
    SURE_MS = 4.0        # and this far ahead, it is sure of it
    GAIN = 0.10          # one spike through a full-strength synapse
    FELT_ANYWAY = ("warmth", "harm")   # facts that say no more than FEELING does
    ALIKE = 0.5          # share of the changes that must be as foreseen for a doing to be the same as an earlier one
    EXPLAINED = 0.7      # share that one doing must foresee to stand for two
    JOINS, JOINING = 2, 4   # with how many others it is tried, and how often it goes over everything then
    REMINDS = 0.8        # share of its changes that something else must explain to be reminded of that
    MEMORY = 0.9         # how much of its record a doing keeps from one time to the next
    TRUST = 0.5          # share of times that it must have worked
    PUSH_FROM, PUSH_MS, PUSH = 26.0, 95.0, 0.12   # long enough to make even a cell without evidence fire

    def __init__(self, seed: int = 0, backend: str = "cpp", room: int = MAX_EVENTS) -> None:
        self.backend = backend
        self.seed = seed
        self.events: Dict[str, int] = {}
        self.doings: Dict[str, Doing] = {}                # those events that were found in a diary
        self.seen = 0
        self.lived: List[Tuple[State, str, State]] = []   # memories to go over when learning more
        self._build(room)

    def _build(self, room: int) -> None:
        """A network with room for so many kinds of event."""
        self.room, seed = room, self.seed
        self.sensed = np.ones((room, N_FELT), bool)       # which sensations it ever felt before and after an event
        n_feel = N_FELT * self.TUNED
        net = EventDrivenSpikingNetwork(seed=seed + 7100)
        quick = dict(tau_m=2.0, theta_adapt_inc=0.0, tau_ref=1.0, heterogeneity=0.0, v_reset=0.0)
        net.add_population("FEELING", "consequences", n_feel, is_input=True, **quick)
        net.add_population("EVENT", "consequences", room, is_input=True, **quick)
        net.add_population("CASE", "consequences", room * n_feel, theta_base=1.4, **quick)
        net.add_population(
            "OUTCOME", "consequences", N_FELT * self.ENDS, tau_m=400.0, tau_ref=300.0,
            theta_base=self.THETA, theta_adapt_inc=0.0, heterogeneity=0.0, v_reset=0.0,
        )
        net.add_projection("FEELING->CASE", "FEELING", "CASE", delay_range=(1.0, 1.4), w_max=1.0,
                           weights_matrix=np.tile(np.eye(n_feel, dtype=np.float32), (1, room)))
        net.add_projection("EVENT->CASE", "EVENT", "CASE", delay_range=(1.0, 1.4), w_max=1.0,
                           weights_matrix=np.repeat(np.eye(room, dtype=np.float32), n_feel, axis=1))
        net.add_projection("CASE->OUTCOME", "CASE", "OUTCOME", delay_range=(1.0, 1.4), w_init_range=(0.3, 0.3), w_max=1.0)
        net.compile()
        self.net = net

        # The push reaches one cell after the other, so that no two ever fire at once
        cells = N_FELT * self.ENDS
        steps = np.arange(self.PUSH_FROM, self.PUSH_FROM + self.PUSH_MS, 1.0)
        self._turn = 0.9 * np.arange(cells) / cells
        self._push = (
            (steps[:, None] + self._turn).ravel(),
            np.tile(np.arange(cells, dtype=np.int32) + net.populations["OUTCOME"].start_idx, len(steps)),
            np.full(cells * len(steps), self.PUSH, dtype=np.float32),
        )

    def _make_room(self) -> None:
        """Twice the room, and everything that was learned."""
        plastic, sensed = self.net.syn_weight[self.net.groups["CASE->OUTCOME"].slice].copy(), self.sensed
        self._build(2 * self.room)
        self.net.syn_weight[self.net.groups["CASE->OUTCOME"].slice][:len(plastic)] = plastic
        self.sensed[:len(sensed)] = sensed

    def _cell_for(self, event: str) -> int:
        if event not in self.events:
            free = min(set(range(len(self.events) + 1)) - set(self.events.values()))
            if free >= self.room:
                self._make_room()
            self.events[event] = free
            self.sensed[free] = False
        return self.events[event]

    # -- spikes ----------------------------------------------------------------------------
    def _feel(self, v: np.ndarray, event: str, start: float) -> List[Tuple[float, int, float]]:
        """Volleys of the sensations and the event word, close enough together for CASE to notice both."""
        best = np.linspace(0.0, 1.0, self.TUNED)
        rate = np.nan_to_num(np.exp(-((v[:, None] - best) ** 2) / (2 * self.WIDTH**2))).ravel()     # what is not felt is silent
        spikes = np.rint(self.VOLLEYS * rate).astype(int)
        feel0, event0 = (self.net.populations[p].start_idx for p in ("FEELING", "EVENT"))
        out = []
        for k in range(self.VOLLEYS):
            t = start + 4.0 * k
            out.append((t, event0 + self.events[event], 1.8))
            out += [(t + 0.002 * (1 + i / len(spikes)), feel0 + int(i), 1.8) for i in np.flatnonzero(spikes > k)]
        return out

    def _run(self, spikes: List[Tuple[float, int, float]], t_max: float, learn: float, push: bool = False):
        spikes.sort()
        t, n, c = (np.array(x, dtype=d) for x, d in zip(zip(*spikes), (np.float64, np.int32, np.float32)))
        if push:
            t, n, c = (np.concatenate(pair) for pair in zip((t, n, c), self._push))
        sim = self.net.run(
            t, n, c, t_max=t_max, max_spikes=20000, enable_learning=learn > 0,
            group_lr={"FEELING->CASE": 0.0, "EVENT->CASE": 0.0, "CASE->OUTCOME": self.LR * learn},
            group_tx_gain={"CASE->OUTCOME": 0.0 if learn else self.GAIN},
            a_plus=1.0, a_minus=1.0, ltd_inactive=0.0, backend=self.backend,
        )
        if sim.simultaneous_count:
            raise AssertionError("simultaneous spikes while thinking about consequences")
        return sim

    def _expect(self, v: np.ndarray, event: str) -> np.ndarray:
        """When each outcome cell fires. They gather evidence, then all are pushed until they fire: the best supported comes first."""
        cells = N_FELT * self.ENDS
        sim = self._run(self._feel(v, event, 1.0), self.PUSH_FROM + self.PUSH_MS + 5.0, learn=0.0, push=True)
        first = sim.first_spike_times[self.net.populations["OUTCOME"].slice].astype(np.float64)
        first = np.where(first < 0, np.inf, first - self._turn)
        return first.reshape(N_FELT, self.ENDS)

    def _right(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """Which outcome cells describe what came of it."""
        return np.column_stack([np.abs(after - before) < self.SAME, np.abs(after[:, None] - self.LEVELS) <= self.NEAR])

    # -- learning and foreseeing -----------------------------------------------------------
    def watch(self, before: State, event: str, after: State, calm: float = 1.0) -> int:
        """
        Live through one event. Returns how many sensations came as a surprise.
        Synapses change by `calm` times the usual amount.
        """
        cell = self._cell_for(event)
        b, a = _join(before), _join(after)
        known = ~np.isnan(b) & ~np.isnan(a)
        self.sensed[cell] |= known
        fits = self._right(b, a)

        when = self._expect(b, event)
        right = np.where(fits, when, np.inf).min(axis=1)
        wrong = np.where(fits, np.inf, when).min(axis=1)
        with np.errstate(invalid="ignore"):
            surprising = np.flatnonzero(~(wrong - right >= self.LEAD_MS) & ~fits.all(axis=1) & known)
        self.seen += 1
        if not len(surprising):
            return 0
        out0 = self.net.populations["OUTCOME"].start_idx
        spikes = self._feel(b, event, 4.0)
        for k, d in enumerate(surprising):
            good = int(np.argmin(np.where(fits[d], when[d], np.inf)))
            bad = int(np.argmin(np.where(fits[d], np.inf, when[d])))
            spikes.append((1.0 + 0.01 * k, out0 + self.ENDS * int(d) + bad, 5.0 * self.THETA))
            spikes.append((23.0 + 0.01 * k, out0 + self.ENDS * int(d) + good, 5.0 * self.THETA))
        self._run(spikes, 40.0, learn=calm)
        return len(surprising)

    def foresee(self, state: State, event: str) -> State:
        """What a thing that feels like `state` will feel like after `event`; the same for an unknown event."""
        v = _join(state)
        if event not in self.events:
            return _split(v)
        won = np.where(self.sensed[self.events[event]], np.argmin(self._expect(v, event), axis=1), 0)
        return _split(np.where(won == 0, v, self.LEVELS[won - 1]))

    def foresee_surely(self, state: State, event: str) -> Tuple[State, float]:
        """
        The same, and how sure it is that this is right for every sensation, 0 to 1. It goes by the one that it is
        least clear about: with nothing at all to choose between two outcomes, it has an even chance.
        """
        when = np.sort(self._expect(_join(state), event), axis=1)[self.sensed[self.events[event]] & ~np.isnan(_join(state))]
        with np.errstate(invalid="ignore"):
            ahead = np.nan_to_num(when[:, 1] - when[:, 0], posinf=self.SURE_MS)
        clear = 0.5 + 0.5 * min(1.0, float(ahead.min()) / self.SURE_MS) if len(ahead) else 0.0
        return self.foresee(state, event), clear * (self.doings[event].reliable if event in self.doings else 1.0)

    # -- learning from a diary ---------------------------------------------------------------
    def known_as(self, action: str, using: Optional[str], facts: FrozenSet[Fact]) -> Optional[str]:
        """The event that this act is, going by where it is done and with what; None if nothing is known to come of it."""
        plain = action if using is None else f"{action} {using}"
        return self._doing(action, using, facts) or (plain if plain in self.events and plain not in self.doings else None)

    def _doing(self, action: str, using: Optional[str], facts: FrozenSet[Fact]) -> Optional[str]:
        """What it knows such an act to be under these facts; of several, the one that asks for most."""
        able = [n for n, d in self.doings.items() if (d.action, d.using) == (action, using) and d.needs <= facts]
        return max(able, key=lambda n: len(self.doings[n].needs), default=None)

    def _foreseen(self, name: str, before: np.ndarray, after: np.ndarray, changed: np.ndarray) -> float:
        """The share of the changes that this doing would have led it to expect clearly."""
        when, right = self._expect(before, name), self._right(before, after)
        ahead = np.where(right, np.inf, when).min(axis=1) - np.where(right, when, np.inf).min(axis=1)
        return float(np.mean((ahead >= self.LEAD_MS)[changed & self.sensed[self.events[name]]])) if changed.any() else 0.0

    def live(self, episode: Episode, calm: float = 1.0) -> int:
        """Learn from an episode of any skill; returns how many sensations came as a surprise."""
        b, a = episode.before.felt, episode.after.felt
        facts = frozenset(f for f in episode.before.facts if f[0] not in self.FELT_ANYWAY)
        with np.errstate(invalid="ignore"):
            changed = np.abs(a - b) >= self.SAME
        if np.isnan(a - b).all():
            return 0                       # nothing was felt both before and after
        name = self._doing(episode.action, episode.using, facts)
        if name is None:
            if not changed.any():
                return 0                   # nothing came of it, which is what it expects of anything
            same = {n: self._foreseen(n, b, a, changed) for n, d in self.doings.items()
                    if (d.action, d.using) == (episode.action, episode.using)}
            name = max(same, key=same.get, default=None)
            if name is not None and same[name] >= self.ALIKE:
                self.doings[name].needs &= facts           # it works without the rest
            else:
                name = self._new_doing(episode, facts)
        doing = self.doings[name]
        with np.errstate(invalid="ignore"):
            expected = np.abs(_join(self.foresee(_split(b), name)) - b) >= self.SAME
        if changed.any() or expected.any():
            doing.done = self.MEMORY * doing.done + 1
            doing.worked = self.MEMORY * doing.worked + bool(changed.any())
        return self.watch(split(b), name, split(a), calm)

    def go_over(self, episodes: Sequence[Episode], rng: np.random.Generator, rounds: int = 8, settle: float = 0.7,
                remembered: Optional[Sequence[Episode]] = None) -> None:
        """
        Go over what was lived through, each time with less change, so that what fits everything
        settles. The feelings are recalled a little differently each time. `remembered`: also what was
        lived through before, since one quiet day says too little about whether two doings are the same.
        """
        with np.errstate(invalid="ignore"):
            self._join_alike(episodes if remembered is None else remembered, rng)
            self._be_reminded(episodes)
        told = [(e, name) for e in episodes
                for name in [self._doing(e.action, e.using, e.before.facts)] if name is not None and not np.isnan(e.before.felt - e.after.felt).all()]
        cases = [(e.before.felt, name, e.after.felt) for e, name in told]
        # What it knows from elsewhere about the same thing is gone over with it, or a few days here would wear that away
        cases += [(_join(b), name, _join(a)) for name, d in self.doings.items() if d.like is not None for b, event, a in self.lived if event == d.like]
        for again in range(1, rounds + 1):
            for i in rng.permutation(len(cases)):
                before, name, after = cases[int(i)]
                felt = np.clip(before + rng.normal(0.0, 0.05, N_FELT), 0.0, 1.0)
                self.watch(_split(felt), name, _split(after), calm=settle**again)
        self._tell_words(episodes)
        self.lived += [(split(e.before.felt), name, split(e.after.felt)) for e, name in told]

    def _tell_words(self, episodes: Sequence[Episode]) -> None:
        """
        What the stove here has taught about heating holds for the word "heat" too: the word takes it over from the doing
        that is like it, if that explains all that happened, elsewhere and here, better than the word itself does.
        """
        for word in {d.like for d in self.doings.values()} - {None}:
            alike = [n for n, d in self.doings.items() if d.like == word]
            lived = [(_join(b), _join(a)) for b, event, a in self.lived if event == word]
            lived += [(e.before.felt, e.after.felt) for e in episodes if self._doing(e.action, e.using, e.before.facts) in alike]
            fits = {n: np.mean([self._comes_true(n, b, a) for b, a in lived]) for n in (word, *alike)}
            best = max(fits, key=fits.get)                 # the word itself, if none is better
            if best != word:
                self._case_weights()[self._cases(word)] = self._case_weights()[self._cases(best)]
                self.sensed[self.events[word]] |= self.sensed[self.events[best]]

    def _comes_true(self, name: str, before: np.ndarray, after: np.ndarray) -> bool:
        """Whether nothing turns out clearly unlike what it foresees."""
        with np.errstate(invalid="ignore"):
            return not (np.abs(_join(self.foresee(_split(before), name)) - after) >= self.SAME).any()

    def _join_alike(self, episodes: Sequence[Episode], rng: np.random.Generator) -> None:
        """
        What was taken for two doings at first may be one: dropping something in another room, or something
        that breaks. It tries whether one cell can learn both, with only the facts that they share. That
        fails if these facts are not enough to tell when nothing will happen.
        """
        def lived(action: str, using: Optional[str], needs: FrozenSet[Fact]) -> List[Episode]:
            return [e for e in episodes if (e.action, e.using) == (action, using) and needs <= e.before.facts
                    and not np.isnan(e.after.felt - e.before.felt).all()]

        size = {n: len(lived(d.action, d.using, d.needs)) for n, d in self.doings.items()}
        for name in sorted(self.doings, key=size.get):          # the rarer one is given up
            doing = self.doings[name]
            others = [n for n, d in self.doings.items() if n != name and (d.action, d.using) == (doing.action, doing.using)]
            for other in sorted(others, key=size.get, reverse=True)[:self.JOINS]:
                into = self.doings[other]
                shared = lived(doing.action, doing.using, into.needs & doing.needs)
                cell = self._case_weights()[self._cases(other)]
                before, sensed = cell.copy(), self.sensed[self.events[other]].copy()
                for again in range(self.JOINING):
                    for i in rng.permutation(len(shared)):
                        self.watch(split(shared[int(i)].before.felt), other, split(shared[int(i)].after.felt), calm=0.7**again)
                if self._explains(other, shared) >= self.EXPLAINED:
                    into.needs &= doing.needs
                    self._forget(name)
                    break
                cell[:], self.sensed[self.events[other]] = before, sensed

    def _explains(self, name: str, episodes: Sequence[Episode]) -> float:
        """The share of changes that it foresees, or of the times that nothing changes, whichever is less."""
        right: Dict[bool, List[float]] = {True: [], False: []}
        for e in episodes:
            b, a = e.before.felt, e.after.felt
            changed = np.abs(a - b) >= self.SAME
            if changed.any():
                right[True].append(self._foreseen(name, b, a, changed))
            else:
                right[False].append(float(not (np.abs(_join(self.foresee(_split(b), name)) - b) >= self.SAME).any()))
        return min((float(np.mean(r)) for r in right.values() if r), default=0.0)

    def _cases(self, name: str) -> slice:
        n = self.TUNED * N_FELT
        return slice(n * self.events[name], n * (self.events[name] + 1))

    def _new_doing(self, episode: Episode, facts: FrozenSet[Fact]) -> str:
        name = episode.action if episode.using is None else f"{episode.action} {episode.using}"
        if facts:                          # the same act may do something else elsewhere
            name = next(n for i in range(1, len(self.doings) + 2) if (n := f"{name} ({i})") not in self.doings)
        self.doings[name] = Doing(episode.action, episode.using, facts)
        return name

    def _be_reminded(self, episodes: Sequence[Episode]) -> None:
        """
        Using the stove may do just what heating does. Whatever a doing did so far, if something else that
        is known would have done the same each time, the doing takes over all that is known about that.
        """
        for name, d in self.doings.items():
            lived = [e for e in episodes if (e.action, e.using) == (d.action, d.using) and d.needs <= e.before.facts
                     and (np.abs(e.after.felt - e.before.felt) >= self.SAME).any()]
            alike = {n: self._explains(n, lived) for n in self.words if n not in self.doings} if lived else {}
            best = max(alike, key=alike.get, default=None)
            if d.using is None and d.action in alike:      # it goes by the same name
                best = d.action
            elif best is not None and alike[best] < self.REMINDS:
                best = None
            if best is not None and d.like != best:
                d.like = best
                self._case_weights()[self._cases(name)] = self._case_weights()[self._cases(best)]
                self.sensed[self.events[name]] = self.sensed[self.events[best]]

    @property
    def words(self) -> List[str]:
        """The events that a word alone brings about, wherever one is."""
        return [e for e in self.events if e not in self.doings or not self.doings[e].needs]

    def forget_doings(self) -> None:
        """Forget what came from diaries. The cells stay, as unknowing as they were at first."""
        for name in list(self.doings):
            self._forget(name)

    def _forget(self, name: str) -> None:
        self._case_weights()[self._cases(name)] = 0.3
        self.sensed[self.events.pop(name)] = False
        del self.doings[name]
        self.lived = [case for case in self.lived if case[1] != name]

    def _case_weights(self) -> np.ndarray:
        return self.net.syn_weight[self.net.groups["CASE->OUTCOME"].slice].reshape(-1, N_FELT * self.ENDS)

    def step(self, event: str) -> Step:
        """What has to be done for `event`."""
        doing = self.doings.get(event)
        return Step(event) if doing is None else Step(doing.action, doing.using, doing.needs)

    def worth_doing(self, anywhere: bool = False) -> List[str]:
        """The events that a plan may be made of, without those that have mostly not worked."""
        return [e for e in (self.events if anywhere else self.words)
                if e not in self.doings or self.doings[e].reliable > self.TRUST]

    def ways_to(self, state: State, fit: Callable[[State], float], max_steps: int = 2,
                anywhere: bool = False) -> Optional[Tuple[str, ...]]:
        """
        The shortest series of known events after which the thing is foreseen to `fit` (above zero),
        and the best fitting one among those. None if there is no such series.
        With `anywhere`, also things that can only be done somewhere else (see `step`).
        """
        reached: List[Tuple[Tuple[str, ...], State]] = [((), state)]
        for _ in range(max_steps):
            reached = [((*done, e), self.foresee(s, e)) for done, s in reached for e in self.worth_doing(anywhere)]
            best = max(reached, key=lambda r: fit(r[1]), default=None)
            if best is not None and fit(best[1]) > 0:
                return best[0]
        return None

    # -- storage ---------------------------------------------------------------------------
    def save(self, path: Path | str) -> None:
        plastic = self.net.syn_weight[self.net.groups["CASE->OUTCOME"].slice]
        before, after = (np.array([_join(case[i]) for case in self.lived], np.float32) for i in (0, 2))
        np.savez_compressed(path, weights=plastic, sensed=self.sensed, lived_before=before, lived_after=after, meta_json=json.dumps({
            "seed": self.seed, "events": self.events, "seen": self.seen, "lived": [e for _, e, _ in self.lived],
            "doings": {n: [d.action, d.using, sorted(map(list, d.needs), key=str), d.done, d.worked, d.like] for n, d in self.doings.items()},
        }))

    @classmethod
    def load(cls, path: Path | str, backend: str = "cpp") -> "Consequences":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"]))
            room = len(data["sensed"]) if "sensed" in data else cls.MAX_EVENTS
            out = cls(seed=int(meta["seed"]), backend=backend, room=room)
            out.net.syn_weight[out.net.groups["CASE->OUTCOME"].slice] = data["weights"]
            # Before there were diaries, everything was always felt
            out.sensed[:] = data["sensed"] if "sensed" in data else True
            if meta.get("lived"):
                out.lived = [(_split(b), e, _split(a)) for b, e, a in zip(data["lived_before"], meta["lived"], data["lived_after"])]
        out.events, out.seen = dict(meta["events"]), int(meta["seen"])
        out.doings = {n: Doing(action, using, frozenset(map(tuple, needs)), *record) for n, (action, using, needs, *record) in meta.get("doings", {}).items()}
        return out
