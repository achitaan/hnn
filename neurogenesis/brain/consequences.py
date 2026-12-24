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
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork

State = Dict[str, np.ndarray]
FELT: Tuple[Tuple[str, int], ...] = (("touch", 8), ("taste", 10), ("sound", 6))
N_FELT = sum(n for _, n in FELT)


def _join(state: State) -> np.ndarray:
    return np.concatenate([np.asarray(state[s], dtype=np.float32) for s, _ in FELT])


def _split(v: np.ndarray) -> State:
    ends = np.cumsum([n for _, n in FELT])[:-1]
    return {s: part.astype(np.float32) for (s, _), part in zip(FELT, np.split(v, ends))}


class Consequences:
    MAX_EVENTS = 8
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
    GAIN = 0.10          # one spike through a full-strength synapse
    PUSH_FROM, PUSH_MS, PUSH = 26.0, 95.0, 0.12   # long enough to make even a cell without evidence fire

    def __init__(self, seed: int = 0, backend: str = "cpp") -> None:
        self.backend = backend
        self.seed = seed
        self.events: Dict[str, int] = {}
        self.seen = 0
        self.lived: List[Tuple[State, str, State]] = []   # memories to go over when learning more
        n_feel = N_FELT * self.TUNED
        net = EventDrivenSpikingNetwork(seed=seed + 7100)
        quick = dict(tau_m=2.0, theta_adapt_inc=0.0, tau_ref=1.0, heterogeneity=0.0, v_reset=0.0)
        net.add_population("FEELING", "consequences", n_feel, is_input=True, **quick)
        net.add_population("EVENT", "consequences", self.MAX_EVENTS, is_input=True, **quick)
        net.add_population("CASE", "consequences", self.MAX_EVENTS * n_feel, theta_base=1.4, **quick)
        net.add_population(
            "OUTCOME", "consequences", N_FELT * self.ENDS, tau_m=400.0, tau_ref=300.0,
            theta_base=self.THETA, theta_adapt_inc=0.0, heterogeneity=0.0, v_reset=0.0,
        )
        net.add_projection("FEELING->CASE", "FEELING", "CASE", delay_range=(1.0, 1.4), w_max=1.0,
                           weights_matrix=np.tile(np.eye(n_feel, dtype=np.float32), (1, self.MAX_EVENTS)))
        net.add_projection("EVENT->CASE", "EVENT", "CASE", delay_range=(1.0, 1.4), w_max=1.0,
                           weights_matrix=np.repeat(np.eye(self.MAX_EVENTS, dtype=np.float32), n_feel, axis=1))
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

    # -- spikes ----------------------------------------------------------------------------
    def _feel(self, v: np.ndarray, event: str, start: float) -> List[Tuple[float, int, float]]:
        """Volleys of the sensations and the event word, close enough together for CASE to notice both."""
        best = np.linspace(0.0, 1.0, self.TUNED)
        rate = np.exp(-((v[:, None] - best) ** 2) / (2 * self.WIDTH**2)).ravel()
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

    # -- learning and foreseeing -----------------------------------------------------------
    def watch(self, before: State, event: str, after: State, calm: float = 1.0) -> int:
        """
        Live through one event. Returns how many sensations came as a surprise.
        Synapses change by `calm` times the usual amount.
        """
        if event not in self.events:
            if len(self.events) >= self.MAX_EVENTS:
                raise ValueError(f"no room for another kind of event; known: {', '.join(self.events)}")
            self.events[event] = len(self.events)
        b, a = _join(before), _join(after)
        fits = np.column_stack([np.abs(a - b) < self.SAME, np.abs(a[:, None] - self.LEVELS) <= self.NEAR])

        when = self._expect(b, event)
        right = np.where(fits, when, np.inf).min(axis=1)
        wrong = np.where(fits, np.inf, when).min(axis=1)
        with np.errstate(invalid="ignore"):
            surprising = np.flatnonzero(~(wrong - right >= self.LEAD_MS) & ~fits.all(axis=1))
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
        won = np.argmin(self._expect(v, event), axis=1)
        return _split(np.where(won == 0, v, self.LEVELS[won - 1]))

    def ways_to(self, state: State, fit: Callable[[State], float], max_steps: int = 2) -> Optional[Tuple[str, ...]]:
        """
        The shortest series of known events after which the thing is foreseen to `fit` (above zero),
        and the best fitting one among those. None if there is no such series.
        """
        reached: List[Tuple[Tuple[str, ...], State]] = [((), state)]
        for _ in range(max_steps):
            reached = [((*done, e), self.foresee(s, e)) for done, s in reached for e in self.events]
            best = max(reached, key=lambda r: fit(r[1]), default=None)
            if best is not None and fit(best[1]) > 0:
                return best[0]
        return None

    # -- storage ---------------------------------------------------------------------------
    def save(self, path: Path | str) -> None:
        plastic = self.net.syn_weight[self.net.groups["CASE->OUTCOME"].slice]
        before, after = (np.array([_join(case[i]) for case in self.lived], np.float32) for i in (0, 2))
        np.savez_compressed(path, weights=plastic, lived_before=before, lived_after=after, meta_json=json.dumps(
            {"seed": self.seed, "events": self.events, "seen": self.seen, "lived": [e for _, e, _ in self.lived]}))

    @classmethod
    def load(cls, path: Path | str, backend: str = "cpp") -> "Consequences":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"]))
            out = cls(seed=int(meta["seed"]), backend=backend)
            out.net.syn_weight[out.net.groups["CASE->OUTCOME"].slice] = data["weights"]
            if meta.get("lived"):
                out.lived = [(_split(b), e, _split(a)) for b, e, a in zip(data["lived_before"], meta["lived"], data["lived_after"])]
        out.events, out.seen = dict(meta["events"]), int(meta["seen"])
        return out
