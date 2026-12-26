"""
A spiking circuit that expects what comes next, and learns from how wrong it was.

Cue neurons (what has been said so far) reach one neuron for every thing that may come next.
Each synapse starts in the middle of its range, so a cue can speak for a thing (stronger than the
middle) or against it (weaker) while every synapse stays excitatory.

Expecting: the cues fire once, then all the next-neurons are pushed towards their threshold at
the same pace. Each fires when its own evidence is enough, so the order and the gaps between
their spikes say how strongly each was expected. A last volley fires and so clears them all.

Learning, once the thing that really came is known, is a replay with spike-timing plasticity:
- things that were expected but did not come fire just *before* the cues do; the more strongly
  expected, the closer in time, and so the more their synapses from these cues weaken;
- the thing that came fires just *after* the cues; the less it was expected, the sooner, and so
  the more its synapses strengthen.
When what comes was fully expected, nothing changes. Because every cue is corrected by the error
of all cues together, a cue learns what it adds to the others (as in Rescorla and Wagner's account
of conditioning), not merely what tends to follow it. No error is passed back through any layer:
there is one layer of synapses, and each changes by the timing of its own two neurons.
"""

from __future__ import annotations

from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork

Cues = Sequence[Hashable]


class Expecting:
    MIDDLE = 8.0         # a synapse that says nothing; its range is 0 to twice this
    THETA = 400.0
    HIGHEST = 14.0       # evidence at which a thing fires at once
    RANGE = 20.0         # how far below that a thing may be and still fire in the race
    STEP = 0.25          # evidence by which all are pushed at a time
    STEP_MS = 0.5
    RACE_MS = 100.0      # one expectation: cues, race, clearing volley, quiet
    REPLAY_MS = 220.0    # one replay, long enough for all traces of the one before to fade
    FAINT = 0.035        # expectations weaker than this leave no trace
    NEGLIGIBLE = 0.0     # and weaker than this, never
    ROOM = 4096          # cues that can have a neuron of their own; later ones go unnoticed (more did not help, and cost time)
    SEEN = 3             # a cue gets a neuron of its own the third time it is met

    def __init__(self, seed: int, n_cues: int = 4096, n_next: int = 256, use_cpp: bool = True, room: Optional[int] = None):
        self.seed = seed
        self.room = self.ROOM if room is None else room
        self.backend = "cpp" if use_cpp else "python"
        self.cues: Dict[Hashable, int] = {}
        self.met: Dict[Hashable, int] = {}
        self.things: Dict[Hashable, int] = {}
        self.sizes: List[Tuple[int, int]] = [(n_cues, n_next)]
        self.net = self._build(n_cues, n_next)
        self.rng = np.random.default_rng(seed)

    # -- The circuit ---------------------------------------------------------------
    def _build(self, n_cues: int, n_next: int) -> EventDrivenSpikingNetwork:
        net = EventDrivenSpikingNetwork(seed=self.seed)
        net.add_population("CUE", "LANGUAGE", n_cues, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        # a membrane that holds what arrives for the length of a race
        net.add_population("NEXT", "LANGUAGE", n_next, tau_m=1e6, tau_theta=20.0, tau_ref=3.0, v_reset=0.0, theta_base=self.THETA, theta_adapt_inc=0.0, heterogeneity=0.0)
        # one pacing neuron pushes all of them alike, each along an axon of its own length
        net.add_population("PACE", "LANGUAGE", 1, is_input=True, tau_m=1.0, tau_ref=0.01, theta_base=1.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_projection("PACE->NEXT", "PACE", "NEXT", connectivity=1.0, w_init_range=(self.STEP, self.STEP), w_min=0.0, w_max=1.0, delay_range=(0.05, 0.05 + 0.6 * self.STEP_MS))
        net.add_projection("CUE->NEXT", "CUE", "NEXT", connectivity=1.0, w_init_range=(self.MIDDLE, self.MIDDLE), w_min=0.0, w_max=2 * self.MIDDLE, delay_range=(1.0, 1.0))
        net.compile()
        self._silent = net.build_group_array({}, default=0.0).copy()
        self._learns = net.build_group_array({"CUE->NEXT": 1.0}, default=0.0).copy()
        return net

    def _grow(self, n_cues: int, n_next: int) -> None:
        grown = self._build(n_cues, n_next)
        grown.inherit(self.net)
        self.net = grown
        self.sizes.append((n_cues, n_next))

    def _cue_neurons(self, cues: Cues, learning: bool) -> np.ndarray:
        if learning and len(self.cues) < self.room:
            for c in cues:
                if c not in self.cues:
                    self.met[c] = self.met.get(c, 0) + 1
                    if self.met[c] >= self.SEEN:
                        if len(self.cues) >= self.sizes[-1][0]:
                            self._grow(2 * self.sizes[-1][0], self.sizes[-1][1])
                        self.cues[c] = len(self.cues)
                        del self.met[c]
                        if len(self.cues) == self.room:
                            # No further cue can acquire a neuron in this circuit.
                            self.met.clear()
                            break
        return np.array(sorted({self.cues[c] for c in cues if c in self.cues}), dtype=np.int32)

    def _thing(self, thing: Hashable, learning: bool) -> Optional[int]:
        if thing not in self.things and learning:
            if len(self.things) >= self.sizes[-1][1]:
                self._grow(self.sizes[-1][0], 2 * self.sizes[-1][1])
            self.things[thing] = len(self.things)
        return self.things.get(thing)

    def _run(self, events, t_max: float, max_spikes: int, **kw):
        t, neurons, currents = (np.concatenate(part) for part in zip(*events))
        order = np.argsort(t, kind="stable")
        sim = self.net.run(
            ext_times=t[order].astype(np.float64), ext_neurons=neurons[order].astype(np.int32),
            ext_currents=currents[order].astype(np.float32), t_max=t_max, max_spikes=max_spikes,
            backend=self.backend, **kw,
        )
        if sim.simultaneous_count:
            raise AssertionError("simultaneous spikes while expecting")
        return sim

    # -- Expecting -------------------------------------------------------------------
    def expect(self, cue_ids: Sequence[np.ndarray]) -> np.ndarray:
        """
        For each item, the evidence at which every thing fired (rows: items, columns: things);
        things that did not fire in the race are given the lowest evidence that could have.
        """
        n_things = len(self.things)
        low = self.HIGHEST - self.RANGE
        out = np.full((len(cue_ids), n_things), low - self.STEP)
        if not n_things or not len(cue_ids):
            return out
        next0 = self.net.populations["NEXT"].start_idx
        pace = self.net.populations["PACE"].start_idx
        n_steps = int(self.RANGE / self.STEP) + 1
        things = np.arange(n_things)
        g = self.net.groups["PACE->NEXT"]
        stagger = np.zeros(self.sizes[-1][1])
        stagger[self.net.syn_post[g.slice] - next0] = self.net.syn_delay[g.slice]
        stagger = stagger[:n_things]
        beat_t = 5.0 + (1 + np.arange(n_steps - 1)) * self.STEP_MS
        clear_t = 5.0 + n_steps * self.STEP_MS + 2.0 + 0.002 * things
        events = []
        for i, ids in enumerate(cue_ids):
            t0 = i * self.RACE_MS
            events.append((t0 + 1.0 + 0.003 * np.arange(len(ids)), ids, np.full(len(ids), 1.85)))
            # the first push depends on how many cues spoke; after it the pacing neuron takes over
            events.append((t0 + 5.0 + stagger, next0 + things, np.full(n_things, self.THETA - len(ids) * self.MIDDLE - self.HIGHEST + self.STEP)))
            events.append((t0 + beat_t, np.full(n_steps - 1, pace), np.full(n_steps - 1, 1.85)))
            events.append((t0 + clear_t, next0 + things, np.full(n_things, 3 * self.THETA)))
        sim = self._run(events, len(cue_ids) * self.RACE_MS, max_spikes=len(cue_ids) * (2 * n_things + n_steps + 64) + 1000)
        st, sn = sim.spike_times, sim.spike_neurons
        keep = (sn >= next0) & (sn < next0 + n_things)   # spare neurons only fill up and empty
        st, sn = st[keep], sn[keep] - next0
        item = (st // self.RACE_MS).astype(np.int64)
        step = np.floor((st - item * self.RACE_MS - 5.0 - stagger[sn]) / self.STEP_MS + 1e-6)
        raced = (step >= 0) & (step < n_steps)
        out[item[raced], sn[raced]] = self.HIGHEST - step[raced] * self.STEP
        return out

    @staticmethod
    def shares(evidence: np.ndarray) -> np.ndarray:
        """How strongly each thing was expected, from how much sooner than the others it fired (shares add up to 1)."""
        e = evidence - evidence.max(axis=1, keepdims=True)
        p = np.exp(e)
        return p / p.sum(axis=1, keepdims=True)

    # -- Learning --------------------------------------------------------------------
    def learn(self, items: Sequence[Cues], came: Sequence[Hashable], lr: float) -> float:
        """Expect, hear what came, and replay. Returns the mean surprise (in nats)."""
        ids = [self._cue_neurons(c, learning=True) for c in items]
        right = np.array([self._thing(t, learning=True) for t in came])
        p = self.shares(self.expect(ids))
        rows = np.arange(len(items))
        surprise = float(-np.log(p[rows, right]).mean())
        next0 = self.net.populations["NEXT"].start_idx
        pre = self.net.tau_trace_pre[self.net.populations["CUE"].start_idx]
        post = self.net.tau_trace_post[next0]
        events = []
        for i, cue in enumerate(ids):
            if not len(cue):
                continue
            t0 = i * self.REPLAY_MS + 100.0
            events.append((t0 + 0.003 * np.arange(len(cue)), cue, np.full(len(cue), 1.85)))
            arrive = t0 + 1.0   # every synapse takes a millisecond
            # an expectation too faint to leave a trace is replayed now and then, as if it were just strong enough
            strength = np.where(p[i] >= self.FAINT, p[i], np.where((p[i] >= self.NEGLIGIBLE) & (self.rng.random(len(p[i])) * self.FAINT < p[i]), self.FAINT, 0.0))
            strength[right[i]] = 0.0
            wrong = np.flatnonzero(strength)
            if len(wrong):
                before = np.maximum(-post * np.log(np.minimum(strength[wrong], 0.995)) - 0.02, 0.1)
                events.append((arrive - before, next0 + wrong, np.full(len(wrong), 3 * self.THETA)))
            missed = 1.0 - p[i, right[i]]
            if missed > self.FAINT:
                events.append((np.array([arrive + 0.05 - pre * np.log(missed)]), np.array([next0 + right[i]]), np.array([3 * self.THETA])))
        if events:
            self._run(
                events, len(items) * self.REPLAY_MS, max_spikes=len(items) * (len(self.things) + 64) + 1000, enable_learning=True,
                group_lr=self._learns * np.float32(lr / self.MIDDLE), group_tx_gain=self._silent,
                a_plus=1.0, a_minus=1.0, ltd_inactive=0.0,
            )
        return surprise

    def surprise(self, items: Sequence[Cues], came: Sequence[Hashable]) -> np.ndarray:
        """How unexpected each thing that came was (in nats); things never met count as the least expected."""
        if not self.things:
            return np.zeros(len(items))
        ids = [self._cue_neurons(c, learning=False) for c in items]
        e = self.expect(ids)
        p = self.shares(e)
        right = [self._thing(t, learning=False) for t in came]
        least = p.min(axis=1)
        return -np.log(np.array([p[i, r] if r is not None else least[i] for i, r in enumerate(right)]))

    # -- Saving ----------------------------------------------------------------------
    def state(self) -> Dict[str, object]:
        """Everything but the synapses, as plain lists (see `restore`)."""
        return {"seed": self.seed, "room": self.room, "sizes": [list(s) for s in self.sizes], "cues": [list(c) for c in self.cues],
                "things": [list(t) if isinstance(t, tuple) else t for t in self.things]}

    @classmethod
    def restore(cls, state: Dict[str, object], weights: np.ndarray, use_cpp: bool = True) -> "Expecting":
        """The circuit as it was: grown again in the same steps, then given its synapses."""
        (n_cues, n_next), *later = [tuple(s) for s in state["sizes"]]
        out = cls(seed=int(state["seed"]), n_cues=n_cues, n_next=n_next, use_cpp=use_cpp, room=state.get("room"))
        for size in later:
            out._grow(*size)
        assert len(weights) == len(out.net.syn_weight), "not the circuit these synapses belong to"
        out.net.syn_weight[:] = weights
        out.cues = {tuple(c): i for i, c in enumerate(state["cues"])}
        out.things = {tuple(t) if isinstance(t, list) else t: i for i, t in enumerate(state["things"])}
        return out
