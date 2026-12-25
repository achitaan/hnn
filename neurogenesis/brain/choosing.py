"""
Choosing what helps: answer now, feel again, fetch a tool, open the notebook, ask somebody, or try something.

Whatever the task, the brain puts what it could do next side by side as `Option`s. Answers are options
like any other: "this one", going by all that speaks for and against it so far. One spiking circuit
(`tool_use.ValueCircuit`) says how good each seems, by how soon it fires; what it is expected to cost is
taken off, and the best is done. Afterwards dopamine, the difference between what was hoped for and what
came, changes the synapses that were active: for an answer what came is whether it was right, for anything
else it is how good things looked then. A choice is not blamed for a later one that was made badly.

The circuit is not told which tool or person it is about. Its cells stand for

  how clearly the brain's own senses speak for an answer, and what each kind of help has said of it, together
  the same, in this sort of question
  how closely what it could do goes with what is asked, for a help times how far it can be trusted
  how unsteady the senses are

so part of what it learns with one help, in one skill, also counts for others. Cells are recruited when something is
met for the first time. Trust is kept for each help by itself: it falls when a help contradicts itself or
turns out wrong, and that is noticed much sooner than the circuit would learn it.

Learned: how good options are, what they cost, trust. Written by hand: which options there are, what counts
as speaking for an answer, and how much one act of effort weighs (`price`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.tool_use import HELP_AT, ValueCircuit, _tuned

ANSWER = "answer"
HELPERS: Tuple[str, ...] = ("tool", "person", "notebook")
OWN_AT = np.array([-0.8, -0.4, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6, 0.8])   # how clearly the senses speak against or for it
SAID_AT = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])                          # the same for what a help said
FITTING = 0.5          # a tool that goes less closely with what is asked is not to blame if it misleads
SAME_DIAL = 0.05       # two readings of the same thing further apart than this contradict each other
DIAL_WOBBLE = 0.012
FITS_WEIGH = 2.0       # how much more active the cells for fitting and trust are than the others
UNSURE_AT = np.linspace(0.0, 1.0, 4)
PRICE = 0.002          # one act; a whole day of 150 acts weighs as much as three failures in ten


@dataclass(frozen=True)
class Option:
    """`means` is what sort of thing it is: ANSWER, one of HELPERS, or any other, such as "look" or "try"."""
    means: str
    what: Hashable = None                                     # which answer, tool, ... ; the circuit does not see it
    own: float = 0.0                                          # -1 to 1: how the brain's own senses speak for the answer in view
    said: Mapping[str, float] = field(default_factory=dict)   # the same for each help that has said something; 0: unclear
    unsure: Optional[float] = None                            # 0 to 1: how unsteady the senses are, if that was noticed
    fits: float = 1.0                                         # from 0 to 1: how closely this goes with what is asked, or how much of it is left
    acts: Optional[float] = None                              # what it will cost, if that can be foreseen


@dataclass
class Decision:
    topic: str
    option: Option
    cells: np.ndarray
    hope: float                     # how good it seemed, its cost not counted
    others: List[Tuple[Option, np.ndarray, float]]
    acts: int = 0                   # what it did cost


class _Values(ValueCircuit):
    MIN_RATE = 0.02


class Chooser:
    CELLS = 1500
    TRUST_RATE = 0.25
    TOIL_RATE = 0.05

    def __init__(self, seed: int = 0, price: float = PRICE):
        self.seed, self.price = seed, price
        self.rng = np.random.default_rng(seed + 240_000)
        self.values = _Values(self.CELLS, seed)
        self.places: Dict[str, int] = {}             # what each recruited cell stands for
        self.trust: Dict[str, float] = {}            # of each help by name
        self.toil: Dict[str, Tuple[float, int]] = {} # what each sort of thing costs, by question, and how often that was seen
        self.curiosity = 0.0
        self.learns = True
        self.always: Collection[str] = ()            # for comparison: these are taken whenever they fit
        self.ties = 0

    # -- Seeing the options ----------------------------------------------------------

    def _cell(self, name: str) -> Optional[int]:
        """The cell for this; a new one if there is still room."""
        if name not in self.places and len(self.places) < self.CELLS:
            self.places[name] = len(self.places)
        return self.places.get(name)

    def cells(self, topic: str, option: Option) -> np.ndarray:
        out = np.zeros(self.CELLS)
        own = [(i, w) for i, w in enumerate(_tuned(float(np.clip(option.own, -1, 1)), OWN_AT)) if w > 0]
        heard = [("", 1.0)]
        for help_ in HELPERS:
            levels = [("-", 1.0)] if help_ not in option.said else [
                (str(i), w) for i, w in enumerate(_tuned(option.said[help_], SAID_AT)) if w > 0]
            heard = [(k + level, v * w) for k, v in heard for level, w in levels]
        parts = [(f"{where}{option.means}/{i}/{k}", w * v) for where in ("", topic + "/") for i, w in own for k, v in heard]
        if option.unsure is not None:
            parts += [(f"{topic}/{option.means}/unsure/{i}", w) for i, w in enumerate(_tuned(option.unsure, UNSURE_AT)) if w > 0]
        if option.means != ANSWER:
            good = option.fits * (self.trust.get(str(option.what), 1.0) if option.means in HELPERS else 1.0)
            parts += [(f"{topic}/{option.means}/fits/{i}", FITS_WEIGH * w) for i, w in enumerate(_tuned(good, HELP_AT)) if w > 0]
        for name, weight in parts:
            at = self._cell(name)
            if at is not None:
                out[at] += weight
        return out / out.sum() if out.any() else out + 1.0 / len(out)

    def cost(self, topic: str, option: Option) -> float:
        return option.acts if option.acts is not None else self.toil.get(f"{topic}/{option.means}", (0.0, 0))[0]

    # -- Choosing ----------------------------------------------------------------------

    def choose(self, topic: str, options: Sequence[Option]) -> Decision:
        """`topic`: the sort of question."""
        weighed = []
        for option in options:
            cells = self.cells(topic, option)
            hope, ties = self.values.hope(cells)
            self.ties += ties
            weighed.append((option, cells, hope))
        worth = [hope - self.price * self.cost(topic, option) for option, _, hope in weighed]
        best = int(np.argmax(worth))
        forced = [i for i, o in enumerate(options) if o.means in self.always and o.fits >= FITTING]
        if forced:
            best = max(forced, key=lambda i: options[i].fits)
        elif self.curiosity and self.rng.random() < self.curiosity:
            best = int(self.rng.integers(len(options)))
        return Decision(topic, *weighed[best], others=[w for i, w in enumerate(weighed) if i != best])

    # -- Learning ------------------------------------------------------------------------

    def hear(self, decisions: Sequence[Decision], right: bool) -> None:
        """
        How it ended, for all that was decided on the way, the last first. If an answer was right, the
        others that were in view then would have been wrong; that is learned as well.
        """
        if not self.learns:
            return
        came = float(right)
        for d in reversed(decisions):
            if d.option.means == ANSWER:
                came = float(right) if d is decisions[-1] else 0.0
            self.values.learn(d.cells, came - self.values.hope(d.cells)[0])
            if right and d is decisions[-1] and d.option.means == ANSWER:
                for option, cells, _ in d.others:
                    if option.means == ANSWER and option.what != d.option.what:
                        self.values.learn(cells, -self.values.hope(cells)[0])
            sort = f"{d.topic}/{d.option.means}"
            mean, n = self.toil.get(sort, (0.0, 0))
            self.toil[sort] = mean + max(1.0 / (n + 1), self.TOIL_RATE) * (d.acts - mean), n + 1
            came = max(self.values.hope(cells)[0] - self.price * self.cost(d.topic, option)
                       for option, cells, _ in [(d.option, d.cells, d.hope), *d.others])

    def was(self, claims: Mapping[str, Hashable], given: Hashable, right: bool) -> None:
        """What each help had said is held against what turned out: `claims` says which answer each had meant."""
        for help_, meant in claims.items():
            if right or meant == given:
                self.proved(help_, right and meant == given)

    def proved(self, help_: str, good: bool) -> None:
        """A help turned out right, or it was wrong or contradicted itself."""
        if self.learns:
            old = self.trust.get(help_, 1.0)
            self.trust[help_] = old + self.TRUST_RATE * (float(good) - old)

    # -- Keeping what was learned ----------------------------------------------------------

    def save(self, path: str | Path) -> None:
        net = self.values.net
        np.savez_compressed(path, weights=net.syn_weight, theta_base=net.theta_base, times_used=self.values.times_used,
                            meta_json=json.dumps({"seed": self.seed, "price": self.price, "places": self.places,
                                                  "trust": self.trust, "toil": self.toil}))

    @classmethod
    def load(cls, path: str | Path) -> "Chooser":
        with np.load(path, allow_pickle=False) as data:
            meta: Dict[str, Any] = json.loads(str(data["meta_json"]))
            out = cls(int(meta["seed"]), float(meta["price"]))
            out.values.net.syn_weight[:], out.values.net.theta_base[:] = data["weights"], data["theta_base"]
            out.values.times_used = data["times_used"]
        out.places, out.trust = meta["places"], meta["trust"]
        out.toil = {k: (float(m), int(n)) for k, (m, n) in meta["toil"].items()}
        return out


# -- What speaks for an answer ---------------------------------------------------------------


def ahead(levels: Sequence[float], wobble: float) -> List[float]:
    """
    For each of several things, how clearly it has the most, from -1 to 1: how far it is ahead
    of the best of the others, or behind, against how much such values wobble.
    """
    levels = np.asarray(levels, float)
    out = []
    for i, level in enumerate(levels):
        lead = (level - np.max(np.delete(levels, i))) / max(wobble, 1e-6)
        out.append(float(lead / (abs(lead) + 2.0)))
    return out


@dataclass
class Comparison:
    """
    Which of several things has the most of something? Feels them all, uses tools on them, or answers,
    as the chooser sees fit. Used wherever things are compared, in talk as in the home.

    `choose` is asked for every step. `feel` returns how much each thing seems to have, and how much that
    wobbles; None if they were felt already (`own`). `read(tool)` returns what the tool says each has, or None
    if it contradicts itself. `fits`: how closely each tool within reach goes with what is asked.
    """
    chooser: Chooser
    choose: Callable[[Sequence[Option]], Option]
    fits: Mapping[str, float]
    read: Callable[[str, Sequence[int]], Optional[Sequence[float]]]
    feel: Optional[Callable[[Sequence[int]], Tuple[Sequence[float], float]]] = None
    own: Dict[int, float] = field(default_factory=dict)
    acts_to_answer: Callable[[int], float] = lambda thing: 0.0
    acts_to_read: Optional[float] = None
    said: Dict[int, float] = field(default_factory=dict)     # by the most fitting tool used so far
    said_by: Optional[str] = None
    used: List[str] = field(default_factory=list)

    def most(self, things: Sequence[int]) -> int:
        while True:
            told = lambda i: {"tool": self.said.get(i, 0.0)} if self.used else {}
            seems, reads = (max(things, key=lambda i: d.get(i, 0.0)) for d in (self.own, self.said))
            options = [Option(ANSWER, i, self.own.get(i, 0.0), told(i), acts=self.acts_to_answer(i)) for i in sorted({seems, reads})]
            view = dict(own=self.own.get(seems, 0.0), said=told(seems))
            if self.feel is not None and not self.own:
                options.append(Option("look", **view))
            options += [Option("tool", t, **view, fits=f, acts=self.acts_to_read) for t, f in self.fits.items() if t not in self.used]
            pick = self.choose(options)
            if pick.means == ANSWER:
                return pick.what
            if pick.means == "look":
                levels, wobble = self.feel(things)
                self.own = dict(zip(things, ahead(levels, wobble)))
                continue
            self.used.append(pick.what)
            shown = self.read(pick.what, things)
            if shown is None:
                self.chooser.proved(pick.what, False)
            elif self.said_by is None or pick.fits > self.fits[self.said_by]:
                self.said_by = pick.what
                self.said = {i: s * pick.fits for i, s in zip(things, ahead(shown, DIAL_WOBBLE))}

    def claim(self) -> Dict[str, int]:
        """The tool that it went by, if one goes with what was asked, and which thing that tool meant."""
        ok = self.said_by is not None and self.fits[self.said_by] >= FITTING
        return {self.said_by: max(self.said, key=self.said.get)} if ok else {}


def same_twice(first: Optional[float], again: Optional[float]) -> Optional[float]:
    """What a dial shows, or None if it does not show the same thing twice."""
    return None if first is None or again is None or abs(first - again) > SAME_DIAL else (first + again) / 2
