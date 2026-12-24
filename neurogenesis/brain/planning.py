"""
Finding out what to do, a few steps ahead, when forecasts can be wrong.

A single forecast says "that would make it hard" or "it would not", and at the second step small errors of
the first have often tipped it. `Planner` therefore lives through every plan many times in its head, each
time starting from a slightly different feeling and disturbed a little between the steps, as a real hand
would feel it. How often a plan comes out right is how much it is trusted. That needs no more knowledge
than before, and it works with whatever fulfils `foresee` of `shared.interfaces.Outcomes`: if that also says
how sure it is of a step, less sure steps count less.

Which plans there are to try, and the counting, is ordinary code; what each step would do comes from what
the brain has learned.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Set, Tuple

import numpy as np

from neurogenesis.brain.consequences import Consequences
from neurogenesis.shared.experience import Moment, join, split

Step = Tuple[str, Optional[str]]      # what to do, and what with; anything after that is passed over


class Foresees(Protocol):
    """The part of `Outcomes` that planning needs."""

    def foresee(self, before: Moment, action: str, using: Optional[str] = None) -> Tuple[Moment, float]: ...


class Events:
    """
    `Consequences` in the form of `Outcomes`. It does not say how sure it is, so it counts as sure of every event it knows.
    With `anywhere`, there are also things that can only be done somewhere else (see `Consequences.step`).
    """

    def __init__(self, known: Consequences, anywhere: bool = False) -> None:
        self.known, self.anywhere = known, anywhere

    @property
    def steps(self) -> List[Step]:
        return [(event, None) for event in self.known.worth_doing(self.anywhere)]

    def foresee(self, before: Moment, action: str, using: Optional[str] = None) -> Tuple[Moment, float]:
        after = self.known.foresee(split(before.felt), action)
        return Moment(join(after), before.facts), float(action in self.known.events)


@dataclass(frozen=True)
class Plan:
    steps: Tuple[Step, ...]
    trust: float         # from 0, never came out right, to 1, always and with sure steps
    margin: float        # by how much it fits on average; decides between plans that are trusted alike

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(step[0] for step in self.steps)


class Planner:
    TIMES = 16           # how often each plan is lived through
    WOBBLE = 0.10        # how much a feeling differs from one time to the next
    FEW = 5              # with more steps than this to choose from ...
    GLANCES = 3          # ... most plans of several steps are lived through only so often ...
    KEPT = 12            # ... and only so many, that did best until then, as often as all others
    HOPELESS = 0.15      # with no plan trusted more than this, it is better to say that there is no way

    def __init__(self, outcomes: Foresees, steps: Sequence[Step], seed: int = 0, times: int = TIMES) -> None:
        self.outcomes, self.steps, self.seed, self.times = outcomes, tuple(steps), seed, times

    def _disturbed(self, moment: Moment, rng: np.random.Generator) -> Moment:
        """NaN, what was not sensed, stays unknown."""
        felt = np.clip(moment.felt + rng.normal(0.0, self.WOBBLE, np.shape(moment.felt)), 0.0, 1.0)
        return Moment(felt.astype(np.float32), moment.facts)

    def rank(self, now: Moment, fits: Callable[[Moment], float], max_steps: int = 2) -> List[Plan]:
        """Every plan of up to `max_steps`, the most trusted first, and of equally trusted ones the shorter."""
        rng = np.random.default_rng(self.seed)
        right: Dict[Tuple[Step, ...], float] = {}
        fit: Dict[Tuple[Step, ...], float] = {}
        kept: Optional[Set[Tuple[Step, ...]]] = None
        for time in range(self.times):
            reached = {(): (now if time == 0 else self._disturbed(now, rng), 1.0)}
            for length in range(1, max_steps + 1):
                further = {}
                for (done, (moment, sure)), step in itertools.product(reached.items(), self.steps):
                    if kept is not None and (*done, step) not in kept:
                        continue
                    after, how_sure = self.outcomes.foresee(moment, *step[:2])
                    much = float(fits(after))
                    plan = (*done, step)
                    right[plan] = right.get(plan, 0.0) + sure * how_sure * (much > 0)
                    fit[plan] = fit.get(plan, 0.0) + much
                    if length < max_steps:
                        further[plan] = (after if time == 0 else self._disturbed(after, rng), sure * how_sure)
                reached = further
            if time == self.GLANCES - 1 and len(self.steps) > self.FEW and max_steps > 1:
                long = sorted((p for p in right if len(p) > 1), key=lambda p: (-right[p], -fit[p]))[:self.KEPT]
                kept = {(step,) for step in self.steps} | {p[:n] for p in long for n in range(1, len(p) + 1)}
        plans = [Plan(p, right[p] / self.times, fit[p] / self.times) for p in (right if kept is None else kept)]
        return sorted(plans, key=lambda p: (-round(p.trust, 6), len(p.steps), -p.margin))

    def best(self, now: Moment, fits: Callable[[Moment], float], max_steps: int = 2) -> Optional[Plan]:
        """The most trusted plan, or None if there is no hope in any."""
        first = self.rank(now, fits, max_steps)[0] if self.steps else None
        return first if first is not None and first.trust > self.HOPELESS else None
