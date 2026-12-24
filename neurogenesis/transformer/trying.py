"""
Trying a plan out, seeing what happens, and correcting oneself.

`reasoning` finds a plan by imagining it. Here the brain carries it out on a real thing, one event
at a time. After each it feels the thing again. If that is not what it expected, it learns from it
at once, together with a few memories of earlier play so that these are not lost, and then plans
anew from how the thing feels now. Where it knows no way, it does what it has tried least there,
and of that what it expects to change most.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Protocol, Tuple

import numpy as np

from neurogenesis.brain.consequences import FELT, Consequences, State
from neurogenesis.transformer.reasoning import certainty, plans_for, profile_of

if TYPE_CHECKING:
    from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer

LESSONS = 7        # times it goes over a surprise, less and less strongly
REMINDERS = 8      # earlier events it goes over in between, each time
SAME_THING = 0.12  # average difference in feeling below which a thing counts as being in the same state
GIVE_UP = 4        # events after which it takes a fresh thing


class Thing(Protocol):
    """Something real to try things out on."""

    def fresh(self) -> State:
        """Take another one of the same kind, and feel it."""

    def do(self, event: str) -> State:
        """Do something to it, and feel it again."""


@dataclass
class Attempt:
    reached: bool = False
    events: List[str] = field(default_factory=list)    # since the last fresh thing: what worked, if it was reached
    tried: int = 0                                     # events in all
    surprises: int = 0                                 # events that went differently from what was foreseen


def _apart(a: State, b: State) -> float:
    return float(np.mean([np.mean(np.abs(a[k] - b[k])) for k, _ in FELT]))


def learn_from(mind: Consequences, before: State, event: str, after: State, rng: np.random.Generator) -> bool:
    """Take in one event. Returns whether it was a surprise."""
    surprised = mind.watch(before, event, after) > 0
    for again in range(1, LESSONS) if surprised else ():
        calm = 0.7**again
        for i in rng.permutation(len(mind.lived))[:REMINDERS]:
            mind.watch(*mind.lived[int(i)], calm=calm)
        mind.watch(before, event, after, calm=calm)
    mind.lived.append((before, event, after))
    return surprised


def try_until(
    model: "SpikingCorticalTransformer", thing: Thing, quality: str, budget: int = 8, learn: bool = True, seed: int = 0,
) -> Attempt:
    """Make `thing` have `quality`, with at most `budget` events. The brain itself feels whether it worked."""
    mind = model.consequences
    if mind is None or not mind.events:
        raise ValueError("this brain has not seen anything happen to things yet (see `reasoning.play_with_things`)")
    rng = np.random.default_rng(seed)

    def fit(state: State) -> float:
        return certainty(profile_of(model, state), quality)

    out = Attempt()
    done: List[Tuple[State, str]] = []
    state = thing.fresh()
    while out.tried < budget:
        if len(out.events) == GIVE_UP:
            state, out.events = thing.fresh(), []
        here = [e for s, e in done if _apart(s, state) < SAME_THING]
        # The most trusted plan whose first event has not failed here twice already. Trying costs little, so faint hope is enough
        plan = next((p for p in plans_for(mind, state, fit, hopeless=0.0) if here.count(p.names[0]) < 2), None)
        if plan is not None:
            event = plan.names[0]
        else:
            event = min(
                (str(e) for e in rng.permutation(list(mind.events))),
                key=lambda e: (here.count(e), -_apart(state, mind.foresee(state, e))),
            )
        event = str(event)
        after = thing.do(event)
        done.append((state, event))
        out.events.append(event)
        out.tried += 1
        if learn:
            out.surprises += learn_from(mind, state, event, after, rng)
        state = after
        if fit(state) > 0:
            out.reached = True
            break
    return out
