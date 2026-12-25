"""
What the brain knows about what follows from what, whichever part of it knows it.

`LearnedOutcomes` fulfils `shared.interfaces.Outcomes` with the two learners that there are:
`Consequences` for how things feel, `ConsequenceNet` for rooms, hands and cupboards. Both learn
from the same episodes; a forecast takes the feelings from one and the facts from the other.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Set, Tuple

import numpy as np

from neurogenesis.brain.acting import ACTIONS, _FACT_INDEX, ConsequenceNet
from neurogenesis.brain.consequences import Consequences, Step
from neurogenesis.shared.experience import Episode, Moment, join, split


class LearnedOutcomes:
    def __init__(self, felt: Optional[Consequences] = None, facts: Optional[ConsequenceNet] = None):
        self.felt, self.facts = felt, facts

    def live(self, episode: Episode) -> int:
        return sum(k.live(episode) for k in (self.felt, self.facts) if k is not None)

    def foresee(self, before: Moment, action: str, using: Optional[str] = None) -> Tuple[Moment, float]:
        """
        How sure it is: of the feelings, by how far the expected outcome is ahead of all others and how
        often such an act has worked; of the facts, by how often that came true. The less sure one counts.
        """
        felt, facts, sure = before.felt, dict(before.facts), []
        if self.felt is not None:
            name = self.felt.known_as(action, using, before.facts)
            if name is not None:
                state, certain = self.felt.foresee_surely(split(before.felt), name)
                felt = join(state)
                sure.append(certain)
        if self.facts is not None and action in ACTIONS:
            known = frozenset(f for f in before.facts if f in _FACT_INDEX)
            facts.pop("sensed", None)
            for fact, certain in self.facts.expect(known, action):
                facts[fact[0]] = fact[1]
                sure.append(certain)
        return Moment(felt, frozenset(facts.items())), min(sure, default=0.0)

    def _acts(self) -> List[Tuple[str, Optional[str]]]:
        acts = [self.felt.step(e)[:2] for e in self.felt.events] if self.felt is not None else []
        return list(dict.fromkeys([*acts, *((a, None) for a in (ACTIONS if self.facts is not None else ()))]))

    def way_to(self, now: Moment, fits: Callable[[Moment], float], max_steps: int) -> Optional[Tuple[Step, ...]]:
        """`needs` in a step are the facts that it goes by; they are true in `now` or come about on the way."""
        reached: List[Tuple[Tuple[Step, ...], Moment]] = [((), now)]
        seen: Set[Tuple[bytes, frozenset]] = {(now.felt.tobytes(), now.facts)}
        for _ in range(max_steps):
            following = []
            for done, moment in reached:
                for action, using in self._acts():
                    after, sure = self.foresee(moment, action, using)
                    key = after.felt.tobytes(), after.facts
                    if sure > 0 and key not in seen:
                        seen.add(key)
                        following.append(((*done, Step(action, using, moment.facts)), after))
            reached = following
            best = max(reached, key=lambda r: fits(r[1]), default=None)
            if best is not None and fits(best[1]) > 0:
                return best[0]
        return None
