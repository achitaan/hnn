"""Telling a real difference from luck, in the same way for every line of work."""

from __future__ import annotations

from typing import Dict, NamedTuple, Sequence

import numpy as np
from scipy import stats

GAP = 0.20       # a direction can only be judged if teaching it directly helps at least this much


class Difference(NamedTuple):
    mean: float
    low: float
    high: float

    def worse_than(self, allowed_loss: float) -> bool:
        """Surely worse: even the hopeful end of the interval lies below the loss that is allowed."""
        return self.high < -abs(allowed_loss)

    @property
    def better(self) -> bool:
        return self.low > 0


def paired(after: Sequence[float], before: Sequence[float], sure: float = 0.95) -> Difference:
    """The mean difference with its interval. The scores must be of the same brains (seeds), in the same order."""
    d = np.asarray(after, float) - np.asarray(before, float)
    if d.ndim != 1 or len(d) < 2:
        raise ValueError("a difference needs the scores of at least two brains")
    half = float(stats.t.ppf(0.5 + sure / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return Difference(float(d.mean()), float(d.mean()) - half, float(d.mean()) + half)


def carried_over(never: Sequence[float], elsewhere: Sequence[float], directly: Sequence[float],
                 wrongly: Sequence[float], wiped: Sequence[float]) -> Dict[str, object]:
    """
    Does what was taught in one skill help another? Scores of the other skill, per brain: `never` taught,
    taught `elsewhere`, taught `directly` there, and two controls: taught elsewhere but `wrongly`,
    and taught elsewhere with the shared store `wiped` afterwards. All in shares of 1; no ratio is
    formed, since it would explode when there is little to gain.
    """
    gain, true, kept = paired(elsewhere, never), paired(elsewhere, wrongly), paired(elsewhere, wiped)
    room = float(np.mean(directly) - np.mean(never))
    return {"gain": gain, "room": room, "against_wrong": true, "against_wiped": kept, "can_be_judged": room >= GAP,
            "carries_over": room >= GAP and gain.better and true.better and kept.better}
