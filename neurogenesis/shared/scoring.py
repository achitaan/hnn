"""Telling a real difference from luck, in the same way for every line of work."""

from __future__ import annotations

from typing import Dict, NamedTuple, Optional, Sequence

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
    a, b = np.asarray(after, float), np.asarray(before, float)
    # A single baseline score must not be broadcast across independent brains.
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired scores must be one-dimensional and have the same length")
    if len(a) < 2:
        raise ValueError("a difference needs the scores of at least two brains")
    if not 0 < sure < 1:
        raise ValueError("confidence must be strictly between zero and one")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("paired scores must be finite")
    d = a - b
    half = float(stats.t.ppf(0.5 + sure / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return Difference(float(d.mean()), float(d.mean()) - half, float(d.mean()) + half)


def carried_over(never: Sequence[float], elsewhere: Sequence[float], directly: Sequence[float],
                 wrongly: Sequence[float], wiped: Sequence[float], unrelated: Optional[Sequence[float]] = None,
                 chance: Optional[Sequence[float]] = None) -> Dict[str, object]:
    """
    Does what was taught in one skill help another? Scores of the other skill, per brain: `never` taught,
    taught `elsewhere`, taught `directly` there, and the controls: taught elsewhere but `wrongly`,
    taught elsewhere with the shared store `wiped` afterwards, and, if measured, an equally long lesson
    about something `unrelated`, and what blind guessing scores (`chance`; a brain that says it does not
    know scores 0, so beating `never` is not enough). All in shares of 1; no ratio is formed, since it
    would explode when there is little to gain.
    """
    against = {"gain": never, "against_wrong": wrongly, "against_wiped": wiped, "against_unrelated": unrelated, "against_chance": chance}
    found = {name: paired(elsewhere, scores) for name, scores in against.items() if scores is not None}
    room = float(np.mean(directly) - np.mean(never))
    return {**found, "room": room, "can_be_judged": room >= GAP,
            "carries_over": room >= GAP and all(d.better for d in found.values())}


def lessons_needed(lessons: Sequence[float], scores: Sequence[float], level: float) -> float:
    """After how many lessons the score first reaches `level`, reading between the points measured; at most the last."""
    for i, (n, score) in enumerate(zip(lessons, scores)):
        if score >= level:
            if i == 0:
                return float(n)
            return float(np.interp(level, [scores[i - 1], score], [lessons[i - 1], n]))
    return float(lessons[-1])
