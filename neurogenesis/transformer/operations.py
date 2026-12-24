"""
What words like "not" and "next to" do, learned from pointing instead of listed.

The brain first learns which words stand for a quality or a place in line. Each of those lights
up a map of the objects in view. Any other word may change the map of the described thing that
follows it, through synapses that start at zero:

  - one makes the map itself stronger or weaker (below -1 it turns the choice around: "not")
  - seven light up or silence the place a number of steps away from the map's peak ("left of")

When someone points at an object, each synapse that was in use changes by how much more it spoke
for that object than for what the brain expected (three factors: word, map, surprise). Nobody
says that there is such a thing as "not" or "left of", so words for other steps can be learned too.

Still built in: that a word acts on the next thing described, that change comes in these two
forms, and that maps add up. This is computed with a local rule, not by spiking neurons; the
place it arrives at then drives the spiking attention.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

STEPS: Tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3)

# Maps in the order they were said, each with the words before it that may change it
Described = List[Tuple[List[str], np.ndarray]]


def _changes(seen: np.ndarray) -> np.ndarray:
    """What each of a word's synapses adds to a map, shape (1 + len(STEPS), objects)."""
    out = np.zeros((1 + len(STEPS), len(seen)))
    out[0] = seen
    if seen.any():
        peak = int(np.argmax(seen))
        for k, step in enumerate(STEPS, 1):
            if 0 <= peak + step < len(seen):
                out[k, peak + step] = 1.0
    return out


class Operations:
    LR, LR_END = 0.30, 0.03
    SHARPNESS = 8.0   # how strongly the brain expects the object that stands out most

    def __init__(self) -> None:
        self.weights: Dict[str, np.ndarray] = {}

    def evidence(self, described: Described) -> np.ndarray:
        """How much a sentence speaks for each object."""
        total = np.zeros(len(described[0][1]))
        for words, seen in described:
            total += seen
            known = [self.weights[w] for w in dict.fromkeys(words) if w in self.weights]
            if known:
                total += np.sum(known, axis=0) @ _changes(seen)
        return total

    def learn(self, described: Described, target: int, lr: float) -> None:
        """Someone pointed at `target`."""
        evidence = self.evidence(described)
        expected = np.exp(self.SHARPNESS * (evidence - evidence.max()))
        surprise = -expected / expected.sum()
        surprise[target] += 1.0
        for words, seen in described:
            change = lr * (_changes(seen) @ surprise)
            for w in dict.fromkeys(words):
                self.weights[w] = self.weights.get(w, 0.0) + change


def described_things(
    words: Sequence[str], lit_by: Dict[str, Optional[np.ndarray]], previous: Optional[int], n: int
) -> Described:
    """
    Split a question into described things and the words before each. `lit_by` has the map that a
    word lights up, or None for words about what is done; other words may change a map. With
    nothing described, they act on the object talked about just before, or else on the last named.
    """
    out: Described = []
    waiting: List[str] = []
    for w in words:
        if not w.isalnum():
            continue
        if w not in lit_by:
            waiting.append(w)
        elif lit_by[w] is not None:
            out.append((waiting, lit_by[w]))
            waiting = []
    if not out:
        place = np.zeros(n)
        place[n - 1 if previous is None else previous] = 1.0
        out.append((waiting, place))
    return out
