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
Synapses also fade a little each time their word is heard, so that little words such as "one",
which only happen to stand near "not", end up doing nothing.

Lessons have one such effect each. To understand a question, effects are applied in turn, from
the last word to the first, each to whatever all the words after it have found: "next to the one
that is not hot" finds what is not hot, then looks beside it. Words that do nothing mark where one
effect ends and the next begins ("next to | the one that is | not"); neighbours act together.

Still built in: that a word acts on what is described after it, that change comes in these two
forms, and that qualities add up. This is computed with a local rule, not by spiking neurons; the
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
    SHARPNESS = 4.0   # how strongly the brain expects the object that stands out most

    FADING = 0.01     # how much synapses shrink towards zero per lesson, in units of the learning rate
    DOES_NOTHING = 0.15   # a word whose synapses are all weaker than this only separates others

    def __init__(self) -> None:
        self.weights: Dict[str, np.ndarray] = {}

    def conversation_relation(self, word: str) -> Optional[str]:
        """Read one learned effect in the vocabulary of the conversation circuit.

        That circuit can track a side or a neighbour, or switch away from
        the thing just mentioned. A longer step has no corresponding role.
        """
        weights = self.weights.get(word)
        if weights is None:
            return None
        step = int(np.argmax(weights[1:]))
        if weights[step + 1] <= self.DOES_NOTHING:
            # With no strong step, a suppressed peak leaves the alternative.
            return "rel_other" if 1 + weights[0] + weights[1 + STEPS.index(0)] < 0 else None
        if abs(STEPS[step]) != 1:
            return None
        # A neighbour on either side can be valid. Try a named object at
        # each end of a row, where there is only one possible neighbour.
        row = np.eye(4)
        for start, neighbour in ((0, 1), (3, 2)):
            scores = self.evidence([([word], row[start])])
            if scores[neighbour] <= max(s for i, s in enumerate(scores) if i != neighbour):
                break
        else:
            return "rel_adjacent"
        return "rel_left" if STEPS[step] < 0 else "rel_right"

    def _acting_together(self, words: Sequence[str]) -> List[List[str]]:
        """Runs of neighbouring words that do something, the last run first."""
        runs: List[List[str]] = [[]]
        for w in reversed(words):
            if w in self.weights and np.abs(self.weights[w]).max() > self.DOES_NOTHING:
                runs[-1].append(w)
            elif runs[-1]:
                runs.append([])
        return [r for r in runs if r]

    def evidence(self, described: Described) -> np.ndarray:
        """How much a sentence speaks for each object."""
        found = np.zeros(len(described[0][1]))
        for words, seen in reversed(described):
            found = found + seen
            for k, run in enumerate(self._acting_together(words)):
                if k:  # the thing found so far, as a clear place
                    found = np.eye(len(found))[int(np.argmax(found))]
                found = found + np.sum([self.weights[w] for w in run], axis=0) @ _changes(found)
        return found

    def _added_up(self, described: Described) -> np.ndarray:
        """The same for a lesson, which has one effect, spread over any of its words."""
        total = np.zeros(len(described[0][1]))
        for words, seen in described:
            total += seen
            known = [self.weights[w] for w in dict.fromkeys(words) if w in self.weights]
            if known:
                total += np.sum(known, axis=0) @ _changes(seen)
        return total

    def learn(self, described: Described, target: int, lr: float) -> None:
        """Someone pointed at `target`."""
        evidence = self._added_up(described)
        expected = np.exp(self.SHARPNESS * (evidence - evidence.max()))
        surprise = -expected / expected.sum()
        surprise[target] += 1.0
        for words, seen in described:
            change = lr * (_changes(seen) @ surprise)
            for w in dict.fromkeys(words):
                changed = self.weights.get(w, 0.0) + change
                self.weights[w] = np.sign(changed) * np.maximum(np.abs(changed) - lr * self.FADING, 0.0)


def described_things(
    words: Sequence[str], lit_by: Dict[str, Optional[np.ndarray]], previous: Optional[int], n: int,
    lesson: bool = False,
) -> Described:
    """
    Split a question into described things and the words before each. `lit_by` has the map that a
    word lights up, or None for words about what is done; other words may change a map. With
    nothing described, they act on the object talked about just before, or else on the last named.

    In a `lesson`, words after the last described thing count too. Otherwise "one" would be learned
    as another "not": it stands before a described thing only in "the one that is not hot" and "the
    one next to the hot one". "The hot one" shows that it does nothing.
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
    elif lesson:
        out[-1] = (out[-1][0] + waiting, out[-1][1])
    return out
