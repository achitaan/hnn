"""
What verbs do to things: after "the boy ate the apple" there is no apple any more, after "the boy
washed the apple" there is.

Nobody explains that. The brain hears a verb while something happens to a thing, now and then misses
what, and looks whether the thing is still there. `Outcomes` learns one thing per verb: which of the two
it tends to be. It hears every form by itself ("take", "took", "taken"). Verbs after which it is
now this and now that, and those it never heard, tell nothing.

Fixed by hand: that it is worth noticing whether a thing is gone. What happens with each verb is in
`world/verbs.py` and `world/more_verbs.py`, also written by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.sorting import Sorter
from neurogenesis.world.more_verbs import MORE_VERBS, all_forms
from neurogenesis.world.verbs import VERBS

GONE, STILL_THERE = OUTCOMES = ("gone", "still there")
TAKES_AWAY = frozenset({"vanishes", "changes_hands", "flies"})     # sights of a thing that is then out of reach
EVERYDAY: Dict[str, dict] = {**VERBS, **MORE_VERBS}


@dataclass(frozen=True)
class Watched:
    word: str         # the verb, as it was said
    outcome: str      # as far as it was noticed


def _thing_in(frame: dict) -> str:
    """What the sentence is about losing or keeping: the thing something is done to, else whoever is named."""
    named = [part[1] for part in frame["sentence"] if part != "VERB"]
    return next((who for who in ("T", "B") if who in named), named[0])


def outcome(verb: str) -> str:
    """What usually becomes of a thing when this is done to it, for whoever teaches."""
    frames = [f for f in EVERYDAY[verb]["frames"] if any(p != "VERB" and p[1] == "T" for p in f["sentence"])] or EVERYDAY[verb]["frames"]
    return GONE if any(TAKES_AWAY & {*f["seen"][_thing_in(f)]} for f in frames) else STILL_THERE


def watch(n: int, seed: int, verbs: Sequence[str] = tuple(EVERYDAY), overlooked: float = 0.15) -> List[Watched]:
    """`n` times somebody does something to a thing and says so. `overlooked`: how often the brain misses how it ended."""
    rng = np.random.default_rng(seed + 210_000)
    out = []
    for i in range(n):
        verb = verbs[i % len(verbs)]        # each about as often
        frames = EVERYDAY[verb]["frames"]
        frame = frames[int(rng.integers(len(frames)))]
        gone = bool(TAKES_AWAY & {*frame["seen"][_thing_in(frame)]}) and rng.random() >= overlooked
        said = [*dict.fromkeys(all_forms(verb).values())]
        out.append(Watched(said[int(rng.integers(len(said)))], GONE if gone else STILL_THERE))
    return [out[i] for i in rng.permutation(n)]


class Outcomes:
    LR = 0.2
    CLEAR = 0.25       # lead of one outcome over the other, in synapses of full strength, from which it counts

    def __init__(self, seed: int = 0, use_cpp: bool = True):
        self.circuit = Sorter(OUTCOMES, seed + 31, n_cues=1024, use_cpp=use_cpp)
        self._known: Dict[str, Optional[str]] = {}

    def learn(self, watched: Sequence[Watched]) -> None:
        batch = 16
        for k in range(0, len(watched), batch):
            some = watched[k:k + batch]
            self.circuit.practise([[("verb", w.word)] for w in some], [w.outcome for w in some], self.LR)
        self._known.clear()

    def after(self, word: str) -> Optional[str]:
        """What a thing is expected to be after this was done to it; None if there is no telling."""
        if word not in self._known:
            cue = ("verb", word)
            self._known[word] = None
            if cue in self.circuit.cues:
                kinds, waits = [], []
                for kind in OUTCOMES:      # how much speaks for each: how early it fires if it is the only one pushed
                    kinds.append(kind)
                    waits.append(self.circuit.sort([[cue]], [frozenset({kind})])[0][1])
                steps = int(np.ceil((1.1 * 2 + self.circuit.MARGIN) / self.circuit.PUSH))
                if abs(waits[0] - waits[1]) * steps * self.circuit.PUSH >= self.CLEAR:
                    self._known[word] = kinds[int(np.argmax(waits))]
        return self._known[word]

    def state(self) -> Dict[str, Any]:
        return {"seed": self.circuit.seed - 31, "circuit": self.circuit.state()}

    def restore(self, state: Dict[str, Any], weights: np.ndarray) -> None:
        self.circuit.restore(state["circuit"], weights)
        self._known.clear()


def learn_outcomes(seed: int = 0, n: int = 12000, use_cpp: bool = True) -> Outcomes:
    outcomes = Outcomes(seed, use_cpp)
    outcomes.learn(watch(n, seed))
    return outcomes
