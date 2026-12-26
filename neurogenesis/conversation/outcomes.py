"""
What verbs do to things: after "the boy ate the apple" there is no apple any more, after "the boy
washed the apple" there is.

Nobody explains that. The brain hears a verb while something happens to a thing, now and then misses
what, and looks whether the thing is still there. `Outcomes` learns one thing per verb: which of the two
it tends to be. It can also be told ("is the lemon gone ?", "yes"), for which it has to find the verb in
the sentence first, by the words around it. It hears every form by itself ("take", "took", "taken"). Verbs after which it is
now this and now that, and those it never heard, tell nothing.

Fixed by hand: that it is worth noticing whether a thing is gone. What happens with each verb is in
`world/verbs.py` and `world/more_verbs.py`, also written by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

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
    TOLD_TIMES = 30    # how often at most it goes over what it was told, until it is clear to it
    MISSED = 0.3       # how often a word around a verb is taken for an unheard one, for practice
    CLEAR = 0.25       # lead of one outcome over the other, in synapses of full strength, from which it counts

    def __init__(self, seed: int = 0, use_cpp: bool = True):
        self.circuit = Sorter(OUTCOMES, seed + 31, n_cues=1024, use_cpp=use_cpp)
        self.which_is_verb = Sorter(("verb", "other"), seed + 32, n_cues=2048, use_cpp=use_cpp)
        self.familiar: FrozenSet[str] = frozenset()     # words around verbs that it heard often
        self._known: Dict[str, Optional[str]] = {}

    def learn(self, watched: Sequence[Watched]) -> None:
        batch = 16
        for k in range(0, len(watched), batch):
            some = watched[k:k + batch]
            self.circuit.practise([[("verb", w.word)] for w in some], [w.outcome for w in some], self.LR)
        self._known.clear()

    def be_told(self, word: str, outcome: str) -> None:
        """Somebody says how it ended. Said on purpose, that counts for more than seeing it in passing: it goes over it until it knows."""
        for _ in range(self.TOLD_TIMES):      # now and then a word does not get through in practice
            self.circuit.practise([[("verb", word)]], [outcome], self.LR)
            self._known.pop(word, None)
            if self.after(word) == outcome:
                return

    # -- Finding the verb ---------------------------------------------------------------
    @staticmethod
    def _place_cues(shape: Sequence[str], i: int) -> List[Tuple[str, ...]]:
        framed = ["<start>", "<start>", *shape, "<end>", "<end>"]
        b2, b1, _, a1, a2 = framed[i:i + 5]
        return [("before", b1), ("after", a1), ("around", b1, a1), ("before2", b2, b1), ("after2", a1, a2), ("things_before", str("<thing>" in shape[:i]))]

    def learn_places(self, sentences: Sequence[Tuple[Sequence[str], str]], things: FrozenSet[str]) -> None:
        """`sentences` with the word in them that was stressed, the verb. Some of the words around it are taken for unheard ones."""
        self.familiar = frozenset(w for words, verb in sentences for w in words if w != verb and w not in things)
        rng = np.random.default_rng(self.which_is_verb.seed)
        for (words, verb), lr in zip(sentences, np.geomspace(0.1, 0.01, len(sentences))):
            shape = ["<new>" if s.isalpha() and rng.random() < self.MISSED else s for s in self._shape(words, things)]
            at = list(words).index(verb)
            others = [i for i, w in enumerate(words) if w.isalpha() and w not in things and i != at]
            ask = [at, *(int(i) for i in rng.permutation(others)[:2])]
            self.which_is_verb.practise([self._place_cues(shape, i) for i in ask], ["verb"] + ["other"] * (len(ask) - 1), lr)

    def _shape(self, words: Sequence[str], things: AbstractSet[str]) -> List[str]:
        return ["<thing>" if w in things else w if w in self.familiar or not w.isalpha() else "<new>" for w in words]

    def find_verb(self, words: Sequence[str], things: AbstractSet[str]) -> Optional[str]:
        """The word that says what is done, known or not; None if no word is in the place of one."""
        could = [i for i, w in enumerate(words) if w.isalpha() and w not in things]
        if not could or not self.familiar:
            return None
        shape = self._shape(words, things)
        cues = [self._place_cues(shape, i) for i in could]
        verb, other = ([e for _, e in self.which_is_verb.sort(cues, [frozenset({kind})] * len(could))] for kind in ("verb", "other"))
        lead = np.subtract(verb, other)
        return words[could[int(np.argmax(lead))]] if lead.max() > 0 else None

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
        return {"seed": self.circuit.seed - 31, "circuit": self.circuit.state(), "places": self.which_is_verb.state(), "familiar": sorted(self.familiar)}

    def restore(self, state: Dict[str, Any], weights: np.ndarray, places: np.ndarray) -> None:
        self.circuit.restore(state["circuit"], weights)
        self.which_is_verb.restore(state["places"], places)
        self.familiar = frozenset(state["familiar"])
        self._known.clear()


def learn_outcomes(seed: int = 0, n: int = 12000, use_cpp: bool = True) -> Outcomes:
    outcomes = Outcomes(seed, use_cpp)
    outcomes.learn(watch(n, seed))
    return outcomes
