"""
One diary for the whole brain.

Whatever a skill lives through goes in here in one form, and any other skill may learn from it:
a stove used on an errand can teach what heating does, and that can then be talked about.

`felt` is what a thing feels like, 24 numbers in the order of `FELT` (touch 8, taste 10, sound 6),
NaN where it was not sensed. `facts` is what else matters, as (group, value) pairs: ("place", 3),
("thing", "held"), ("lid", "shut"). The diary keeps what was sensed. It must never hold what only
the world knows, and it draws no conclusions: learning from it is up to the skills.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, FrozenSet, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

FELT: Tuple[Tuple[str, int], ...] = (("touch", 8), ("taste", 10), ("sound", 6))      # as in `brain.consequences`
N_FELT = sum(n for _, n in FELT)
Fact = Tuple[str, Union[str, int, bool]]


def join(senses: Mapping[str, Optional[np.ndarray]]) -> np.ndarray:
    """Touch, taste and sound as one row; NaN for a sense that is missing."""
    return np.concatenate([
        np.full(n, np.nan, np.float32) if senses.get(s) is None else np.asarray(senses[s], np.float32).reshape(n)
        for s, n in FELT])


def split(felt: np.ndarray) -> Dict[str, np.ndarray]:
    ends = np.cumsum([n for _, n in FELT])[:-1]
    return {s: part.astype(np.float32) for (s, _), part in zip(FELT, np.split(np.asarray(felt), ends))}


@dataclass(frozen=True, eq=False)
class Moment:
    """How things are for the one thing that the brain has in mind."""
    felt: np.ndarray
    facts: FrozenSet[Fact] = frozenset()

    def __post_init__(self) -> None:
        if np.shape(self.felt) != (N_FELT,):
            raise ValueError(f"felt must be {N_FELT} numbers, not {np.shape(self.felt)}")


@dataclass(frozen=True, eq=False)
class Episode:
    """`action` is what was done, `using` what it was done with, `words` what was said meanwhile."""
    before: Moment
    action: str
    after: Moment
    where: str                          # the skill or world that it comes from, such as "home" or "bench"
    using: Optional[str] = None
    words: Tuple[str, ...] = ()


class Diary:
    def __init__(self, episodes: Sequence[Episode] = ()) -> None:
        self.episodes: List[Episode] = list(episodes)

    def __len__(self) -> int:
        return len(self.episodes)

    def __iter__(self) -> Iterator[Episode]:
        return iter(self.episodes)

    def add(self, episode: Episode) -> None:
        self.episodes.append(episode)

    def only(self, fits: Callable[[Episode], bool]) -> "Diary":
        """A part of it, for instance `diary.only(lambda e: e.where != "home")` as if it had never lived there."""
        return Diary([e for e in self.episodes if fits(e)])

    def sample(self, n: int, rng: np.random.Generator) -> List[Episode]:
        return [self.episodes[int(i)] for i in rng.permutation(len(self.episodes))[:n]]

    def shuffled(self, rng: np.random.Generator) -> "Diary":
        """Every outcome goes with somebody else's beginning: as much experience, but it teaches nothing true."""
        order = rng.permutation(len(self.episodes))
        return Diary([
            Episode(e.before, e.action, self.episodes[int(i)].after, e.where, e.using, e.words)
            for e, i in zip(self.episodes, order)])

    def save(self, path: str | Path) -> None:
        both = [(e.before, e.after) for e in self.episodes]
        np.savez_compressed(
            path, before=np.array([b.felt for b, _ in both], np.float32).reshape(-1, N_FELT),
            after=np.array([a.felt for _, a in both], np.float32).reshape(-1, N_FELT),
            meta_json=json.dumps([
                [e.action, e.where, e.using, e.words, sorted(map(list, e.before.facts), key=str), sorted(map(list, e.after.facts), key=str)]
                for e in self.episodes]))

    @classmethod
    def load(cls, path: str | Path) -> "Diary":
        with np.load(path, allow_pickle=False) as data:
            meta, before, after = json.loads(str(data["meta_json"])), data["before"], data["after"]
        return cls([
            Episode(Moment(b, frozenset(map(tuple, was))), action, Moment(a, frozenset(map(tuple, now))), where, using, tuple(words))
            for (action, where, using, words, was, now), b, a in zip(meta, before, after)])
