"""
A deeper eye for real photos: three sheets of cells, each looking at what the one before it found.

  1. Small features (6x6 points), as in `Eye`, looked for all over the photo at its full 96x96.
  2. Combinations of them: what lies in a 3x3 neighbourhood of a 10x10 map. Again the cells compete, and the one that
     responds most moves a little closer to what it saw. No words are involved.
  3. Kinds of parts that matter. While captions are heard, every combination learns which words are said more
     often when it is somewhere in the photo. So each place says a little about every word. What counts there is what
     sets words apart; what varies without any word changing (light, a different pose, clutter) counts
     little. In this the cells of the third sheet compete, so places that mean the same come to look the same.

Only the third sheet is handed on: every cell reports how much of its kind of part there is in ten places (the
whole photo and a 3x3 grid), and in each place those that are most unusually present (ON) or missing (OFF) fire.

Nothing is passed back from one sheet to an earlier one: each learns from what reaches it, once, and is
then done. All of it is computed directly, not by spiking neurons. In particular, what combinations say about words is worked
out in one step from counts of what went together, where a simple error-correcting synapse would need many looks.
"""

from __future__ import annotations

from typing import Dict, Iterator, Mapping, Tuple

import numpy as np

from neurogenesis.photos.eye import CLOSE_STEP, GRIDS, PLACES, Eye, compete
from neurogenesis.world.photo_world import SIDE

MAP = 10         # the first sheet's finds are gathered in MAP x MAP places
NEAR = 3         # a combination covers this many of them each way
INNER = MAP - NEAR + 1
QUIET = 0.1      # weaker responses than this are not passed on


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def _evened(seen: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """What inputs have in common taken out, and what is left evened, in at most `n` directions."""
    d, v = np.linalg.eigh(np.cov(seen[:30_000].T))
    d, v = np.maximum(d[::-1][:n], 0), v[:, ::-1][:, :n]
    even = (v / np.sqrt(d + 0.1 * d.mean() + 1e-12)).astype(np.float32)
    return seen.mean(0) @ even, even


class DeepEye:
    GROWN = ("mean", "reach", "squeeze", "usual2", "even2", "combinations", "meaning", "usual3", "kinds", "usual", "spread")

    def __init__(self, seed: int, n_features: int = 400, n_combinations: int = 3200, n_kinds: int = 800, firing: float = 0.025):
        self.rng = np.random.default_rng([seed, 4])
        self.seed = seed
        self.n_features = n_features
        self.n_combinations = n_combinations
        self.n_kinds = n_kinds
        self.n_firing = max(1, int(round(firing * n_kinds)))
        for grown in self.GROWN:
            setattr(self, grown, None)

    @property
    def n_cells(self) -> int:
        return 2 * PLACES * self.n_kinds

    @property
    def n_active(self) -> int:
        return 2 * PLACES * self.n_firing

    def state(self) -> Dict[str, np.ndarray]:
        return {"n_firing": self.n_firing, **{f"eye_{k}": getattr(self, k) for k in self.GROWN}}

    @classmethod
    def from_state(cls, d: Mapping[str, np.ndarray]) -> "DeepEye":
        sizes = d["eye_reach"].shape[1], d["eye_combinations"].shape[1], d["eye_kinds"].shape[1]
        eye = cls(0, *sizes, firing=int(d["n_firing"]) / sizes[2])
        for k in cls.GROWN:
            setattr(eye, k, d[f"eye_{k}"])
        return eye

    # -- Looking ----------------------------------------------------------------
    def _first(self, pictures: np.ndarray) -> np.ndarray:
        """How strongly each small feature was found around each place, (photos * MAP * MAP, features)."""
        out = []
        for i in range(0, len(pictures), 32):
            q, side = Eye._patches(pictures[i:i + 32], CLOSE_STEP, SIDE)
            r = q @ self.reach
            r -= self.mean
            np.maximum(r, 0, out=r)
            edge = np.linspace(0, side, MAP + 1).round().astype(int)[:-1]
            r = np.add.reduceat(np.add.reduceat(r.reshape(-1, side, side, r.shape[1]), edge, axis=1), edge, axis=2)
            r = np.sqrt(r / 9).reshape(-1, r.shape[3])
            r -= r.mean(1, keepdims=True)
            out.append(r)
        return np.concatenate(out)

    def _neighbourhoods(self, pictures: np.ndarray) -> np.ndarray:
        x = (self._first(pictures) @ self.squeeze).reshape(len(pictures), MAP, MAP, -1)
        return np.lib.stride_tricks.sliding_window_view(x, (NEAR, NEAR), axis=(1, 2)).reshape(-1, NEAR * NEAR * x.shape[3])

    def _second(self, pictures: np.ndarray) -> np.ndarray:
        """How strongly each combination is found in each place, (photos * INNER * INNER, combinations)."""
        return np.maximum(_unit(self._neighbourhoods(pictures) @ self.even2 - self.usual2) @ self.combinations - QUIET, 0)

    def _third(self, pictures: np.ndarray) -> np.ndarray:
        """How much of each kind of part there is, (photos, PLACES, kinds)."""
        r = np.maximum(_unit(self._second(pictures) @ self.meaning - self.usual3) @ self.kinds - QUIET, 0)
        r = r.reshape(len(pictures), INNER, INNER, self.n_kinds)
        out = np.empty((len(r), PLACES, self.n_kinds), dtype=np.float32)
        place = 0
        for g in GRIDS:
            edge = np.linspace(0, INNER, g + 1).round().astype(int)
            for a in range(g):
                for b in range(g):
                    out[:, place] = r[:, edge[a]:edge[a + 1], edge[b]:edge[b + 1]].mean((1, 2))
                    place += 1
        return out

    def look(self, pictures: np.ndarray) -> np.ndarray:
        """The cells that fire for each photo, (photos, n_active)."""
        out = np.empty((len(pictures), 2, PLACES, self.n_firing), dtype=np.int32)
        for i in range(0, len(pictures), 200):
            z = (self._third(pictures[i:i + 200]) - self.usual) / self.spread
            for off, unusual in enumerate((-z, z)):
                top = np.argpartition(unusual, self.n_firing, axis=2)[:, :, :self.n_firing]
                out[i:i + 200, off] = np.sort(top, axis=2) + self.n_kinds * (np.arange(PLACES)[:, None] + off * PLACES)
        return out.reshape(len(pictures), -1)

    # -- Growing up -------------------------------------------------------------
    def _some(self, x: np.ndarray, n: int) -> np.ndarray:
        return x[self.rng.choice(len(x), min(n, len(x)), replace=False)]

    def _start(self, seen: np.ndarray, n: int) -> np.ndarray:
        return seen[self.rng.choice(len(seen), n, replace=len(seen) < n)]

    def grow_up(self, pictures: np.ndarray, said: np.ndarray, n_patches: int = 300_000, n_seen: int = 60_000, rounds: int = 12) -> None:
        """
        One sheet after the other. `said` is which words were said about each photo, (photos, words); only
        the third sheet uses it.
        """
        def groups(n: int, size: int) -> Iterator[np.ndarray]:
            n = min(n, len(pictures))
            return (pictures[i:i + size] for i in range(0, n, size))

        first = Eye(self.seed, self.n_features, n_close=0)
        first.learn_features(pictures[:3000], n_patches)
        self.reach = first.whiten @ first.features.T
        self.mean = first.mean @ self.reach + 0.5
        together = sum(r.T @ r for r in map(self._first, groups(1000, 100)))
        self.squeeze = np.linalg.eigh(together)[1][:, ::-1][:, :100].astype(np.float32)

        young = 10_000                                      # photos the competing cells learn from
        each = n_seen * 100 // min(young, len(pictures)) + 1
        seen = np.concatenate([self._some(self._neighbourhoods(x), each) for x in groups(young, 100)])
        self.usual2, self.even2 = _evened(seen, 300)
        seen = _unit(seen @ self.even2 - self.usual2)
        self.combinations = compete(seen, self._start(seen, self.n_combinations), rounds, self.rng).T

        self.meaning = self._what_places_say(pictures, said)
        seen = np.concatenate([self._some(self._second(x), each) @ self.meaning for x in groups(young, 100)])
        self.usual3, even3 = _evened(seen, 100)
        self.meaning = self.meaning @ even3                 # both steps in one
        seen = _unit(seen @ even3 - self.usual3)
        self.kinds = compete(seen, self._start(seen, self.n_kinds), rounds, self.rng).T

        found = np.concatenate([self._third(x) for x in groups(4000, 200)])
        self.usual, self.spread = found.mean(0), found.std(0) + 1e-6

    def _what_places_say(self, pictures: np.ndarray, said: np.ndarray, places: int = 10) -> np.ndarray:
        """
        What each combination says about the words of a photo, given all others (ridge regression), in the
        100 directions in which places differ most in what they say.
        """
        n = self.n_combinations
        rare = said.mean(0)
        unusual = ((said - rare) / np.sqrt(np.maximum(rare, 1e-3))).astype(np.float32)
        usual = np.mean([self._second(pictures[i:i + 100]).mean(0) for i in range(0, min(600, len(pictures)), 100)], axis=0)
        with_others, with_words = np.zeros((n, n)), np.zeros((n, said.shape[1]))
        for i in range(0, len(pictures), 200):
            r = self._second(pictures[i:i + 200]).reshape(-1, INNER * INNER, n)
            r = r[:, self.rng.choice(INNER * INNER, places, replace=False)] - usual
            with_words += r.sum(1).T @ unusual[i:i + 200]
            r = r.reshape(-1, n)
            with_others += r.T @ r
        with_others[np.diag_indices(n)] += 0.1 * np.trace(with_others) / n
        says = np.linalg.solve(with_others, with_words).astype(np.float32)
        told = np.concatenate([self._second(pictures[i:i + 100]) @ says for i in range(0, min(2000, len(pictures)), 100)])
        return (says @ np.linalg.eigh(np.cov(told.T))[1][:, ::-1][:, :100]).astype(np.float32)
