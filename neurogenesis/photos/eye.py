"""
An eye for real photos: small features that nobody designed, learned by looking.

A photo is covered with small overlapping patches. The first stage evens out brightness and
contrast and removes what neighbouring points have in common, as retina and thalamus do. The second is a
sheet of feature cells that compete for every patch while the eye grows up: the cell that
responds most moves a little closer to what it saw. No words are involved.

To look at a photo, every feature reports how strongly it was found in ten places (the whole
photo, and each part of a 3x3 grid). As in the retina, each feature has an ON cell, which says that
it is there unusually strongly, and an OFF cell, which says that it is unusually missing. In each place only
the most unusual twentieth of either kind fires, so every photo makes the same number of cells
fire once.

Then it looks closer, at twice the detail, at 36 small parts one after another. There it does not matter where
something is: a feature has one ON and one OFF cell for all parts together. The hundred that were among the
most unusual in the most parts fire too. That finds small things without having to know first
where the thing is.

All of this is computed directly, not by spiking neurons; what it hands on are the cells that fire.
"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np

from neurogenesis.engine.encoders import VisualRetinaEncoder
from neurogenesis.world.photo_world import SIDE

SMALL = 48       # photos are looked at this small
PATCH = 6
STEP = 2
GRIDS = (1, 3)
PLACES = sum(g * g for g in GRIDS)
CLOSE_STEP = 3   # when looking closer, at the full 96x96
PARTS = 6        # by 6


def compete(seen: np.ndarray, cells: np.ndarray, rounds: int, rng: np.random.Generator) -> np.ndarray:
    """For everything seen the cell that responds most moves towards it; cells that never win start anew."""
    for _ in range(rounds):
        moved = np.zeros_like(cells)
        for i in range(0, len(seen), 20_000):
            part = seen[i:i + 20_000]
            response = part @ cells.T
            winner = response.argmax(1)
            order = np.argsort(winner, kind="stable")
            won, first = np.unique(winner[order], return_index=True)
            strength = response[order, winner[order]][:, None]
            moved[won] += np.add.reduceat(part[order] * strength, first)
        idle = np.linalg.norm(moved, axis=1) < 1e-6
        moved[idle] = seen[rng.choice(len(seen), int(idle.sum()))]
        cells = moved / np.linalg.norm(moved, axis=1, keepdims=True)
    return cells


class Eye:
    GROWN = ("mean", "whiten", "features", "usual", "spread", "close_usual", "close_spread")

    def __init__(self, seed: int, n_features: int = 400, firing: float = 0.05, n_close: int = 100):
        self.rng = np.random.default_rng([seed, 1])
        self.n_features = n_features
        self.n_firing = max(1, int(round(firing * n_features)))
        self.n_close = n_close       # 0: do not look closer
        self.n_each = max(1, self.n_firing // 4)     # unusual features of either kind that count in each part
        for grown in self.GROWN:
            setattr(self, grown, None)

    @property
    def n_cells(self) -> int:
        return 2 * (PLACES + bool(self.n_close)) * self.n_features

    @property
    def n_active(self) -> int:
        return 2 * PLACES * self.n_firing + self.n_close

    def state(self) -> Dict[str, np.ndarray]:
        """Everything needed to build the same eye again."""
        grown = {k: getattr(self, k) for k in self.GROWN if getattr(self, k) is not None}
        return {"n_features": self.n_features, "n_firing": self.n_firing, "n_close": self.n_close, **{f"eye_{k}": v for k, v in grown.items()}}

    @classmethod
    def from_state(cls, d: Mapping[str, np.ndarray]) -> "Eye":
        eye = cls(0, int(d["n_features"]), int(d["n_firing"]) / int(d["n_features"]), int(d["n_close"]))
        for k in (k for k in cls.GROWN if f"eye_{k}" in d):
            setattr(eye, k, d[f"eye_{k}"])
        return eye

    @staticmethod
    def _patches(pictures: np.ndarray, step: int, side: int = SMALL) -> Tuple[np.ndarray, int]:
        f = SIDE // side
        x = pictures.reshape(len(pictures), side, f, side, f, 3).mean((2, 4), dtype=np.float32) / 255
        w = np.lib.stride_tricks.sliding_window_view(x, (PATCH, PATCH), axis=(1, 2))[:, ::step, ::step]
        q = w.reshape(-1, 3 * PATCH * PATCH).copy()
        q -= q.mean(1, keepdims=True)
        q /= np.sqrt(q.var(1, keepdims=True) + 0.01)
        return q, w.shape[1]

    def grow_up(self, pictures: np.ndarray, n_patches: int = 300_000, rounds: int = 10) -> None:
        """Learn the features from some photos, without any words."""
        self.learn_features(pictures, n_patches, rounds)
        found = self._found(pictures[:4000])
        self.usual, self.spread = found.mean(0), found.std(0) + 1e-6
        if self.n_close:
            found = self._found_close(pictures[:1000])
            self.close_usual, self.close_spread = found.mean((0, 1)), found.std((0, 1)) + 1e-6

    def learn_features(self, pictures: np.ndarray, n_patches: int = 300_000, rounds: int = 10) -> None:
        seen = []
        each = n_patches * 100 // len(pictures) + 1
        for i in range(0, len(pictures), 100):
            q, _ = self._patches(pictures[i:i + 100], 3)
            seen.append(q[self.rng.choice(len(q), min(each, len(q)), replace=False)])
        q = np.concatenate(seen)
        self.mean = q.mean(0)
        d, v = np.linalg.eigh(np.cov(q.T))
        self.whiten = ((v / np.sqrt(d + 0.1)) @ v.T).astype(np.float32)
        q = (q - self.mean) @ self.whiten
        cells = self.rng.standard_normal((self.n_features, q.shape[1])).astype(np.float32)
        cells /= np.linalg.norm(cells, axis=1, keepdims=True)
        cells = compete(q, cells, rounds, self.rng)
        self.features = cells

    def _found(self, pictures: np.ndarray) -> np.ndarray:
        reach = self.whiten @ self.features.T
        out = np.empty((len(pictures), PLACES, self.n_features), dtype=np.float32)
        for i in range(0, len(pictures), 64):
            q, side = self._patches(pictures[i:i + 64], STEP)
            r = (q - self.mean) @ reach - 0.5
            np.maximum(r, 0, out=r)
            r = r.reshape(-1, side, side, self.n_features)
            place = 0
            for g in GRIDS:
                edge = np.linspace(0, side, g + 1).round().astype(int)
                for a in range(g):
                    for b in range(g):
                        out[i:i + 64, place] = r[:, edge[a]:edge[a + 1], edge[b]:edge[b + 1]].mean((1, 2))
                        place += 1
        return out

    def _found_close(self, pictures: np.ndarray) -> np.ndarray:
        reach = self.whiten @ self.features.T
        out = np.empty((len(pictures), PARTS * PARTS, self.n_features), dtype=np.float32)
        for i in range(0, len(pictures), 32):
            q, side = self._patches(pictures[i:i + 32], CLOSE_STEP, SIDE)
            r = (q - self.mean) @ reach - 0.5
            np.maximum(r, 0, out=r)
            edge = np.linspace(0, side, PARTS + 1).round().astype(int)
            r = np.add.reduceat(r.reshape(-1, side, side, self.n_features), edge[:-1], axis=1)
            r = np.add.reduceat(r, edge[:-1], axis=2)
            size = np.diff(edge)
            out[i:i + 32] = (r / (size[:, None] * size)[:, :, None]).reshape(len(r), -1, self.n_features)
        return out

    def _look_close(self, pictures: np.ndarray) -> np.ndarray:
        z = (self._found_close(pictures) - self.close_usual) / self.close_spread
        times = np.empty((len(z), 2, self.n_features))
        for off, unusual in enumerate((-z, z)):
            nth = np.partition(unusual, self.n_each - 1, axis=2)[:, :, self.n_each - 1, None]
            # In how many parts, and among equals how strongly over all
            times[:, off] = (unusual <= nth).sum(1) - 0.5 * np.tanh(unusual.mean(1))
        times = times.reshape(len(z), -1)
        return 2 * PLACES * self.n_features + np.sort(np.argpartition(-times, self.n_close, axis=1)[:, :self.n_close], axis=1)

    def look(self, pictures: np.ndarray) -> np.ndarray:
        """The cells that fire for each photo, (photos, n_active)."""
        whole = self._look_at_all(pictures)
        if not self.n_close:
            return whole
        close = [self._look_close(pictures[i:i + 256]) for i in range(0, len(pictures), 256)]
        return np.concatenate([whole, np.concatenate(close).astype(np.int32)], axis=1)

    def _look_at_all(self, pictures: np.ndarray) -> np.ndarray:
        out = np.empty((len(pictures), 2, PLACES, self.n_firing), dtype=np.int32)
        for i in range(0, len(pictures), 512):
            z = (self._found(pictures[i:i + 512]) - self.usual) / self.spread
            for off, unusual in enumerate((-z, z)):
                top = np.argpartition(unusual, self.n_firing, axis=2)[:, :, :self.n_firing]
                out[i:i + 512, off] = np.sort(top, axis=2) + self.n_features * (np.arange(PLACES)[:, None] + off * PLACES)
        return out.reshape(len(pictures), -1)


class FirstEye:
    """The 96 receptors the brain already had, for comparison. Each has four cells for its four usual levels."""

    LEVELS = 4

    def __init__(self) -> None:
        self.retina = VisualRetinaEncoder()
        self.n_active = self.retina.N_RECEPTORS
        self.n_cells = self.LEVELS * self.n_active

    def _sense(self, pictures: np.ndarray) -> np.ndarray:
        f = SIDE // 24
        small = pictures.reshape(len(pictures), 24, f, 24, f, 3).mean((2, 4), dtype=np.float32) / 255
        return np.stack([self.retina.encode(p) for p in small])

    def grow_up(self, pictures: np.ndarray) -> None:
        self.levels = np.quantile(self._sense(pictures), np.arange(1, self.LEVELS) / self.LEVELS, axis=0)

    def look(self, pictures: np.ndarray) -> np.ndarray:
        level = (self._sense(pictures)[None] > self.levels[:, None]).sum(0)
        return (self.LEVELS * np.arange(self.n_active) + level).astype(np.int32)
