"""
What reaches the brain from things and films, as receptors that fire or stay silent.

Things go through the eye, skin, tongue and ear of the sensory brain (`engine/encoders.py`),
plus receptors for size and, since that eye is blind to them, for fine specks and grain. Films go through two senses of their own: where the first thing is as
seen from the second one at the start, in the middle and at the end (`WHERE`), and how the two
move and change (`MOVE`). These two are computed from the film, not learned.

Each receptor drives a few cells, which adjust their thresholds to what is commonly felt, and
for each of them a partner that fires when it is silent (like ON and OFF cells in the eye). Cells
that usually fire together inhibit each other, so that ten cells which say the same count about
as much as one.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.ndimage import median_filter

from neurogenesis.engine.encoders import SOUND_DIMS, TASTE_DIMS, TOUCH_DIMS, PopulationEncoder, VisualRetinaEncoder
from neurogenesis.world.everyday_world import _STATE, MOMENTS

THING, WHERE, MOVE = SENSES = ("thing", "where", "move")
_I = {name: i for i, name in enumerate(_STATE)}
_SIZES = np.arange(0.0, 9.0, 0.75)          # what the receptors for size like best
_GRAIN = np.linspace(0.0, 0.5, 9)           # how much of a thing is specks
_ODD_SIZES = np.arange(-2.5, 2.6, 0.5)      # larger or smaller than usual


class ThingSenses:
    def __init__(self) -> None:
        self.eye = VisualRetinaEncoder()
        self.skin, self.tongue, self.ear = (PopulationEncoder(len(d)) for d in (TOUCH_DIMS, TASTE_DIMS, SOUND_DIMS))

    def __call__(self, felt: Dict[str, np.ndarray]) -> np.ndarray:
        size = np.exp(-(((felt["size"] - _SIZES) / 0.75) ** 2))
        return np.concatenate([
            self.eye.encode(felt["image"]), self.skin.encode(felt["touch"]), self.tongue.encode(felt["taste"]),
            self.ear.encode(felt["sound"]), self._grain(felt["image"]), size,
        ]).astype(np.float32)

    @staticmethod
    def _grain(image: np.ndarray) -> np.ndarray:
        """Single dark and single light points against what is around them, on the thing itself."""
        around = median_filter(image, size=(3, 3, 1))
        shown = np.linalg.norm(around - np.median(image[[0, -1]].reshape(-1, 3), axis=0), axis=-1) > 0.12
        apart = (image - around).sum(axis=-1)[shown]
        shares = [float((apart < -0.3).mean()), float((apart > 0.3).mean())] if len(apart) else [0.0, 0.0]
        return np.concatenate([np.exp(-(((s - _GRAIN) / 0.05) ** 2)) for s in shares])

    @staticmethod
    def odd_size(size: float, usual: Optional[float]) -> np.ndarray:
        """How far the size is from what is usual for such a thing; silent if that is not known."""
        if usual is None:
            return np.zeros(len(_ODD_SIZES), np.float32)
        return np.exp(-(((size - usual - _ODD_SIZES) / 0.5) ** 2)).astype(np.float32)


def where(film: np.ndarray, radii) -> np.ndarray:
    """`film` holds the two things in the order in which they are thought of."""
    a, b = film
    ra, rb = radii
    gap = a[:, :3] - b[:, :3]
    reach = ra + rb
    distance = np.linalg.norm(gap, axis=1)
    out: List[float] = []
    for t in (slice(0, 2), slice(MOMENTS // 2 - 1, MOMENTS // 2 + 2), slice(-2, None)):
        x, y, z = gap[t].mean(axis=0) / reach
        apart = distance[t].mean() / reach
        flat = np.hypot(x, z)
        out += [x, -x, y, -y, z, -z, abs(x), abs(z), flat, apart, -apart, y - flat, -y - flat, float(apart < 0.62)]
    angle = np.unwrap(np.arctan2(gap[:, 2], gap[:, 0]))
    level = np.hypot(gap[:, 0], gap[:, 2]) / reach
    above = level < 0.8
    out += [
        abs(angle[-1] - angle[0]), distance.min() / reach, distance.max() / reach,
        max((gap[above, 1] / reach).max(), 0.0) if above.any() else 0.0, max((-gap[above, 1] / reach).max(), 0.0) if above.any() else 0.0,
        float((distance / reach < 0.62).mean()), level.min(), abs(gap[level.argmin(), 2]) / reach,
        (distance[-1] - distance[0]) / reach, (distance[0] - distance[-1]) / reach, ra / rb,
    ]
    return np.array(out, np.float32)


def move(film: np.ndarray, radii) -> np.ndarray:
    out: List[float] = []
    steps = []
    for one, r in zip(film, radii):
        xyz, col = one[:, :3], lambda name: one[:, _I[name]]
        step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        steps.append(np.diff(xyz, axis=0))
        rises, turn = np.diff(xyz[:, 1]), np.diff(col("turn"))
        sideways = np.diff(xyz[:, 0])
        floor = xyz[:, 1] - r
        out += [
            step.sum(), step.max(), np.linalg.norm(xyz[-1] - xyz[0]), np.hypot(*(xyz[-1] - xyz[0])[[0, 2]]), np.abs(rises).sum(),
            np.abs(sideways).sum(), rises.max(), -rises.min(), xyz[-1, 1] - xyz[0, 1], xyz[0, 1] - xyz[-1, 1], floor.max(), floor.mean(),
            floor.min(), floor[-1], float((np.diff(np.sign(rises)) != 0).sum()), float((np.diff(np.sign(sideways)) != 0).sum()),
            float((step > 0.12).mean()), abs(col("turn")[-1] - col("turn")[0]), np.abs(turn).sum(), abs(col("turn")).mean(),
            col("size")[-1], col("size").min(), col("size").max(), np.abs(np.diff(col("size"))).max(), col("height")[-1], col("height")[0],
            col("pieces")[-1] - col("pieces")[0], col("warmth")[-1] - col("warmth")[0], col("warmth")[0] - col("warmth")[-1],
            col("wet")[-1] - col("wet")[0], col("dirt")[-1] - col("dirt")[0], col("dirt")[0] - col("dirt")[-1], col("paint")[-1],
            col("loud").max(), col("loud").mean(), col("ringing").mean(),
        ]
    a, b = film
    reach = sum(radii)
    gap = np.linalg.norm(a[:, :3] - b[:, :3], axis=1) / reach
    together = (steps[0] * steps[1]).sum(axis=1)
    toward = b[:-1, :3] - a[:-1, :3]
    toward /= np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), 1e-6)
    closing = (steps[0] * toward).sum(axis=1)          # the first thing's own movement towards the second
    leaving = (steps[1] * toward).sum(axis=1)          # the second one's movement away from the first
    out += [
        gap[0], gap[-1], gap.min(), gap.max(), gap[MOMENTS // 2], float((gap < 1.12).mean()), float((gap < 0.85).mean()), together.sum(),
        np.abs(np.diff(gap)).max(), closing.max(), closing.sum(), -closing.sum(), leaving.max(), leaving.sum(), -leaving.sum(),
        abs(a[:, 1] - b[:, 1]).max(), a[-1, 1] - b[-1, 1],
    ]
    return np.array(out, np.float32)


class Cells:
    """The cells behind a set of receptors: ON cells first, then their OFF partners."""
    LEVELS = (0.35, 0.6, 0.8, 0.93)
    STEPS = 5              # further thresholds at even steps, which tell apart what is rare: gone altogether, or only smaller

    def __init__(self, stepped: bool = False) -> None:
        self.stepped = stepped
        self.thresholds: Optional[np.ndarray] = None
        self.share: Optional[np.ndarray] = None       # what is left of each cell's say

    def adjust(self, felt: np.ndarray) -> None:
        """Set thresholds so that each cell fires for a certain share of what is commonly felt."""
        self.thresholds = np.quantile(felt, self.LEVELS, axis=0).astype(np.float32)
        if self.stepped:
            low, high = np.quantile(felt, (0.005, 0.995), axis=0)
            steps = [low + (high - low) * (k + 0.5) / self.STEPS for k in range(self.STEPS)]
            self.thresholds = np.concatenate([self.thresholds, np.array(steps, np.float32)])
        fired = np.array([self.fire(f) for f in felt], np.float32)
        z = (fired - fired.mean(axis=0)) / (fired.std(axis=0) + 1e-3)
        alike = (z.T @ z / len(z)) ** 2 - 1.0 / len(z)       # less what chance alone would make
        self.share = 1.0 / np.maximum(alike.sum(axis=1), 1.0)

    @property
    def n(self) -> int:
        return self.thresholds.size

    def fire(self, receptors: np.ndarray) -> np.ndarray:
        """Whether each ON cell fires; its OFF partner does the opposite."""
        return (receptors > self.thresholds).ravel()
