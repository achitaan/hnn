"""
Harder pictures: the invented objects of `BigWorld`, seen the way things look in a room.

An object can be anywhere in the picture, near or far, turned any way up, partly behind
something else, and in front of a busy background. Pictures are 48x48, twice as wide as the
eye's 24x24 centre of gaze. A film is a few frames in which the object drifts, turns and comes
closer or goes away, while whatever is around it stays put and the eye trembles.
"""

from __future__ import annotations

from typing import FrozenSet, Iterable, Optional, Tuple

import numpy as np

from neurogenesis.world.big_world import BigWorld, paint_object
from neurogenesis.world.sensory_world import SensorySample

PICTURE = 48
FRAMES = 5
HARD: Tuple[str, ...] = ("moved", "resized", "turned", "covered", "busy")


class SceneWorld(BigWorld):
    """
    `hard` names what makes the pictures difficult, any of `HARD`. With `films`, `sample`
    gives films of shape (FRAMES, 48, 48, 3) instead of single pictures of shape (48, 48, 3).
    """

    def __init__(self, n_objects: int, seed: int = 0, *, hard: Iterable[str] = HARD, films: bool = False):
        super().__init__(n_objects, seed=seed)
        self.hard: FrozenSet[str] = frozenset(hard)
        if not self.hard <= set(HARD):
            raise ValueError(f"unknown difficulty in {sorted(self.hard)}; choose from {HARD}")
        self.films = films

    def _render(self, concept: str, r: np.random.Generator, variation: float) -> np.ndarray:
        film = self.film(concept, r)[0]
        return film if self.films else film[FRAMES // 2]

    def _size(self, concept: str) -> float:
        """Radius in pixels at the usual distance."""
        return self._looks[concept]["size"]

    def _paint(self, concept: str, x: np.ndarray, y: np.ndarray, shift: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Which points, in units of the object's radius, it covers, and its colour there."""
        look = self._looks[concept]
        return paint_object(look, x, y / look["aspect"], shift)

    def film(self, concept: str, r: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """A film, and for each frame which pixels show the object (for scoring only, the brain never gets it)."""
        hard = self.hard
        radius = self._size(concept) * (r.uniform(0.9, 1.7) if "resized" in hard else 1.3)
        angle = r.uniform(-np.pi, np.pi) if "turned" in hard else r.uniform(-0.18, 0.18)
        room = max(PICTURE / 2 - 1.15 * radius - 1.0, 0.0) if "moved" in hard else 1.5
        centre = (PICTURE - 1) / 2 + r.uniform(-room, room, size=2)
        heading = r.uniform(-np.pi, np.pi)
        step = r.uniform(1.0, 2.0) * np.array([np.cos(heading), np.sin(heading)])
        turn, growth = r.uniform(-0.12, 0.12), r.uniform(-0.03, 0.03)
        shift = r.uniform(-0.05, 0.05, size=3)

        # Whatever stands still is painted a little larger than the picture, so the eye can tremble
        pad = 2
        around = _busy_background(r, PICTURE + 2 * pad) if "busy" in hard else np.full(
            (PICTURE + 2 * pad,) * 2 + (3,), 0.08 + 0.03 * r.uniform(-1, 1), dtype=np.float32)
        yy, xx = np.mgrid[0:PICTURE + 2 * pad, 0:PICTURE + 2 * pad].astype(np.float32) - pad

        def draw(t: int):
            c = centre + step * t
            size, a = radius * (1.0 + growth * t), angle + turn * t
            dx, dy = (xx - c[0]) / size, (yy - c[1]) / size
            mask, color = self._paint(concept, dx * np.cos(a) - dy * np.sin(a), dx * np.sin(a) + dy * np.cos(a), shift)
            light = 0.7 + 0.3 * np.clip(0.6 - 0.4 * dx - 0.5 * dy, 0.0, 1.0)
            return mask, color * light[..., None]

        times = np.arange(FRAMES) - FRAMES // 2
        frames = [draw(t) for t in times]
        cover = np.zeros(xx.shape, dtype=bool)
        cover_color = r.uniform(0.1, 0.9, size=3)
        if "covered" in hard:
            cover = _cover(r, frames[FRAMES // 2][0], xx, yy, centre, radius)
        film, shown = [], []
        for mask, color in frames:
            img = around.copy()
            img[mask] = color[mask]
            img[cover] = cover_color
            ox, oy = pad + r.integers(-1, 2, size=2)
            view = (slice(oy, oy + PICTURE), slice(ox, ox + PICTURE))
            film.append(img[view] + r.normal(0.0, 0.02, (PICTURE, PICTURE, 3)))
            shown.append((mask & ~cover)[view])
        return np.clip(film, 0.0, 1.0).astype(np.float32), np.array(shown)


def _busy_background(r: np.random.Generator, n: int) -> np.ndarray:
    """Overlapping patches of any colour, some striped, like furniture, rugs and toys."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    img = np.broadcast_to(r.uniform(0.1, 0.9, size=3), (n, n, 3)).astype(np.float32).copy()
    for _ in range(14):
        a = r.uniform(0, np.pi)
        cx, cy = r.uniform(0, n, size=2)
        u = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a)
        v = (yy - cy) * np.cos(a) - (xx - cx) * np.sin(a)
        w, h = r.uniform(4, 16, size=2)
        where = np.hypot(u / w, v / h) <= 1 if r.random() < 0.5 else np.maximum(abs(u) / w, abs(v) / h) <= 1
        color = r.uniform(0.1, 0.9, size=3)
        if r.random() < 0.4:
            other = r.uniform(0.1, 0.9, size=3)
            stripe = np.sin(u * r.uniform(0.6, 1.6)) > 0
            img[where & stripe] = color
            img[where & ~stripe] = other
        else:
            img[where] = color
    return img


def _cover(r, mask, xx, yy, centre, radius) -> np.ndarray:
    """Something plain standing in front of the object, hiding 15-40% of it."""
    for _ in range(200):
        a, side = r.uniform(-np.pi, np.pi), r.uniform(0.3, 1.0) * radius
        w, h = r.uniform(0.4, 1.1, size=2) * radius
        cx, cy = centre + side * np.array([np.cos(a), np.sin(a)])
        cover = (abs(xx - cx) <= w) & (abs(yy - cy) <= h)
        if 0.15 <= (cover & mask).sum() / mask.sum() <= 0.40:
            return cover
    return np.zeros_like(mask)
