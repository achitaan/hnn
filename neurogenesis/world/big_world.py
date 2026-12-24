"""
A world with as many objects as you like, for testing how the brain scales.

The hand-made world has 30 objects. Here objects are invented: each belongs to a family
(like fruit or tools) whose members share a shape and feel alike, so telling them apart
takes real perception. Every brain seed can live in a different world.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.world.sensory_world import ConceptSpec, EmbodiedWorld, SensorySample

_SHAPES = ("ball", "box", "wedge", "ring", "cross", "rod", "crescent", "star")
_PATTERNS = ("plain", "stripes", "spots", "cap")
_COLORS = np.array(
    [
        (0.90, 0.14, 0.14), (0.96, 0.88, 0.14), (0.18, 0.76, 0.24), (0.16, 0.40, 0.92),
        (0.50, 0.32, 0.16), (0.94, 0.94, 0.94), (0.96, 0.55, 0.10), (0.62, 0.22, 0.80),
        (0.95, 0.55, 0.72), (0.15, 0.78, 0.80),
    ],
    dtype=np.float32,
)
_SYLLABLES = [c + v for c in "bdfgklmnprstvz" for v in "aeiou"]


class BigWorld(EmbodiedWorld):
    """`n_objects` invented objects with images, touch, taste and sound."""

    def __init__(self, n_objects: int, seed: int = 0, family_size: int = 5):
        super().__init__(seed=seed)
        r = np.random.default_rng(seed + 12_345)
        self.specs: Dict[str, ConceptSpec] = {}
        self._looks: Dict[str, dict] = {}
        names: List[str] = []
        while len(names) < n_objects:
            name = "".join(r.choice(_SYLLABLES, size=3))
            if name not in names:
                names.append(name)
        seen_looks = set()
        for i, name in enumerate(names):
            if i % family_size == 0:
                shape = str(r.choice(_SHAPES))
                centre = r.uniform(0.1, 0.9, size=24)
            # Family members differ from each other about a third as much as families do.
            senses = np.clip(centre + r.normal(0.0, 0.14, size=24), 0.0, 1.0)
            while True:
                color, accent = r.choice(len(_COLORS), size=2, replace=False)
                look = (shape, str(r.choice(_PATTERNS)), int(color), int(accent))
                if look not in seen_looks:
                    seen_looks.add(look)
                    break
            self._looks[name] = dict(
                shape=look[0], pattern=look[1], color=_COLORS[color], accent=_COLORS[accent],
                size=float(r.uniform(6.0, 8.5)), aspect=float(r.uniform(0.65, 1.0)),
            )
            self.specs[name] = ConceptSpec(
                name=name, category="invented", description="", attributes=(), visual_style="",
                touch=tuple(senses[:8]), taste=tuple(senses[8:18]), sound=tuple(senses[18:]),
            )
        self.core_concepts = names
        self.novel_concepts = []
        self.all_concepts = names

    def sample(
        self,
        concept: str,
        *,
        variation: float = 1.0,
        sensory_noise: float = 0.035,
        rng: Optional[np.random.Generator] = None,
    ) -> SensorySample:
        r = rng if rng is not None else self.rng
        spec = self.specs[concept]

        def noisy(vec: Sequence[float]) -> np.ndarray:
            arr = np.asarray(vec, dtype=np.float32)
            return np.clip(arr + r.normal(0.0, sensory_noise * variation, arr.shape), 0.0, 1.0).astype(np.float32)

        return SensorySample(
            concept=concept, image=self._render(concept, r, variation),
            touch=noisy(spec.touch), taste=noisy(spec.taste), sound=noisy(spec.sound), words=(concept,),
        )

    def _render(self, concept: str, r: np.random.Generator, variation: float) -> np.ndarray:
        look = self._looks[concept]
        u = r.uniform(-1.0, 1.0, size=8) * variation
        yy, xx = np.mgrid[0:24, 0:24].astype(np.float32)
        dx, dy, angle = xx - 11.5 - 1.5 * u[0], yy - 11.5 - 1.5 * u[1], 0.18 * u[2]
        radius = look["size"] * (1.0 + 0.1 * u[3])
        x = (dx * np.cos(angle) - dy * np.sin(angle)) / radius
        y = (dx * np.sin(angle) + dy * np.cos(angle)) / (radius * look["aspect"])
        mask, color = paint_object(look, x, y, 0.05 * u[4:7])
        light = 0.7 + 0.3 * np.clip(0.6 - 0.4 * x - 0.5 * y, 0.0, 1.0)
        img = np.full((24, 24, 3), 0.08 + 0.03 * u[7], dtype=np.float32)
        img[mask] = color[mask] * light[mask][:, None]
        return np.clip(img, 0.0, 1.0).astype(np.float32)


def paint_object(look: dict, x: np.ndarray, y: np.ndarray, shift: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Which points (x, y), in units of the object's own radius, it covers, and its colour there."""
    rho = np.hypot(x, y)
    mask = {
        "ball": rho <= 1,
        "box": np.maximum(abs(x), abs(y)) <= 0.85,
        "wedge": (abs(y) <= 0.95) & (abs(x) <= (y + 1.0) / 2),
        "ring": (rho <= 1) & (rho >= 0.5),
        "cross": (np.minimum(abs(x), abs(y)) <= 0.32) & (np.maximum(abs(x), abs(y)) <= 1),
        "rod": (abs(x) <= 0.32) & (abs(y) <= 1.15),
        "crescent": (rho <= 1) & (np.hypot(x - 0.5, y) >= 0.75),
        "star": rho <= 0.62 + 0.38 * np.cos(5 * np.arctan2(x, -y)),
    }[look["shape"]]
    accent = {
        "plain": np.zeros_like(mask),
        "stripes": np.sin(y * 7.0) > 0.2,
        "spots": (np.sin(x * 7.0) > 0.45) & (np.sin(y * 7.0) > 0.45),
        "cap": y < -0.35,
    }[look["pattern"]]
    color = np.where(accent[..., None], look["accent"], look["color"])
    return mask, np.clip(color + shift, 0.0, 1.0)
