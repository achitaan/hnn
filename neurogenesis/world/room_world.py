"""
The everyday objects of `EmbodiedWorld` (apple, fire, rock ...) in the hard pictures of `SceneWorld`.

The brain can speak about these objects, so this world tests seeing and speaking together.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_fill_holes, map_coordinates

from neurogenesis.world.scene_world import HARD, SceneWorld
from neurogenesis.world.sensory_world import (
    CONCEPT_SPECS, CORE_CONCEPTS, NOVEL_CONCEPTS, EmbodiedWorld, SensorySample, _render_retinal_image,
)

_SIZE = 8.0   # pixels, within the range of the invented objects


class RoomWorld(SceneWorld):
    """`close_ups` is the share of things that are held up close, as the 24x24 pictures of `EmbodiedWorld`."""

    def __init__(self, seed: int = 0, *, hard: Iterable[str] = HARD, films: bool = False, close_ups: float = 0.0):
        super().__init__(0, seed=seed, hard=hard, films=films)
        self.close_ups = close_ups
        self.specs = dict(CONCEPT_SPECS)
        self.core_concepts, self.novel_concepts = list(CORE_CONCEPTS), list(NOVEL_CONCEPTS)
        self.all_concepts = list(CONCEPT_SPECS)
        self._cut_out: Dict[str, Tuple[np.ndarray, np.ndarray, float, float, float]] = {}

    def _size(self, concept: str) -> float:
        return _SIZE

    def _paint(self, concept, x, y, shift):
        if concept not in self._cut_out:
            image = _render_retinal_image(CONCEPT_SPECS[concept].visual_style, variation=0.0)
            shown = binary_fill_holes(np.abs(image - image[0, 0]).max(axis=-1) > 0.02)
            ys, xs = np.nonzero(shown)
            cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
            self._cut_out[concept] = image, shown, cy, cx, float(np.hypot(ys - cy, xs - cx).max()) + 0.5
        image, shown, cy, cx, radius = self._cut_out[concept]
        where = [cy + y * radius, cx + x * radius]
        mask = map_coordinates(shown.astype(np.float32), where, order=1) > 0.5
        color = np.stack([map_coordinates(image[..., c], where, order=1) for c in range(3)], axis=-1)
        return mask, np.clip(color + shift, 0.0, 1.0)

    def sample(self, concept: str, *, variation: float = 1.0, sensory_noise: float = 0.035,
               rng: Optional[np.random.Generator] = None) -> SensorySample:
        if self.close_ups and (rng if rng is not None else self.rng).random() < self.close_ups:
            return EmbodiedWorld.sample(self, concept, variation=variation, sensory_noise=sensory_noise, rng=rng)
        s = super().sample(concept, variation=variation, sensory_noise=sensory_noise, rng=rng)
        s.words = (concept, *CONCEPT_SPECS[concept].attributes)
        return s
