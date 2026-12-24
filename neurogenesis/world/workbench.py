"""
A workbench: things that can be compared, and simple tools that tell something about them.

Senses are rough. A hand feels that fire is hotter than ice, but not which of two cups of tea
is hotter, and an eye does not see at a glance whether there are seven coins or eight. Every
tool shows one number on a dial. Nothing says what a tool is for: its dial has its own scale,
may run backwards, and one of the tools (`TOY`) moves but means nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_fill_holes, zoom

from neurogenesis.world.sensory_world import ALL_CONCEPTS, CONCEPT_SPECS, _render_retinal_image

MOST = 9            # things in a pile
VARIATION = 0.2     # how far one apple can be from the usual apple, in any quality
PICTURE = 48

# What a comparing word asks about: (sense, index, direction). For scoring and for the teacher
# only; the brain has to find it out.
WORDS: Dict[str, Tuple[str, int, int]] = {
    "hotter": ("touch", 0, 1), "colder": ("touch", 0, -1),
    "heavier": ("touch", 4, 1), "lighter": ("touch", 4, -1),
    "louder": ("sound", 0, 1), "quieter": ("sound", 0, -1),
    "more": ("number", 0, 1), "fewer": ("number", 0, -1),
    # No tool on the bench helps with these
    "harder": ("touch", 1, 1), "softer": ("touch", 1, -1),
    "rougher": ("touch", 2, 1), "smoother": ("touch", 2, -1),
    "sweeter": ("taste", 0, 1), "saltier": ("taste", 2, 1),
}
NEW_WORDS: Dict[str, Tuple[str, int, int]] = {"warmer": ("touch", 0, 1), "cooler": ("touch", 0, -1)}

TOOLS: Dict[str, Optional[Tuple[str, int]]] = {
    "thermometer": ("touch", 0), "scales": ("touch", 4), "sound_meter": ("sound", 0), "counter": ("number", 0),
    "toy": None,
}
NEW_TOOLS: Dict[str, Optional[Tuple[str, int]]] = {"presser": ("touch", 1)}


@dataclass(frozen=True)
class Thing:
    """Some objects of one kind, as they really are."""

    kind: str
    touch: np.ndarray
    taste: np.ndarray
    sound: np.ndarray
    number: int
    picture: np.ndarray

    def really(self, sense: str, index: int) -> float:
        return self.number / MOST if sense == "number" else float(getattr(self, sense)[index])


@dataclass(frozen=True)
class Dial:
    lowest: float
    highest: float
    bend: float


class Workbench:
    def __init__(self, seed: int = 0):
        """The same seed gives the same tools; every bench has its own dials."""
        rng = np.random.default_rng(seed + 90_000)
        self.measures = {**TOOLS, **NEW_TOOLS}
        self.dials: Dict[str, Dial] = {}
        for tool in self.measures:
            low, high = rng.uniform(0.0, 0.25), rng.uniform(0.75, 1.0)
            if rng.random() < 0.5:
                low, high = high, low
            self.dials[tool] = Dial(low, high, float(rng.uniform(0.6, 1.6)))
        self.broken: set = set()

    # -- Things -------------------------------------------------------------

    def thing(self, rng: np.random.Generator, kind: Optional[str] = None) -> Thing:
        kind = kind or str(rng.choice(ALL_CONCEPTS))
        spec = CONCEPT_SPECS[kind]
        senses = {
            s: np.clip(np.asarray(getattr(spec, s)) + rng.uniform(-VARIATION, VARIATION, len(getattr(spec, s))), 0, 1)
            for s in ("touch", "taste", "sound")
        }
        number = int(rng.integers(1, MOST + 1))
        return Thing(kind, number=number, picture=_pile(kind, number, rng), **senses)

    def pair(self, rng: np.random.Generator, word: str) -> Tuple[Thing, Thing]:
        """Two things that differ in what `word` asks about: half the time two of the same kind."""
        sense, index, _ = {**WORDS, **NEW_WORDS}[word]
        while True:
            a = self.thing(rng)
            b = self.thing(rng, a.kind if rng.random() < 0.5 else None)
            if abs(a.really(sense, index) - b.really(sense, index)) >= 0.02:
                return a, b

    @staticmethod
    def right_answer(word: str, a: Thing, b: Thing) -> int:
        sense, index, direction = {**WORDS, **NEW_WORDS}[word]
        return int(direction * (b.really(sense, index) - a.really(sense, index)) > 0)

    def sense(self, thing: Thing, rng: np.random.Generator, noise: float = 0.12) -> Dict[str, np.ndarray]:
        """One look, touch, taste and sound, as noisy as in `EmbodiedWorld`."""
        return {
            "image": np.clip(thing.picture + rng.normal(0, noise / 2, thing.picture.shape), 0, 1).astype(np.float32),
            **{
                s: np.clip(getattr(thing, s) + rng.normal(0, noise, len(getattr(thing, s))), 0, 1).astype(np.float32)
                for s in ("touch", "taste", "sound")
            },
        }

    # -- Tools --------------------------------------------------------------

    def use(self, tool: str, thing: Thing, rng: np.random.Generator) -> float:
        """What the dial shows, from 0 to 1."""
        measured, dial = self.measures[tool], self.dials[tool]
        if measured is None or tool in self.broken:
            shown = rng.random()
        else:
            shown = dial.lowest + (dial.highest - dial.lowest) * thing.really(*measured) ** dial.bend
        return float(np.clip(shown + rng.normal(0, 0.008), 0, 1))


_SMALL: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}


def _pile(kind: str, number: int, rng: np.random.Generator) -> np.ndarray:
    """A picture of `number` such objects, of slightly different sizes, on a plain ground."""
    if kind not in _SMALL:
        image = _render_retinal_image(CONCEPT_SPECS[kind].visual_style, variation=0.0)
        _SMALL[kind] = image, binary_fill_holes(np.abs(image - image[0, 0]).max(axis=-1) > 0.02).astype(np.float32)
    image, shown = _SMALL[kind]
    out = np.full((PICTURE, PICTURE, 3), 0.08, dtype=np.float32)
    cell = PICTURE // 3
    for place in rng.permutation(9)[:number]:
        size = rng.uniform(0.42, 0.62)
        small = np.clip(zoom(image, (size, size, 1), order=1), 0, 1)
        mask = zoom(shown, size, order=1) > 0.5
        n = len(mask)
        y, x = (int(v) for v in rng.integers(0, cell - n + 1, size=2) + cell * np.array(divmod(int(place), 3)))
        out[y:y + n, x:x + n][mask] = small[mask]
    return out
