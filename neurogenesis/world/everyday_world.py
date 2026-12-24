"""
A world of everyday things that differ from one another, stand somewhere and do something.

Things (`Thing`) are drawn, felt, tasted and heard. Any of them can be painted, heated, soaked,
broken and so on, so that a quality does not follow from what a thing is. A `Scene` is a short
film of two things: where they are, how they move and what changes, 13 moments long. The film is
kept as numbers (place, turn, size, warmth ... of each thing), not as pictures; only the things
themselves are seen as pictures, one glance each.

`ADJECTIVES`, `PLACES`, `PATHS` and the verbs say what is true in the world. The learner never
sees them: it gets glances, films and sentences.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from neurogenesis.world.everyday_things import KINDS, SIDE, USUAL_COLOR, load_pictures

GROUND = np.array([0.86, 0.80, 0.68], np.float32)
PAINTS: Dict[str, Tuple[float, float, float]] = {
    "red": (0.88, 0.10, 0.10), "orange": (0.98, 0.52, 0.05), "yellow": (0.98, 0.90, 0.10), "green": (0.10, 0.62, 0.18),
    "blue": (0.10, 0.28, 0.90), "purple": (0.50, 0.12, 0.72), "pink": (1.00, 0.52, 0.76), "brown": (0.42, 0.24, 0.10),
    "black": (0.06, 0.06, 0.06), "white": (1.00, 1.00, 1.00), "grey": (0.50, 0.50, 0.52),
}
_TOUCH = ("temperature", "hardness", "roughness", "moisture", "weight", "sharpness", "stickiness", "elasticity")
_TASTE = ("sweet", "sour", "salty", "bitter", "umami", "spicy", "fruity", "roasted", "minty", "valence")
_SOUND = ("loudness", "pitch", "crunch", "ringing", "sustain", "crackle")
_SPECIAL = {
    "hot": ("temperature", 0.92), "warm": ("temperature", 0.68), "cold": ("temperature", 0.08), "hard": ("hardness", 0.92),
    "soft": ("hardness", 0.08), "rough": ("roughness", 0.88), "smooth": ("roughness", 0.06), "wet": ("moisture", 0.92),
    "dry": ("moisture", 0.02), "heavy": ("weight", 0.92), "light": ("weight", 0.06), "sharp": ("sharpness", 0.92),
    "sticky": ("stickiness", 0.92), "springy": ("elasticity", 0.88), "sweet": ("sweet", 0.9), "sour": ("sour", 0.9),
    "salty": ("salty", 0.9), "bitter": ("bitter", 0.9), "spicy": ("spicy", 0.92), "savory": ("umami", 0.85),
    "fruity": ("fruity", 0.85), "roasted": ("roasted", 0.85), "minty": ("minty", 0.9), "loud": ("loudness", 0.92), "quiet": ("loudness", 0.04),
    "high": ("pitch", 0.9), "low": ("pitch", 0.1), "crunchy": ("crunch", 0.9), "ringing": ("ringing", 0.92),
    "splashing": ("crackle", 0.9), "crackling": ("crackle", 0.75),
}
_USUAL = {
    "temperature": 0.45, "hardness": 0.5, "roughness": 0.4, "moisture": 0.25, "weight": 0.45, "sharpness": 0.15,
    "stickiness": 0.1, "elasticity": 0.3, "valence": 0.4, "loudness": 0.4, "pitch": 0.5, "crunch": 0.25, "ringing": 0.2,
    "sustain": 0.4, "crackle": 0.15,
}


@dataclass
class Thing:
    word: str
    values: Dict[str, float]
    paint: Optional[str] = None
    scale: float = 1.0          # against what is usual for its kind
    dirt: float = 0.0
    pattern: str = "plain"
    broken: bool = False
    seen_as: int = 0            # seed of the glance

    @property
    def color(self) -> Optional[str]:
        return self.paint or USUAL_COLOR.get(self.word)

    @property
    def size(self) -> float:
        """How large it is, on the scale of `Kind.size` (each step is about twice as large)."""
        return KINDS[self.word].size + np.log2(self.scale)


def _value(name: str, test: Callable[[float], bool]) -> Callable[[Thing], bool]:
    return lambda thing: test(thing.values.get(name, 0.05))


# What each adjective takes to be true, how to make it so, and what it is about
@dataclass(frozen=True)
class Adjective:
    about: str
    holds: Callable[[Thing], bool]
    make: Callable[[Thing, np.random.Generator], None]


def _adjectives() -> Dict[str, Adjective]:
    out: Dict[str, Adjective] = {}

    def setter(attribute, choose):
        def make(thing, rng):
            setattr(thing, attribute, choose(rng))
        return make

    def dial(name, low, high):
        def make(thing, rng):
            thing.values[name] = float(rng.uniform(low, high))
        return make

    for color in PAINTS:
        out[color] = Adjective("paint", lambda t, c=color: t.color == c, setter("paint", lambda r, c=color: c))
    for word, low, high, holds in (
        ("big", 1.6, 2.1, lambda s: s > 1.5), ("large", 1.6, 2.1, lambda s: s > 1.5), ("huge", 3.0, 4.0, lambda s: s > 2.7),
        ("small", 0.48, 0.62, lambda s: s < 0.67), ("little", 0.48, 0.62, lambda s: s < 0.67), ("tiny", 0.25, 0.33, lambda s: s < 0.37),
    ):
        out[word] = Adjective("scale", lambda t, h=holds: h(t.scale), setter("scale", lambda r, a=low, b=high: float(r.uniform(a, b))))
    for word, name, low, high, holds in (
        ("hot", "temperature", 0.86, 1.0, lambda v: v > 0.82), ("cold", "temperature", 0.0, 0.14, lambda v: v < 0.18),
        ("warm", "temperature", 0.62, 0.74, lambda v: 0.58 < v < 0.78),
        ("soft", "hardness", 0.0, 0.14, lambda v: v < 0.18), ("hard", "hardness", 0.86, 1.0, lambda v: v > 0.82),
        ("smooth", "roughness", 0.0, 0.1, lambda v: v < 0.15), ("rough", "roughness", 0.82, 1.0, lambda v: v > 0.78),
        ("wet", "moisture", 0.85, 1.0, lambda v: v > 0.8), ("dry", "moisture", 0.0, 0.06, lambda v: v < 0.1),
        ("heavy", "weight", 0.86, 1.0, lambda v: v > 0.82), ("light", "weight", 0.0, 0.1, lambda v: v < 0.14),
        ("sharp", "sharpness", 0.85, 1.0, lambda v: v > 0.8), ("sticky", "stickiness", 0.85, 1.0, lambda v: v > 0.8),
        ("sweet", "sweet", 0.82, 1.0, lambda v: v > 0.75), ("sour", "sour", 0.82, 1.0, lambda v: v > 0.75),
        ("salty", "salty", 0.82, 1.0, lambda v: v > 0.75), ("bitter", "bitter", 0.82, 1.0, lambda v: v > 0.75),
        ("spicy", "spicy", 0.82, 1.0, lambda v: v > 0.75),
        ("crunchy", "crunch", 0.82, 1.0, lambda v: v > 0.75), ("loud", "loudness", 0.86, 1.0, lambda v: v > 0.82), ("quiet", "loudness", 0.0, 0.08, lambda v: v < 0.12),
    ):
        out[word] = Adjective(name, _value(name, holds), dial(name, low, high))
    out["dirty"] = Adjective("dirt", lambda t: t.dirt > 0.5, setter("dirt", lambda r: float(r.uniform(0.7, 1.0))))
    out["clean"] = Adjective("dirt", lambda t: t.dirt < 0.05, setter("dirt", lambda r: 0.0))
    for word, pattern in (("spotted", "spots"), ("striped", "stripes")):
        out[word] = Adjective("pattern", lambda t, p=pattern: t.pattern == p, setter("pattern", lambda r, p=pattern: p))
    out["broken"] = Adjective("broken", lambda t: t.broken, setter("broken", lambda r: True))
    return out


ADJECTIVES: Dict[str, Adjective] = _adjectives()


# -- Films ------------------------------------------------------------------------

MOMENTS = 13
_STATE = ("x", "y", "z", "turn", "size", "height", "pieces", "warmth", "wet", "dirt", "paint", "loud", "ringing")
_I = {name: i for i, name in enumerate(_STATE)}


class Track:
    """What one thing goes through during a film: one row per moment, one column per `_STATE`."""

    def __init__(self, radius: float, thing: Thing):
        self.radius = radius
        self.data = np.zeros((MOMENTS, len(_STATE)), np.float64)
        self["size"] = self["height"] = 1.0
        self["pieces"] = 1.0 if thing.broken else 0.0
        self["warmth"], self["wet"], self["dirt"] = thing.values["temperature"], thing.values["moisture"], thing.dirt
        self["loud"] = 0.05

    def __getitem__(self, name: str) -> np.ndarray:
        return self.data[:, _I[name]]

    def __setitem__(self, name: str, value) -> None:
        self.data[:, _I[name]] = value

    def at(self, xyz) -> None:
        self.data[:, :3] = xyz

    @property
    def xyz(self) -> np.ndarray:
        return self.data[:, :3]


@dataclass
class Scene:
    a: Thing
    b: Thing
    film: np.ndarray           # (2, MOMENTS, states), with the grain of the senses
    radii: Tuple[float, float]
    place: Optional[str] = None
    verb: Optional[str] = None
    path: Optional[str] = None


T = np.linspace(0.0, 1.0, MOMENTS)
PLACES = (
    "on", "in", "inside", "under", "below", "above", "over", "behind", "in front of", "next to", "beside", "near",
    "far from", "to the left of", "to the right of",
)
# Places that can be true together, so that one never serves as a wrong answer for the other
_ALIKE = [
    {"in", "inside"}, {"under", "below"}, {"above", "over"}, {"next to", "beside", "near", "to the left of", "to the right of"},
    {"near", "behind", "in front of", "on", "in", "inside", "under", "below"},
]
PATHS = ("to", "away from", "into", "out of", "onto", "off", "over", "under", "around", "past", "through")
GOING = ("walk", "run", "jump", "roll", "fly", "crawl", "slide")
STAYING = (
    "spin", "shake", "fall", "rise", "sleep", "sing", "shout", "cry", "grow", "shrink", "melt", "dance", "disappear", "burn", "crack",
)
ACTING = (
    "push", "pull", "throw", "drop", "lift", "carry", "kick", "hit", "touch", "hold", "eat", "bite", "lick", "wash", "heat",
    "cool", "break", "chase", "follow", "catch", "hug", "paint", "squash",
)


def places_alike(p: str, q: str) -> bool:
    return p == q or any(p in g and q in g for g in _ALIKE) and not (
        # Within the last group only "near" goes with everything
        "near" not in (p, q) and {p, q} <= _ALIKE[-1] and not any({p, q} <= g for g in _ALIKE[:-1]))


def _spot(place: str, a: float, b: float, r: np.random.Generator) -> np.ndarray:
    """Where the first thing is, seen from the second one."""
    side, near, tilt = r.choice([-1.0, 1.0]), r.uniform(0.0, 0.35), r.uniform(-0.25, 0.25)
    flat = lambda gap: np.array([side * (a + b + gap), a - b, tilt])    # both stand on the same floor
    if place == "on":
        return np.array([tilt * b, a + b, 0.3 * tilt])
    if place in ("in", "inside"):
        return np.array([tilt * (b - a), -0.3 * b * r.random(), 0.0])
    if place in ("under", "below"):
        return np.array([tilt * b, -(a + b) - r.uniform(0.1, 0.9), 0.3 * tilt])
    if place in ("above", "over"):
        return np.array([tilt * b, a + b + r.uniform(0.5, 1.5), 0.3 * tilt])
    if place in ("behind", "in front of"):
        return np.array([tilt * b, a - b, (1 if place == "behind" else -1) * (a + b + near)])
    if place in ("next to", "beside"):
        return flat(near)
    if place == "near":
        angle = r.uniform(0, 2 * np.pi)
        gap = a + b + r.uniform(0.1, 0.9)
        return np.array([gap * np.cos(angle), a - b, gap * np.sin(angle)])
    if place == "far from":
        return flat(r.uniform(5.0, 8.0))
    if place in ("to the left of", "to the right of"):
        out = flat(r.uniform(0.0, 1.6))
        out[0] = abs(out[0]) * (-1 if "left" in place else 1)
        return out
    raise ValueError(place)


def _way(path: Optional[str], a: float, b: float, r: np.random.Generator) -> np.ndarray:
    """A few points on the way, seen from the second thing; moved through at an even pace."""
    side = r.choice([-1.0, 1.0])
    flip = np.array([side, 1, 1])
    away = np.array([a + b + r.uniform(3.0, 5.0), a - b, r.uniform(-0.8, 0.8)])
    by = np.array([a + b + r.uniform(0.0, 0.3), a - b, 0.0])
    inside, on = np.array([0.0, -0.3 * b, 0.0]), np.array([0.0, a + b, 0.0])
    opposite = away * [-1, 1, 1]
    if path is None:     # it does not concern the other thing
        start = np.array([r.uniform(6, 9), a - b, r.uniform(-4, 4)])
        angle = r.uniform(0, 2 * np.pi)
        return np.array([start, start + r.uniform(3.0, 5.0) * np.array([np.cos(angle), 0, np.sin(angle)])]) * flip
    ways = {
        "to": [away, by], "away from": [by, away], "into": [away, inside], "out of": [inside, away],
        "onto": [away, by + [0, 2 * b + 0.3, 0], on], "off": [on, by + [0, 2 * b + 0.3, 0], by + [0.6, 0, 0]],
        "over": [away, [0, a + b + r.uniform(0.4, 1.0), 0], opposite],
        "under": [away * [1, 0, 1] - [0, a + b + 0.3, 0], [0, -(a + b) - 0.3, 0], opposite * [1, 0, 1] - [0, a + b + 0.3, 0]],
        "past": [by * [0, 1, 0] + [away[0], 0, -(a + b + 0.4)], by * [0, 1, 0] + [-away[0], 0, -(a + b + 0.4)]],
        "through": [away * [1, 1, 0], inside, opposite * [1, 1, 0]],
        "around": [
            [(a + b + 0.6) * np.cos(w), a - b, (a + b + 0.6) * np.sin(w)] for w in np.linspace(0, 2 * np.pi, 13) + r.uniform(0, 6)
        ],
    }
    return np.array([np.asarray(p, float) for p in ways[path]]) * flip


def _along(way: np.ndarray, share: np.ndarray) -> np.ndarray:
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
    s = np.clip(share, 0, 1) * length[-1]
    return np.stack([np.interp(s, length, way[:, k]) for k in range(3)], axis=1)


def _go(track: Track, verb: str, way: np.ndarray, r: np.random.Generator) -> None:
    time, hops, height, turns, crouch, lift = {
        "walk": (0.9, 5, 0.10, 0, 1.0, 0.0), "run": (0.42, 4, 0.22, 0, 1.0, 0.0), "jump": (0.7, 3, 0.9, 0, 1.0, 0.0),
        "roll": (0.65, 0, 0.0, 2.2, 1.0, 0.0), "fly": (0.55, 9, 0.12, 0, 1.0, 1.3), "crawl": (1.0, 6, 0.03, 0, 0.55, 0.0),
        "slide": (0.6, 0, 0.0, 0, 1.0, 0.0),
    }[verb]
    share = T / (time * r.uniform(0.9, 1.1))
    track.at(_along(way, share))
    going = np.clip(share, 0, 1)
    track["y"] += height * np.abs(np.sin(np.pi * hops * going)) + lift * np.sin(np.pi * going)
    track["turn"] = 2 * np.pi * turns * going * r.uniform(0.9, 1.1)
    track["height"] = crouch


def _stay(track: Track, verb: str, r: np.random.Generator) -> None:
    ramp = np.clip((T - 0.2) / 0.6, 0, 1)
    if verb == "spin":
        track["turn"] = 2 * np.pi * r.uniform(2, 3) * T
    elif verb == "shake":
        track["x"] += 0.15 * (-1.0) ** np.arange(MOMENTS)
    elif verb == "fall":
        track["y"] += r.uniform(2.0, 3.0) * (1 - np.clip(T / 0.6, 0, 1) ** 2)
        track["turn"] = 1.2 * T
    elif verb == "rise":
        track["y"] += r.uniform(2.0, 3.0) * T
    elif verb == "sleep":
        track["turn"], track["height"], track["loud"] = np.pi / 2, 0.6, 0.0
    elif verb == "sing":
        track["loud"], track["ringing"] = 0.6, 0.95
    elif verb == "shout":
        track["loud"], track["ringing"] = np.where((T > 0.2) & (T < 0.6), 1.0, 0.05), 0.2
    elif verb == "cry":
        track["loud"], track["ringing"] = 0.7, 0.4
        track["wet"] = np.maximum(track["wet"], track["wet"] + 0.6 * ramp)
    elif verb == "grow":
        track["size"] = 1 + r.uniform(0.6, 1.0) * ramp
    elif verb == "shrink":
        track["size"] = 1 - r.uniform(0.4, 0.6) * ramp
    elif verb == "melt":
        track["height"], track["wet"] = 1 - 0.8 * ramp, np.maximum(track["wet"], ramp)
        track["warmth"] += 0.2 * ramp
    elif verb == "dance":
        track["x"] += 0.5 * np.sin(4 * np.pi * T)
        track["y"] += 0.3 * np.abs(np.sin(6 * np.pi * T))
        track["turn"] = 1.5 * np.sin(4 * np.pi * T)
    elif verb == "disappear":
        track["size"] = np.where(T < r.uniform(0.35, 0.65), 1.0, 0.0)
    elif verb == "burn":
        track["warmth"], track["loud"] = np.maximum(track["warmth"], 0.4 + 0.7 * ramp), 0.5
        track["dirt"] = np.maximum(track["dirt"], ramp)
    elif verb == "crack":
        track["pieces"], track["loud"] = np.where(T > 0.4, 1.0, track["pieces"]), np.where(abs(T - 0.4) < 0.1, 0.9, 0.05)
    else:
        raise ValueError(verb)


def _act(one: Track, two: Track, verb: str, r: np.random.Generator) -> None:
    a, b = one.radius, two.radius
    side = r.choice([-1.0, 1.0])
    ramp = np.clip((T - 0.3) / 0.5, 0, 1)
    close = a + b
    stand = lambda gap: np.stack([side * -(np.asarray(gap) * np.ones(MOMENTS)), np.full(MOMENTS, a), np.zeros(MOMENTS)], axis=1)
    two["y"] = b
    if verb in ("push", "pull", "carry"):
        far = r.uniform(3.0, 5.0) * ramp
        one.at(stand(close + 2 * np.clip(1 - T / 0.3, 0, 1)))
        one["x"] += side * far * (-1 if verb == "pull" else 1)
        two["x"] = side * far * (-1 if verb == "pull" else 1)
        if verb == "carry":
            two["y"] = b + np.clip(T / 0.3, 0, 1) * 1.2
    elif verb in ("throw", "kick"):
        far = r.uniform(5.0, 8.0) * np.clip((T - 0.3) / 0.35, 0, 1)
        one.at(stand(close + (0 if verb == "throw" else 1.5) * np.clip(1 - T / 0.3, 0, 1)))
        two["x"] = side * far
        if verb == "throw":
            two["y"] = b + 1.0 * np.clip(T / 0.2, 0, 1) * (T < 0.65) + 2.0 * np.sin(np.pi * np.clip((T - 0.3) / 0.35, 0, 1))
        else:
            one["loud"] = two["loud"] = np.where(abs(T - 0.3) < 0.08, 0.7, 0.05)
    elif verb in ("drop", "lift", "hold"):
        up = {"drop": 1.6 * (1 - np.clip((T - 0.4) / 0.2, 0, 1) ** 2), "lift": 1.6 * ramp, "hold": 1.2}[verb]
        one.at(stand(close))
        two["y"] = b + up
        if verb == "drop":
            two["loud"] = np.where(abs(T - 0.62) < 0.08, 0.7, 0.05)
    elif verb in ("hit", "touch"):
        reach = np.exp(-((T - 0.45) / (0.06 if verb == "hit" else 0.25)) ** 2)
        one.at(stand(close + (1.6 if verb == "hit" else 0.8) * (1 - reach)))
        if verb == "hit":
            two["loud"] = 0.05 + 0.8 * (reach > 0.4)
            two["x"] = side * 0.15 * np.sin(20 * T) * (T > 0.45)
    elif verb in ("eat", "bite", "lick"):
        one.at(stand(close + 0.8 * np.clip(1 - T / 0.3, 0, 1)))
        two["size"] = {"eat": 1 - ramp, "bite": np.where(T > 0.45, 0.75, 1.0), "lick": 1.0}[verb]
        one["loud"] = {"eat": 0.45, "bite": np.where(abs(T - 0.45) < 0.08, 0.5, 0.05), "lick": 0.1}[verb]
        if verb == "lick":
            two["wet"] = np.minimum(two["wet"] + 0.35 * ramp, 1.0)
            one["y"] += 0.15 * np.sin(8 * np.pi * T)
    elif verb in ("wash", "heat", "cool", "paint", "break", "squash"):
        one.at(stand(close + 0.8 * np.clip(1 - T / 0.3, 0, 1)))
        if verb == "wash":
            two["dirt"], two["wet"] = np.maximum(two["dirt"], 0.6) * (1 - ramp), np.maximum(two["wet"], ramp)
            one["x"] += 0.12 * np.sin(10 * np.pi * T)
        elif verb == "heat":
            two["warmth"] = np.minimum(two["warmth"], 0.5) * (1 - ramp) + 0.95 * ramp
        elif verb == "cool":
            two["warmth"] = np.maximum(two["warmth"], 0.5) * (1 - ramp) + 0.05 * ramp
        elif verb == "paint":
            two["paint"] = ramp
            one["y"] += 0.2 * np.sin(6 * np.pi * T)
        elif verb == "break":
            two["pieces"], two["loud"] = np.where(T > 0.5, 1.0, 0.0), np.where(abs(T - 0.5) < 0.08, 0.95, 0.05)
        else:
            two["height"] = 1 - 0.75 * ramp
            one["y"] = a + 2 * b * np.maximum(two["height"], 0.25)
            one["x"] = 0.0
    elif verb in ("chase", "follow"):
        gap = close + r.uniform(1.0, 1.8)
        far = r.uniform(7.0, 10.0) * T if verb == "chase" else r.uniform(2.5, 4.0) * T
        bob = 0.2 if verb == "chase" else 0.08
        one.at(stand(gap))
        for track, phase in ((one, 0.0), (two, 0.8)):
            track["x"] += side * far
            track["y"] += bob * np.abs(np.sin(4 * np.pi * T + phase))
    elif verb == "catch":
        one.at(stand(close))
        fly = np.clip(T / 0.55, 0, 1)
        two["x"] = side * r.uniform(5.0, 8.0) * (1 - fly)
        two["y"] = b + 0.8 + 2.0 * np.sin(np.pi * fly)
    elif verb == "hug":
        one.at(stand(np.maximum(close + 0.8 * np.clip(1 - T / 0.3, 0, 1) - 0.35 * close * ramp, 0.0)))
    else:
        raise ValueError(verb)


class EverydayWorld:
    def __init__(self, seed: int = 0, words: Optional[Sequence[str]] = None):
        self.rng = np.random.default_rng(seed + 170_000)
        self.words = list(words or KINDS)
        self.pictures = load_pictures()

    # -- Things -------------------------------------------------------------

    def thing(self, word: Optional[str] = None, qualities: Sequence[str] = (), but: Sequence[str] = (), altered: int = 2) -> Thing:
        """
        Something of this kind, with these qualities and without those of `but`. Up to `altered`
        other qualities are changed from what is usual, at random.
        """
        r = self.rng
        word = word or str(r.choice(self.words))
        given = {ADJECTIVES[q].about for q in qualities}
        for _ in range(200):
            values = dict(_USUAL)
            values.update(_SPECIAL[s] for s in KINDS[word].special)
            thing = Thing(word, {k: float(np.clip(v + r.normal(0, 0.03), 0, 1)) for k, v in values.items()},
                          scale=float(np.exp(r.normal(0, 0.08))), dirt=float(r.uniform(0.1, 0.3)), seen_as=int(r.integers(2**31)))
            changed = set(given)
            for q in r.permutation(list(ADJECTIVES))[: r.integers(altered + 1)]:
                if ADJECTIVES[q].about not in changed:
                    changed.add(ADJECTIVES[q].about)
                    ADJECTIVES[q].make(thing, r)
            for q in qualities:
                ADJECTIVES[q].make(thing, r)
            for q in but:
                about = ADJECTIVES[q].about
                if ADJECTIVES[q].holds(thing) and about in thing.values:
                    thing.values[about] = float(r.uniform(0.35, 0.5))     # nothing special
                elif ADJECTIVES[q].holds(thing) and about == "paint" and about not in given:
                    thing.paint = str(r.choice([c for c in PAINTS if c not in but]))
            if all(ADJECTIVES[q].holds(thing) for q in qualities) and not any(ADJECTIVES[q].holds(thing) for q in but):
                return thing
        raise ValueError(f"cannot make a {word} that is {qualities} but not {but}")

    def glance(self, thing: Thing) -> np.ndarray:
        """24x24 picture of the thing in the middle of the gaze."""
        r = np.random.default_rng(thing.seen_as)
        picture = self.pictures[thing.word]
        yy, xx = np.mgrid[0:24, 0:24].astype(np.float32) - 11.5
        angle, zoom = r.uniform(-0.2, 0.2), 32 / 20.5 * r.uniform(0.95, 1.08)
        dx, dy = xx - r.uniform(-1, 1), yy - r.uniform(-1, 1)
        if thing.broken:             # a gap runs through the middle
            crack = dx + 0.35 * dy
            gap = np.abs(crack) < 1.6
            dx = dx - np.sign(crack) * 1.6
        x = zoom * (dx * np.cos(angle) - dy * np.sin(angle)) + SIDE / 2 - 0.5
        y = zoom * (dx * np.sin(angle) + dy * np.cos(angle)) + SIDE / 2 - 0.5
        solid = map_coordinates(picture[..., 3], [y, x], order=1)
        color = np.stack([map_coordinates(picture[..., c] * picture[..., 3], [y, x], order=1) for c in range(3)], axis=-1)
        color /= np.maximum(solid, 1e-3)[..., None]
        if thing.broken:
            solid = np.where(gap, 0.0, solid)
        if thing.paint:              # paint leaves some of the light and dark
            light = color.mean(axis=-1, keepdims=True)
            shade = 0.75 + 0.5 * (light - (light * solid[..., None]).sum() / max(solid.sum(), 1.0))
            color = np.asarray(PAINTS[thing.paint], np.float32) * shade + r.uniform(-0.04, 0.04, 3)
        ink = 1.0 - np.round(color.mean())
        if thing.pattern == "stripes":
            color = np.where((np.sin(1.7 * (yy + r.uniform(0, 4))) > 0.35)[..., None], ink, color)
        elif thing.pattern == "spots":
            s, t = r.uniform(0, 4, 2)
            color = np.where(((np.sin(1.25 * (xx + s)) > 0.5) & (np.sin(1.25 * (yy + t)) > 0.5))[..., None], ink, color)
        smudge = r.random((24, 24)) < 0.3 * thing.dirt
        color = np.where(smudge[..., None], np.array([0.30, 0.22, 0.12]), color)
        image = color * solid[..., None] + GROUND * (1 - solid[..., None])
        return np.clip(image + r.normal(0, 0.015, image.shape), 0, 1).astype(np.float32)

    def feel(self, thing: Thing, names: Sequence[str]) -> np.ndarray:
        noise = np.random.default_rng(thing.seen_as + 1).normal(0, 0.035, len(_TOUCH + _TASTE + _SOUND))
        order = {n: i for i, n in enumerate(_TOUCH + _TASTE + _SOUND)}
        return np.array([np.clip(thing.values.get(n, 0.05) + noise[order[n]], 0, 1) for n in names], np.float32)

    def senses(self, thing: Thing) -> Dict[str, np.ndarray]:
        return {
            "image": self.glance(thing), "touch": self.feel(thing, _TOUCH), "taste": self.feel(thing, _TASTE),
            "sound": self.feel(thing, _SOUND), "size": np.float32(thing.size + np.random.default_rng(thing.seen_as + 2).normal(0, 0.1)),
        }

    # -- Scenes -------------------------------------------------------------

    def scene(self, a: Thing, b: Thing, *, place: Optional[str] = None, verb: Optional[str] = None, path: Optional[str] = None) -> Scene:
        """`a` is somewhere, or goes, or does something by itself or to `b`."""
        r = self.rng
        inside = place in ("in", "inside") or path in ("into", "out of", "through")
        rb = float(r.uniform(0.5, 0.8))
        ra = rb * float(r.uniform(0.3, 0.55)) if inside else float(r.uniform(0.4, 0.8))
        one, two = Track(ra, a), Track(rb, b)
        if place:
            one.at(_spot(place, ra, rb, r) + [0, rb, 0])
            two["y"] = rb
            lift = max(0.0, ra - one["y"].min())     # nothing is below the floor
            one["y"] += lift
            two["y"] += lift
        elif verb in GOING:
            two["y"] = rb + (2 * ra + 0.4 if path == "under" else 0.0)
            _go(one, verb, _way(path, ra, rb, r) + two.xyz[0], r)
        elif verb in STAYING:
            one.at([r.choice([-1, 1]) * r.uniform(2.0, 6.0), ra, r.uniform(-1.5, 1.5)])
            two["y"] = rb
            _stay(one, verb, r)
        elif verb in ACTING:
            _act(one, two, verb, r)
        else:
            raise ValueError(f"unknown verb {verb}")
        middle = np.array([*r.uniform(-1, 1, 1), 0.0, *r.uniform(-1, 1, 1)])
        for track in (one, two):
            track.data[:, :3] += middle + r.normal(0, 0.02, (MOMENTS, 3))
            track.data[:, 3:] += r.normal(0, 0.02, (MOMENTS, len(_STATE) - 3))
        return Scene(a, b, np.array([one.data, two.data]), (ra, rb), place, verb, path)
