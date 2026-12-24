"""
What is true in the brain's world, for building and scoring test items.

Models never see this module. It reads the ground-truth concept table, which is fine here because
it only writes questions and checks answers, as a teacher would.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

from neurogenesis.transformer.episodes import concept_sensory_profile
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CONCEPT_SPECS, CORE_CONCEPTS

THINGS: Tuple[str, ...] = CORE_CONCEPTS
# Qualities that are matters of judgement, or that the senses often get wrong, are not asked about
QUALITIES: Tuple[str, ...] = tuple(a for a in ATTRIBUTE_WORDS if a not in ("bright", "round", "edible", "hazard", "savory"))
OPPOSITE: Dict[str, str] = {
    a: b for x, y in (("hot", "cold"), ("soft", "hard"), ("smooth", "rough"), ("wet", "dry"), ("loud", "quiet"))
    for a, b in ((x, y), (y, x))
}
SENSE_OF: Dict[str, str] = {
    **{q: "look" for q in ("red", "yellow", "green", "blue", "brown", "white", "bright", "round")},
    **{q: "feel" for q in ("hot", "cold", "soft", "hard", "smooth", "rough", "sharp", "wet", "dry")},
    **{q: "taste" for q in ("sweet", "sour", "salty", "bitter", "spicy", "savory", "edible", "hazard")},
    **{q: "sound" for q in ("loud", "quiet", "crunchy")},
}
YES_ABOVE, NO_BELOW = 0.7, 0.25     # clearly true, clearly false; in between is never asked
VOWEL_START = frozenset("aeiou")


@lru_cache(maxsize=None)
def profile(thing: str) -> Dict[str, float]:
    return dict(concept_sensory_profile(CONCEPT_SPECS[thing]))


def is_clearly(thing: str, quality: str) -> bool:
    return profile(thing)[quality] >= YES_ABOVE


def is_clearly_not(thing: str, quality: str) -> bool:
    return profile(thing)[quality] <= NO_BELOW


def true_qualities(thing: str) -> List[str]:
    return [q for q in QUALITIES if is_clearly(thing, q)]


def false_qualities(thing: str) -> List[str]:
    return [q for q in QUALITIES if is_clearly_not(thing, q)]


def singles_out(thing: str, scene: Sequence[str]) -> List[str]:
    """Qualities that the thing clearly has and every other thing in the scene clearly lacks."""
    return [q for q in true_qualities(thing) if all(is_clearly_not(o, q) for o in scene if o != thing)]


_PLURALS = {"cactus": "cacti", "chili": "chilies", "strawberry": "strawberries"}
# Stuff rather than things: "some honey", never "two honeys"
MASS: Tuple[str, ...] = ("honey", "coffee", "bread", "chocolate", "ice", "water", "snow", "wood")
COUNTABLE: Tuple[str, ...] = tuple(t for t in THINGS if t not in MASS)


def article(word: str) -> str:
    """ "a", "an" or, for stuff, "some". """
    return "some" if word in MASS else "an" if word[0] in VOWEL_START else "a"


def plural(word: str) -> str:
    if word in MASS:
        raise ValueError(f"{word} has no plural")
    return _PLURALS.get(word) or word + ("es" if word.endswith(("s", "sh", "ch", "x")) else "s")


def scene_sentence(scene: Sequence[str]) -> str:
    """How a scene is introduced in every item: "i see an apple , a bell and a coin ." """
    named = [f"{article(t)} {t}" for t in scene]
    if len(named) == 1:
        return f"i see {named[0]} ."
    return "i see " + " , ".join(named[:-1]) + f" and {named[-1]} ."
