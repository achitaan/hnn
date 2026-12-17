"""
Embodied Multimodal Sensory World for Developmental Brain Training.

Provides 24 richly grounded real-world concepts + 6 held-out novel concepts (for zero-shot
generalization and online few-shot continual learning), each generating:
  - Procedurally rendered 24x24x3 RGB retinal imagery with realistic variations
    (position jitter, scale, rotation, lighting gradients, surface textures, specular highlights)
  - 8D Somatosensory Touch vector (temperature, hardness, roughness, moisture, weight,
    sharpness, stickiness, elasticity)
  - 10D Gustatory/Olfactory/Valence vector (sweet, sour, salty, bitter, umami, spicy,
    fruity/floral aroma, roasted/earthy aroma, fresh/mint aroma, edibility/valence)
  - 6D Auditory Sound vector (loudness, pitch, attack/crunch, harmonicity, decay/sustain,
    liquid/crackle)
  - Grounded Language labels: object noun + shared sensory attribute adjectives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


ATTRIBUTE_WORDS: Tuple[str, ...] = (
    # Visual attributes (8)
    "red", "yellow", "green", "blue", "brown", "white", "bright", "round",
    # Tactile attributes (9)
    "hot", "cold", "soft", "hard", "smooth", "rough", "sharp", "wet", "dry",
    # Taste / Smell / Valence attributes (8)
    "sweet", "sour", "salty", "bitter", "spicy", "savory", "edible", "hazard",
    # Auditory attributes (3)
    "loud", "quiet", "crunchy",
)


@dataclass(frozen=True)
class ConceptSpec:
    name: str
    category: str
    description: str
    # Touch: [temperature, hardness, roughness, moisture, weight, sharpness, stickiness, elasticity]
    touch: Tuple[float, float, float, float, float, float, float, float]
    # Taste: [sweet, sour, salty, bitter, umami, spicy, aroma_fruity, aroma_roasted, aroma_mint, edibility_valence]
    taste: Tuple[float, float, float, float, float, float, float, float, float, float]
    # Sound: [loudness, pitch, attack_crunch, harmonicity, decay_sustain, liquid_crackle]
    sound: Tuple[float, float, float, float, float, float]
    attributes: Tuple[str, ...]
    visual_style: str
    is_novel: bool = False


CONCEPT_SPECS: Dict[str, ConceptSpec] = {
    # ===================== 24 CORE DEVELOPMENTAL CONCEPTS =====================
    "apple": ConceptSpec(
        name="apple", category="food",
        description="Crisp red fruit with green leaf, cool smooth skin, sweet juicy crunch.",
        touch=(0.35, 0.72, 0.15, 0.65, 0.45, 0.08, 0.10, 0.22),
        taste=(0.82, 0.28, 0.02, 0.05, 0.05, 0.00, 0.80, 0.05, 0.10, 0.95),
        sound=(0.55, 0.58, 0.86, 0.18, 0.15, 0.25),
        attributes=("red", "round", "smooth", "sweet", "edible", "crunchy"),
        visual_style="apple",
    ),
    "lemon": ConceptSpec(
        name="lemon", category="food",
        description="Bright yellow oval citrus with dimpled peel, intensely sour juice.",
        touch=(0.38, 0.60, 0.52, 0.70, 0.40, 0.10, 0.15, 0.35),
        taste=(0.15, 0.96, 0.02, 0.22, 0.02, 0.05, 0.90, 0.02, 0.25, 0.72),
        sound=(0.22, 0.35, 0.18, 0.10, 0.15, 0.62),
        attributes=("yellow", "bright", "round", "wet", "sour", "edible", "quiet"),
        visual_style="lemon",
    ),
    "strawberry": ConceptSpec(
        name="strawberry", category="food",
        description="Soft red seeded berry with green leafy cap, very sweet and fragrant.",
        touch=(0.38, 0.22, 0.55, 0.76, 0.18, 0.05, 0.25, 0.65),
        taste=(0.92, 0.22, 0.02, 0.04, 0.05, 0.00, 0.94, 0.02, 0.08, 0.96),
        sound=(0.14, 0.30, 0.15, 0.10, 0.10, 0.45),
        attributes=("red", "soft", "wet", "sweet", "edible", "quiet"),
        visual_style="strawberry",
    ),
    "banana": ConceptSpec(
        name="banana", category="food",
        description="Curved yellow fruit with smooth peel, soft creamy sweet flesh.",
        touch=(0.48, 0.26, 0.18, 0.30, 0.38, 0.05, 0.18, 0.62),
        taste=(0.86, 0.05, 0.02, 0.04, 0.08, 0.00, 0.78, 0.05, 0.02, 0.94),
        sound=(0.12, 0.24, 0.08, 0.10, 0.12, 0.10),
        attributes=("yellow", "soft", "smooth", "sweet", "edible", "quiet"),
        visual_style="banana",
    ),
    "chili": ConceptSpec(
        name="chili", category="food",
        description="Slender bright red glossy pepper with intense spicy heat.",
        touch=(0.68, 0.55, 0.14, 0.25, 0.15, 0.35, 0.05, 0.25),
        taste=(0.12, 0.10, 0.04, 0.28, 0.15, 0.98, 0.25, 0.20, 0.05, 0.42),
        sound=(0.35, 0.62, 0.70, 0.12, 0.10, 0.08),
        attributes=("red", "smooth", "hot", "spicy", "crunchy"),
        visual_style="chili",
    ),
    "honey": ConceptSpec(
        name="honey", category="food",
        description="Glowing golden amber viscous liquid, ultra-sweet floral nectar.",
        touch=(0.56, 0.10, 0.08, 0.85, 0.55, 0.02, 0.98, 0.45),
        taste=(0.98, 0.04, 0.02, 0.02, 0.08, 0.00, 0.86, 0.12, 0.04, 0.96),
        sound=(0.08, 0.20, 0.05, 0.10, 0.20, 0.55),
        attributes=("yellow", "bright", "soft", "smooth", "wet", "sweet", "edible", "quiet"),
        visual_style="honey",
    ),
    "coffee": ConceptSpec(
        name="coffee", category="food",
        description="Steaming dark brown hot brew, deeply bitter roasted aroma.",
        touch=(0.90, 0.06, 0.06, 0.96, 0.50, 0.02, 0.06, 0.12),
        taste=(0.06, 0.18, 0.02, 0.92, 0.38, 0.05, 0.08, 0.96, 0.02, 0.76),
        sound=(0.32, 0.42, 0.12, 0.22, 0.55, 0.85),
        attributes=("brown", "hot", "smooth", "wet", "bitter", "edible"),
        visual_style="coffee",
    ),
    "bread": ConceptSpec(
        name="bread", category="food",
        description="Warm golden-brown spongy loaf with crusty top and savory roasted aroma.",
        touch=(0.70, 0.28, 0.55, 0.18, 0.36, 0.05, 0.06, 0.82),
        taste=(0.28, 0.06, 0.25, 0.06, 0.62, 0.00, 0.08, 0.88, 0.02, 0.92),
        sound=(0.28, 0.38, 0.48, 0.12, 0.18, 0.12),
        attributes=("brown", "hot", "soft", "rough", "dry", "savory", "edible"),
        visual_style="bread",
    ),
    "pretzel": ConceptSpec(
        name="pretzel", category="food",
        description="Brown twisted baked knot speckled with salt crystals, very salty dry crunch.",
        touch=(0.50, 0.78, 0.68, 0.06, 0.28, 0.18, 0.04, 0.08),
        taste=(0.12, 0.02, 0.95, 0.08, 0.58, 0.00, 0.04, 0.82, 0.02, 0.88),
        sound=(0.74, 0.70, 0.95, 0.14, 0.12, 0.05),
        attributes=("brown", "hard", "rough", "dry", "salty", "savory", "edible", "crunchy", "loud"),
        visual_style="pretzel",
    ),
    "mint": ConceptSpec(
        name="mint", category="food",
        description="Fresh bright green veined leaf, cooling crisp herbal aroma.",
        touch=(0.30, 0.20, 0.42, 0.45, 0.08, 0.08, 0.04, 0.45),
        taste=(0.24, 0.05, 0.02, 0.32, 0.05, 0.15, 0.35, 0.12, 0.98, 0.82),
        sound=(0.14, 0.52, 0.18, 0.12, 0.18, 0.10),
        attributes=("green", "cold", "soft", "bitter", "edible", "quiet"),
        visual_style="mint",
    ),
    "watermelon": ConceptSpec(
        name="watermelon", category="food",
        description="Green-striped rind with juicy pink-red flesh and dark seeds, cold and sweet.",
        touch=(0.22, 0.48, 0.22, 0.92, 0.82, 0.06, 0.24, 0.32),
        taste=(0.90, 0.08, 0.02, 0.02, 0.04, 0.00, 0.84, 0.02, 0.28, 0.96),
        sound=(0.56, 0.46, 0.78, 0.16, 0.18, 0.76),
        attributes=("red", "green", "cold", "wet", "sweet", "edible", "crunchy"),
        visual_style="watermelon",
    ),
    "chocolate": ConceptSpec(
        name="chocolate", category="food",
        description="Dark brown segmented square bar, firm snap with rich bitter-sweet cocoa.",
        touch=(0.42, 0.74, 0.16, 0.10, 0.42, 0.12, 0.20, 0.10),
        taste=(0.68, 0.05, 0.04, 0.76, 0.22, 0.00, 0.12, 0.92, 0.02, 0.92),
        sound=(0.58, 0.68, 0.88, 0.20, 0.10, 0.04),
        attributes=("brown", "hard", "smooth", "dry", "sweet", "bitter", "edible", "crunchy"),
        visual_style="chocolate",
    ),
    "ice": ConceptSpec(
        name="ice", category="nature",
        description="Translucent pale blue-white crystal cube, freezing cold, hard, slippery wet.",
        touch=(0.04, 0.92, 0.06, 0.78, 0.48, 0.22, 0.02, 0.04),
        taste=(0.02, 0.02, 0.02, 0.02, 0.02, 0.00, 0.02, 0.02, 0.35, 0.62),
        sound=(0.64, 0.84, 0.85, 0.56, 0.24, 0.38),
        attributes=("blue", "white", "bright", "cold", "hard", "smooth", "wet", "crunchy"),
        visual_style="ice",
    ),
    "fire": ConceptSpec(
        name="fire", category="nature",
        description="Flickering bright orange-red-yellow flame, searing hot, crackling hazard.",
        touch=(0.99, 0.04, 0.15, 0.02, 0.02, 0.75, 0.02, 0.05),
        taste=(0.00, 0.04, 0.02, 0.65, 0.02, 0.68, 0.02, 0.78, 0.02, 0.04),
        sound=(0.86, 0.48, 0.80, 0.12, 0.90, 0.92),
        attributes=("red", "yellow", "bright", "hot", "dry", "hazard", "loud"),
        visual_style="fire",
    ),
    "water": ConceptSpec(
        name="water", category="nature",
        description="Rippling clear blue liquid pool, cool, smooth, thoroughly wet and splashing.",
        touch=(0.24, 0.04, 0.04, 0.99, 0.46, 0.02, 0.02, 0.10),
        taste=(0.04, 0.02, 0.04, 0.02, 0.02, 0.00, 0.04, 0.02, 0.40, 0.85),
        sound=(0.48, 0.44, 0.22, 0.26, 0.72, 0.96),
        attributes=("blue", "cold", "soft", "smooth", "wet", "edible"),
        visual_style="water",
    ),
    "snow": ConceptSpec(
        name="snow", category="nature",
        description="Bright white fluffy powder mound with flakes, freezing cold and silent.",
        touch=(0.06, 0.14, 0.36, 0.56, 0.16, 0.04, 0.06, 0.70),
        taste=(0.02, 0.02, 0.02, 0.02, 0.02, 0.00, 0.02, 0.02, 0.48, 0.58),
        sound=(0.14, 0.32, 0.28, 0.08, 0.15, 0.12),
        attributes=("white", "bright", "cold", "soft", "wet", "quiet"),
        visual_style="snow",
    ),
    "rock": ConceptSpec(
        name="rock", category="nature",
        description="Heavy jagged gray stone, cool, ultra-hard, rough, dry, dull thud.",
        touch=(0.34, 0.98, 0.88, 0.04, 0.95, 0.46, 0.02, 0.02),
        taste=(0.00, 0.02, 0.08, 0.18, 0.04, 0.00, 0.02, 0.72, 0.02, 0.18),
        sound=(0.68, 0.16, 0.76, 0.12, 0.14, 0.04),
        attributes=("hard", "rough", "dry", "loud"),
        visual_style="rock",
    ),
    "cactus": ConceptSpec(
        name="cactus", category="nature",
        description="Tall ribbed green desert column bristling with sharp painful spines.",
        touch=(0.56, 0.62, 0.94, 0.18, 0.56, 0.98, 0.04, 0.14),
        taste=(0.05, 0.12, 0.04, 0.62, 0.04, 0.08, 0.10, 0.58, 0.12, 0.10),
        sound=(0.12, 0.36, 0.14, 0.08, 0.10, 0.04),
        attributes=("green", "rough", "sharp", "dry", "hazard", "quiet"),
        visual_style="cactus",
    ),
    "wood": ConceptSpec(
        name="wood", category="nature",
        description="Warm brown grained timber log, hard, rough fibrous grain, hollow knock.",
        touch=(0.50, 0.88, 0.76, 0.08, 0.78, 0.22, 0.04, 0.06),
        taste=(0.02, 0.02, 0.02, 0.34, 0.04, 0.00, 0.04, 0.86, 0.06, 0.16),
        sound=(0.58, 0.28, 0.72, 0.34, 0.22, 0.04),
        attributes=("brown", "hard", "rough", "dry"),
        visual_style="wood",
    ),
    "flower": ConceptSpec(
        name="flower", category="nature",
        description="Delicate pink-red blossom with yellow core, silky soft petals and floral scent.",
        touch=(0.48, 0.10, 0.14, 0.26, 0.06, 0.02, 0.04, 0.55),
        taste=(0.18, 0.04, 0.02, 0.36, 0.02, 0.00, 0.96, 0.06, 0.24, 0.48),
        sound=(0.06, 0.42, 0.05, 0.12, 0.10, 0.04),
        attributes=("red", "yellow", "round", "soft", "smooth", "quiet"),
        visual_style="flower",
    ),
    "pillow": ConceptSpec(
        name="pillow", category="object",
        description="Plump soft white cushion, warm, plush, light, dry, completely silent.",
        touch=(0.64, 0.06, 0.22, 0.04, 0.22, 0.02, 0.02, 0.96),
        taste=(0.00, 0.00, 0.00, 0.06, 0.00, 0.00, 0.10, 0.08, 0.14, 0.22),
        sound=(0.04, 0.14, 0.04, 0.08, 0.08, 0.02),
        attributes=("white", "soft", "smooth", "dry", "quiet"),
        visual_style="pillow",
    ),
    "bell": ConceptSpec(
        name="bell", category="object",
        description="Polished bright golden brass bell, cool, hard metallic, loud pure harmonic ring.",
        touch=(0.34, 0.95, 0.08, 0.04, 0.68, 0.14, 0.02, 0.04),
        taste=(0.00, 0.02, 0.08, 0.28, 0.02, 0.00, 0.02, 0.12, 0.02, 0.16),
        sound=(0.96, 0.92, 0.66, 0.98, 0.95, 0.04),
        attributes=("yellow", "bright", "hard", "smooth", "dry", "loud"),
        visual_style="bell",
    ),
    "coin": ConceptSpec(
        name="coin", category="object",
        description="Small round gleaming silver-white metallic disc, cool, hard, bright clink.",
        touch=(0.32, 0.94, 0.24, 0.04, 0.34, 0.16, 0.02, 0.02),
        taste=(0.00, 0.02, 0.14, 0.36, 0.02, 0.00, 0.02, 0.10, 0.02, 0.14),
        sound=(0.68, 0.90, 0.84, 0.78, 0.42, 0.04),
        attributes=("white", "bright", "round", "hard", "smooth", "dry", "loud"),
        visual_style="coin",
    ),
    "sponge": ConceptSpec(
        name="sponge", category="object",
        description="Bright yellow porous cushion, ultra-soft squishy, rough texture, damp and quiet.",
        touch=(0.44, 0.12, 0.82, 0.74, 0.14, 0.04, 0.08, 0.94),
        taste=(0.02, 0.04, 0.06, 0.34, 0.02, 0.00, 0.06, 0.10, 0.18, 0.14),
        sound=(0.18, 0.26, 0.12, 0.08, 0.22, 0.72),
        attributes=("yellow", "soft", "rough", "wet", "quiet"),
        visual_style="sponge",
    ),

    # ============== 6 HELD-OUT NOVEL CONCEPTS (ZERO-SHOT & FEW-SHOT) ==============
    "orange": ConceptSpec(
        name="orange", category="food",
        description="Round bright orange citrus fruit with dimpled skin, sweet-tart juicy segments.",
        touch=(0.38, 0.56, 0.50, 0.74, 0.46, 0.06, 0.18, 0.36),
        taste=(0.76, 0.54, 0.02, 0.10, 0.04, 0.00, 0.92, 0.04, 0.18, 0.94),
        sound=(0.24, 0.36, 0.22, 0.12, 0.14, 0.60),
        attributes=("red", "yellow", "round", "wet", "sweet", "sour", "edible", "quiet"),
        visual_style="orange",
        is_novel=True,
    ),
    "peach": ConceptSpec(
        name="peach", category="food",
        description="Soft fuzzy pink-orange round fruit, sweet fragrant juicy flesh.",
        touch=(0.46, 0.30, 0.34, 0.74, 0.42, 0.04, 0.18, 0.58),
        taste=(0.88, 0.18, 0.02, 0.04, 0.04, 0.00, 0.92, 0.04, 0.06, 0.96),
        sound=(0.16, 0.32, 0.18, 0.10, 0.12, 0.46),
        attributes=("red", "yellow", "round", "soft", "wet", "sweet", "edible", "quiet"),
        visual_style="peach",
        is_novel=True,
    ),
    "glass": ConceptSpec(
        name="glass", category="object",
        description="Clear pale cyan sharp angular shard, cool, ultra-hard, glass-smooth hazard.",
        touch=(0.28, 0.96, 0.04, 0.04, 0.44, 0.95, 0.02, 0.02),
        taste=(0.00, 0.00, 0.02, 0.08, 0.00, 0.00, 0.02, 0.04, 0.06, 0.06),
        sound=(0.78, 0.94, 0.92, 0.84, 0.56, 0.04),
        attributes=("blue", "white", "bright", "cold", "hard", "smooth", "sharp", "dry", "hazard", "loud"),
        visual_style="glass",
        is_novel=True,
    ),
    "feather": ConceptSpec(
        name="feather", category="nature",
        description="Delicate pale white-blue plume, ultra-light, silky soft, dry and silent.",
        touch=(0.52, 0.05, 0.16, 0.04, 0.02, 0.04, 0.02, 0.74),
        taste=(0.00, 0.00, 0.00, 0.08, 0.00, 0.00, 0.04, 0.08, 0.06, 0.20),
        sound=(0.02, 0.22, 0.02, 0.08, 0.06, 0.02),
        attributes=("white", "soft", "smooth", "dry", "quiet"),
        visual_style="feather",
        is_novel=True,
    ),
    "soup": ConceptSpec(
        name="soup", category="food",
        description="Steaming hot rich orange-brown savory broth, wet, salty umami warmth.",
        touch=(0.88, 0.06, 0.06, 0.96, 0.56, 0.02, 0.10, 0.14),
        taste=(0.14, 0.12, 0.76, 0.08, 0.92, 0.20, 0.12, 0.78, 0.06, 0.92),
        sound=(0.30, 0.38, 0.12, 0.18, 0.54, 0.86),
        attributes=("red", "brown", "hot", "smooth", "wet", "salty", "savory", "edible"),
        visual_style="soup",
        is_novel=True,
    ),
    "ember": ConceptSpec(
        name="ember", category="nature",
        description="Glowing dark red-orange rough coal, burning hot, hard, dry crackling hazard.",
        touch=(0.96, 0.86, 0.86, 0.02, 0.62, 0.55, 0.02, 0.02),
        taste=(0.00, 0.02, 0.02, 0.74, 0.02, 0.42, 0.02, 0.90, 0.02, 0.04),
        sound=(0.52, 0.54, 0.78, 0.10, 0.66, 0.78),
        attributes=("red", "hot", "hard", "rough", "dry", "hazard"),
        visual_style="ember",
        is_novel=True,
    ),
}

CORE_CONCEPTS: Tuple[str, ...] = tuple(k for k, v in CONCEPT_SPECS.items() if not v.is_novel)
NOVEL_CONCEPTS: Tuple[str, ...] = tuple(k for k, v in CONCEPT_SPECS.items() if v.is_novel)
ALL_CONCEPTS: Tuple[str, ...] = CORE_CONCEPTS + NOVEL_CONCEPTS


@dataclass
class SensorySample:
    """Single embodied multimodal observation drawn from the world."""
    concept: str
    image: np.ndarray        # (24, 24, 3) float32 RGB in [0, 1]
    touch: np.ndarray        # (8,) float32 in [0, 1]
    taste: np.ndarray        # (10,) float32 in [0, 1]
    sound: np.ndarray        # (6,) float32 in [0, 1]
    words: Tuple[str, ...]   # (concept_name, *attributes)


def _render_retinal_image(style: str, rng: Optional[np.random.Generator] = None, variation: float = 1.0) -> np.ndarray:
    """
    Procedurally render a realistic, shaded 24x24x3 RGB retinal image of an embodied object.
    Includes natural translation, scale, lighting, color shade, and texture variation.
    """
    H, W = 24, 24
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    if rng is not None and variation > 0.0:
        dx = float(rng.uniform(-1.5, 1.5) * variation)
        dy = float(rng.uniform(-1.5, 1.5) * variation)
        scale = float(rng.uniform(0.90, 1.10) ** variation)
        angle = float(rng.uniform(-0.18, 0.18) * variation)
        color_shift = rng.uniform(-0.05, 0.05, size=3).astype(np.float32) * variation
        bg_val = float(rng.uniform(0.05, 0.11))
    else:
        dx, dy, scale, angle = 0.0, 0.0, 1.0, 0.0
        color_shift = np.zeros(3, dtype=np.float32)
        bg_val = 0.07

    cx = 11.5 + dx
    cy = 11.5 + dy
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    xr = ((xx - cx) * ca - (yy - cy) * sa) / scale
    yr = ((xx - cx) * sa + (yy - cy) * ca) / scale

    # Subtle ambient dark neutral background (retinal fixation context)
    img = np.full((H, W, 3), bg_val, dtype=np.float32)
    img[:, :, 2] += 0.015  # cool neutral slate tone

    # 3D directional shading helper (top-left light source)
    def shade_sphere(x: np.ndarray, y: np.ndarray, rx: float, ry: float) -> np.ndarray:
        nx = np.clip(x / max(rx, 1e-3), -1.0, 1.0)
        ny = np.clip(y / max(ry, 1e-3), -1.0, 1.0)
        nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
        light = 0.45 + 0.55 * np.clip(-0.42 * nx - 0.52 * ny + 0.74 * nz, 0.0, 1.0)
        spec = np.power(np.clip(-0.35 * nx - 0.45 * ny + 0.82 * nz, 0.0, 1.0), 10.0) * 0.42
        return light, spec

    def paint(mask: np.ndarray, color: Sequence[float], light: Optional[np.ndarray] = None, spec: Optional[np.ndarray] = None) -> None:
        c = np.clip(np.asarray(color, dtype=np.float32) + color_shift, 0.0, 1.0)
        for ch in range(3):
            val = c[ch] if light is None else c[ch] * light
            if spec is not None:
                val = val + spec
            img[:, :, ch] = np.where(mask, np.clip(val, 0.0, 1.0), img[:, :, ch])

    if style == "apple":
        # Classic plump round red apple with top indent + brown stem + green leaf
        r2 = (xr / 7.2) ** 2 + ((yr - 0.8) / 6.8) ** 2
        indent = (np.abs(xr) < 2.2) & (yr < -4.2)
        body = (r2 <= 1.0) & (~indent)
        light, spec = shade_sphere(xr, yr - 0.8, 7.2, 6.8)
        paint(body, (0.90, 0.14, 0.14), light, spec)
        stem = (np.abs(xr - 0.2) < 0.9) & (yr >= -8.8) & (yr <= -4.5)
        paint(stem, (0.45, 0.28, 0.12))
        leaf = (((xr - 3.2) / 3.0) ** 2 + ((yr + 6.8) / 1.7) ** 2) <= 1.0
        paint(leaf, (0.18, 0.78, 0.22))

    elif style == "lemon":
        # Bright yellow horizontal oval with tapered tips and subtle dimpled peel
        r2 = (xr / 8.2) ** 2 + (yr / 5.4) ** 2
        tip_l = (((xr + 7.8) / 2.0) ** 2 + (yr / 2.2) ** 2) <= 1.0
        tip_r = (((xr - 7.8) / 2.0) ** 2 + (yr / 2.2) ** 2) <= 1.0
        body = (r2 <= 1.0) | tip_l | tip_r
        light, spec = shade_sphere(xr, yr, 8.4, 5.5)
        dimples = 0.07 * np.sin(xr * 2.1) * np.cos(yr * 2.1)
        paint(body, (0.98, 0.90, 0.12), light + dimples, spec * 0.6)

    elif style == "strawberry":
        # Heart/cone red berry tapering downward + yellow seeds + green leafy crown
        width_at_y = np.clip(6.6 - 0.48 * (yr + 4.0), 0.2, 7.2)
        body = (yr >= -4.8) & (yr <= 8.2) & (np.abs(xr) <= width_at_y * np.sqrt(np.maximum(0.0, 1.0 - ((yr - 1.5) / 7.2) ** 2 + 0.32)))
        light, spec = shade_sphere(xr, yr - 1.0, 6.8, 7.5)
        paint(body, (0.92, 0.12, 0.20), light, spec * 0.4)
        seeds = body & (np.sin(xr * 2.3) > 0.62) & (np.cos(yr * 2.3) > 0.55)
        paint(seeds, (0.96, 0.85, 0.35))
        cap = (yr >= -7.8) & (yr <= -3.5) & (np.abs(xr) <= 5.4 - 0.6 * np.abs(yr + 5.2))
        paint(cap, (0.16, 0.76, 0.24))

    elif style == "banana":
        # Curved yellow crescent arc
        arc_y = 0.11 * (xr ** 2) - 2.6
        dist = np.abs(yr - arc_y)
        thick = 2.6 * np.clip(1.0 - (xr / 9.4) ** 2, 0.0, 1.0) + 0.5
        body = (np.abs(xr) <= 8.6) & (dist <= thick)
        light = 0.62 + 0.38 * np.clip(1.0 - (yr - arc_y) / 3.0, 0.0, 1.0)
        paint(body, (0.97, 0.86, 0.16), light)
        tips = body & (np.abs(xr) > 7.4)
        paint(tips, (0.42, 0.30, 0.12))

    elif style == "chili":
        # Slender curved bright red pepper with green stem on top-left
        curve_x = -0.07 * ((yr + 2.0) ** 2) + 2.2
        half_w = np.clip(2.4 * (1.0 - (yr + 6.5) / 16.0), 0.3, 2.6)
        body = (yr >= -6.0) & (yr <= 8.5) & (np.abs(xr - curve_x) <= half_w)
        light = 0.55 + 0.45 * np.clip(1.0 - np.abs(xr - curve_x) / np.maximum(half_w, 0.5), 0.0, 1.0)
        spec = np.where(np.abs(xr - (curve_x - 0.5)) < 0.7, 0.28, 0.0)
        paint(body, (0.95, 0.10, 0.08), light, spec)
        stem = (yr >= -9.0) & (yr <= -5.5) & (np.abs(xr - 1.2) <= 1.4)
        paint(stem, (0.18, 0.72, 0.20))

    elif style == "honey":
        # Glowing golden-amber honey droplet / pool with bright amber highlight
        drop_w = 6.2 * np.clip((yr + 8.0) / 13.5, 0.0, 1.1) * np.sqrt(np.maximum(0.0, 1.0 - ((yr - 2.0) / 7.5) ** 2))
        body = (yr >= -7.8) & (yr <= 8.5) & (np.abs(xr) <= np.maximum(drop_w, 0.0))
        pool = (((xr) / 8.5) ** 2 + ((yr - 6.0) / 2.6) ** 2) <= 1.0
        mask = body | pool
        light, spec = shade_sphere(xr, yr - 2.0, 7.2, 7.5)
        paint(mask, (0.96, 0.68, 0.08), light, spec * 1.1)

    elif style == "coffee":
        # Dark brown steaming cup with white/gray swirling steam ribbons above
        cup = (np.abs(xr) <= 6.2) & (yr >= -1.0) & (yr <= 8.2)
        rim = (((xr) / 6.2) ** 2 + ((yr + 1.0) / 2.0) ** 2) <= 1.0
        handle = ((((xr - 6.6) / 2.6) ** 2 + ((yr - 3.5) / 3.0) ** 2) <= 1.0) & (
            (((xr - 6.4) / 1.3) ** 2 + ((yr - 3.5) / 1.6) ** 2) >= 1.0
        )
        paint(cup | handle, (0.46, 0.30, 0.18), 0.68 + 0.32 * np.clip(-xr / 7.0 + 0.5, 0.0, 1.0))
        paint(rim, (0.24, 0.13, 0.06))
        steam = (yr < -2.2) & (yr > -9.5) & (
            (np.abs(xr + 2.2 - 1.0 * np.sin(yr * 0.8)) < 0.85) | (np.abs(xr - 2.0 - 1.0 * np.sin(yr * 0.8 + 1.2)) < 0.85)
        )
        paint(steam, (0.78, 0.78, 0.82))

    elif style == "bread":
        # Warm golden-brown domed bakery loaf with score marks
        dome = (((xr) / 8.6) ** 2 + ((yr - 1.5) / 6.4) ** 2) <= 1.0
        base = (np.abs(xr) <= 8.0) & (yr >= 1.5) & (yr <= 6.6)
        body = (dome & (yr <= 6.6)) | base
        light, _ = shade_sphere(xr, yr - 1.5, 8.6, 6.4)
        crust_grad = np.clip(0.85 + 0.25 * (yr / 6.5), 0.7, 1.1)
        paint(body, (0.82, 0.55, 0.24), light * crust_grad)
        slashes = body & (yr < 1.5) & (np.abs((xr + yr * 0.8) % 4.5 - 2.2) < 0.45)
        paint(slashes, (0.94, 0.78, 0.46))

    elif style == "pretzel":
        # Twisted brown knot ring with white salt crystal specks
        r_outer = np.sqrt((xr / 8.0) ** 2 + (yr / 6.8) ** 2)
        ring = (r_outer >= 0.65) & (r_outer <= 1.0)
        diag1 = (np.abs(yr - 0.72 * xr + 1.0) <= 1.45) & (r_outer <= 0.96)
        diag2 = (np.abs(yr + 0.72 * xr + 1.0) <= 1.45) & (r_outer <= 0.96)
        body = ring | diag1 | diag2
        paint(body, (0.64, 0.36, 0.14), 0.72 + 0.28 * np.clip(-yr / 7.0 + 0.4, 0.0, 1.0))
        salt = body & (np.sin(xr * 3.1) > 0.72) & (np.cos(yr * 3.1) > 0.65)
        paint(salt, (0.95, 0.95, 0.96))

    elif style == "mint":
        # Bright vibrant green pointed leaf with serrated edge and lighter central veins
        w_leaf = 6.2 * np.sin(np.clip((yr + 8.5) / 17.0, 0.0, 1.0) * np.pi)
        serrate = 0.65 * np.sin(yr * 2.4)
        body = (yr >= -8.5) & (yr <= 8.5) & (np.abs(xr) <= np.maximum(0.0, w_leaf + serrate))
        paint(body, (0.14, 0.78, 0.28), 0.70 + 0.30 * np.clip(-xr / 6.0 + 0.5, 0.0, 1.0))
        veins = body & ((np.abs(xr) < 0.75) | (np.abs(np.abs(xr) * 0.85 - (yr + 6.0) % 4.0) < 0.45))
        paint(veins, (0.46, 0.94, 0.52))

    elif style == "watermelon":
        # Semicircular wedge: bright green striped rind at bottom, pink-red flesh, dark seeds
        r = np.sqrt(xr ** 2 + (yr + 3.0) ** 2)
        wedge = (yr >= -3.0) & (r <= 9.6)
        rind = wedge & (r >= 7.6)
        white_rim = wedge & (r >= 6.8) & (r < 7.6)
        flesh = wedge & (r < 6.8)
        paint(rind, (0.12, 0.64, 0.18))
        paint(white_rim, (0.86, 0.94, 0.82))
        paint(flesh, (0.96, 0.24, 0.34), 0.85 + 0.15 * np.clip(-yr / 8.0 + 0.4, 0.0, 1.0))
        seeds = flesh & (r > 2.2) & (r < 5.6) & (np.sin(xr * 2.0) > 0.66) & (np.cos(yr * 2.1) > 0.62)
        paint(seeds, (0.12, 0.08, 0.08))

    elif style == "chocolate":
        # Dark brown rectangular bar divided into glossy 3x2 grid squares
        bar = (np.abs(xr) <= 7.2) & (np.abs(yr) <= 6.2)
        grooves = bar & ((np.abs(xr - 2.4) < 0.55) | (np.abs(xr + 2.4) < 0.55) | (np.abs(yr) < 0.55))
        paint(bar, (0.36, 0.18, 0.10), 0.74 + 0.26 * np.clip(-xr / 8.0 - yr / 8.0 + 0.5, 0.0, 1.0))
        paint(grooves, (0.18, 0.08, 0.04))
        bevel = bar & (~grooves) & ((np.abs(xr - 2.9) < 0.5) | (np.abs(yr + 0.7) < 0.5))
        paint(bevel, (0.50, 0.28, 0.16))

    elif style == "ice":
        # Translucent cyan-blue glossy cube with crisp diagonal crystal reflections
        cube = (np.abs(xr) <= 6.6) & (np.abs(yr) <= 6.6)
        grad = 0.72 + 0.28 * np.clip((-xr - yr) / 12.0 + 0.5, 0.0, 1.0)
        paint(cube, (0.56, 0.88, 0.98), grad)
        facet = cube & (np.abs(xr + yr + 2.5) < 1.35)
        paint(facet, (0.90, 0.98, 1.00))
        border = cube & ((np.abs(xr) > 5.7) | (np.abs(yr) > 5.7))
        paint(border, (0.34, 0.72, 0.92))

    elif style == "fire":
        # Multi-layered flickering flame: red outer, bright orange mid, luminous yellow core
        w_out = 7.4 * np.sin(np.clip((yr + 8.5) / 16.5, 0.0, 1.0) * np.pi) + 1.1 * np.sin(yr * 1.4)
        outer = (yr >= -8.5) & (yr <= 8.0) & (np.abs(xr - 0.8 * np.sin(yr * 0.6)) <= np.maximum(0.0, w_out))
        mid = (yr >= -5.0) & (yr <= 7.5) & (np.abs(xr - 0.5 * np.sin(yr * 0.8)) <= np.maximum(0.0, 0.68 * w_out))
        core = (yr >= -1.0) & (yr <= 7.0) & (np.abs(xr) <= np.maximum(0.0, 0.38 * w_out))
        paint(outer, (0.94, 0.16, 0.04))
        paint(mid, (0.99, 0.52, 0.06))
        paint(core, (1.00, 0.94, 0.34))

    elif style == "water":
        # Deep blue rippling horizontal waves with bright turquoise/white crests
        wave_top = -3.8 + 1.4 * np.sin(xr * 0.75)
        body = (yr >= wave_top) & (yr <= 9.2) & (np.abs(xr) <= 10.2)
        depth = 0.65 + 0.35 * np.clip((5.0 - yr) / 10.0, 0.0, 1.0)
        paint(body, (0.10, 0.48, 0.94), depth)
        crests = body & (
            (np.abs(yr - wave_top) < 1.1)
            | (np.abs(yr - (1.8 + 1.2 * np.sin(xr * 0.75 + 1.6))) < 0.95)
        )
        paint(crests, (0.76, 0.94, 1.00))

    elif style == "snow":
        # Fluffy bright white snow mound + falling white snowflake dots in upper sky
        mound = (yr >= 0.5 + 0.06 * (xr ** 2)) & (yr <= 9.5) & (np.abs(xr) <= 10.5)
        paint(mound, (0.94, 0.97, 1.00), 0.84 + 0.16 * np.clip(-yr / 8.0 + 0.6, 0.0, 1.0))
        flakes = (yr < 0.5) & (np.sin(xr * 1.9 + 0.4) > 0.74) & (np.cos(yr * 1.9) > 0.68)
        paint(flakes, (0.96, 0.98, 1.00))

    elif style == "rock":
        # Angular faceted gray boulder with rugged surface texture
        ang = np.arctan2(yr, xr)
        poly_r = 7.4 + 1.2 * np.cos(3 * ang + 0.4) + 0.8 * np.sin(5 * ang)
        r = np.sqrt(xr ** 2 + (yr * 1.15) ** 2)
        body = r <= poly_r
        light, _ = shade_sphere(xr, yr, 8.2, 7.2)
        grain = 0.10 * np.sin(xr * 2.5 + yr * 1.8)
        paint(body, (0.50, 0.52, 0.54), light + grain)

    elif style == "cactus":
        # Tall vertical green ribbed column + side arms + bright pale sharp spines
        trunk = (np.abs(xr) <= 3.1) & (yr >= -8.8) & (yr <= 8.8)
        arm_l = ((xr >= -7.2) & (xr <= -2.5) & (yr >= -1.8) & (yr <= 1.2)) | (
            (xr >= -7.2) & (xr <= -4.6) & (yr >= -5.2) & (yr <= 1.2)
        )
        arm_r = ((xr >= 2.5) & (xr <= 7.2) & (yr >= -3.8) & (yr <= -0.8)) | (
            (xr >= 4.6) & (xr <= 7.2) & (yr >= -6.8) & (yr <= -0.8)
        )
        body = trunk | arm_l | arm_r
        ribs = 0.78 + 0.22 * np.cos(xr * 2.4)
        paint(body, (0.16, 0.62, 0.22), ribs)
        spines = (
            ((np.abs(np.abs(xr) - 3.6) < 0.7) & (yr >= -8.0) & (yr <= 8.0) & (np.sin(yr * 2.3) > 0.55))
            | (body & (np.sin(xr * 2.9) > 0.78) & (np.cos(yr * 2.5) > 0.70))
        )
        paint(spines, (0.94, 0.92, 0.76))

    elif style == "wood":
        # Horizontal rich brown timber log/plank with dark grain lines and end-ring
        plank = (np.abs(xr) <= 9.2) & (np.abs(yr) <= 4.4)
        grain = 0.72 + 0.28 * np.sin(yr * 2.2 + 0.4 * np.sin(xr * 0.5))
        paint(plank, (0.56, 0.34, 0.16), grain)
        end_cap = (((xr - 8.2) / 1.8) ** 2 + (yr / 4.4) ** 2) <= 1.0
        paint(end_cap, (0.76, 0.56, 0.32))

    elif style == "flower":
        # 6-petal pink/magenta blossom around a bright golden-yellow center
        ang = np.arctan2(yr, xr)
        r = np.sqrt(xr ** 2 + yr ** 2)
        petal_r = 5.4 + 3.4 * np.abs(np.cos(3.0 * ang))
        petals = r <= petal_r
        center = r <= 2.8
        paint(petals, (0.95, 0.28, 0.56), 0.76 + 0.24 * np.clip(r / 8.5, 0.0, 1.0))
        paint(center, (0.98, 0.86, 0.14))

    elif style == "pillow":
        # Soft plump rounded white-cream rectangle with puffed shading
        rx, ry = 8.4, 5.8
        super_el = (np.abs(xr) / rx) ** 3.2 + (np.abs(yr) / ry) ** 3.2
        body = super_el <= 1.0
        light, _ = shade_sphere(xr, yr, rx, ry)
        paint(body, (0.95, 0.94, 0.90), 0.72 + 0.28 * light)

    elif style == "bell":
        # Classic golden metallic dome widening toward flared bottom rim + clapper
        bell_w = np.where(yr < 2.0, 5.4 * np.sqrt(np.maximum(0.0, 1.0 - ((yr - 2.0) / 8.5) ** 2)), 5.4 + 0.85 * (yr - 2.0))
        dome = (yr >= -6.5) & (yr <= 5.4) & (np.abs(xr) <= bell_w)
        clapper = (xr ** 2 + (yr - 6.6) ** 2) <= 2.0 ** 2
        knob = (xr ** 2 + (yr + 7.2) ** 2) <= 1.6 ** 2
        light = 0.55 + 0.45 * np.cos(np.clip((xr + 1.5) / 5.5, -1.5, 1.5))
        spec = np.where(np.abs(xr + 2.2) < 1.1, 0.35, 0.0)
        paint(dome | knob | clapper, (0.96, 0.78, 0.16), light, spec)

    elif style == "coin":
        # Gleaming circular silver-white disc with inner stamped ring
        r = np.sqrt(xr ** 2 + yr ** 2)
        disc = r <= 6.2
        ring = (r >= 4.4) & (r <= 5.2)
        light = 0.65 + 0.35 * np.clip((-xr - yr) / 8.0 + 0.4, 0.0, 1.0)
        spec = np.where(np.abs(xr + yr + 2.5) < 1.0, 0.32, 0.0)
        paint(disc, (0.82, 0.85, 0.90), light, spec)
        paint(ring, (0.64, 0.68, 0.74))

    elif style == "sponge":
        # Bright yellow porous rectangular block dotted with dark-gold pores
        block = (np.abs(xr) <= 7.6) & (np.abs(yr) <= 5.6)
        paint(block, (0.96, 0.84, 0.16), 0.80 + 0.20 * np.clip(-yr / 6.0 + 0.4, 0.0, 1.0))
        pores = block & (np.sin(xr * 1.9 + 0.3) > 0.58) & (np.cos(yr * 2.0) > 0.54)
        paint(pores, (0.62, 0.48, 0.06))

    # ============== HELD-OUT NOVEL VISUAL STYLES ==============
    elif style == "orange":
        r2 = (xr / 7.2) ** 2 + (yr / 7.2) ** 2
        body = r2 <= 1.0
        light, spec = shade_sphere(xr, yr, 7.2, 7.2)
        dimples = 0.07 * np.sin(xr * 2.2) * np.cos(yr * 2.2)
        paint(body, (0.98, 0.52, 0.06), light + dimples, spec * 0.5)
        navel = (xr ** 2 + (yr + 6.5) ** 2) <= 1.2 ** 2
        paint(navel, (0.20, 0.68, 0.20))

    elif style == "peach":
        r2 = (xr / 7.0) ** 2 + (yr / 6.8) ** 2
        body = r2 <= 1.0
        light, _ = shade_sphere(xr, yr, 7.0, 6.8)
        blush = np.clip((xr + 3.0) / 10.0, 0.0, 1.0)
        c_r = 0.96
        c_g = 0.44 + 0.28 * (1.0 - blush)
        c_b = 0.26 + 0.18 * blush
        for ch, val in enumerate((c_r, c_g, c_b)):
            img[:, :, ch] = np.where(body, np.clip(val * light, 0.0, 1.0), img[:, :, ch])
        leaf = (((xr - 2.6) / 2.6) ** 2 + ((yr + 6.8) / 1.5) ** 2) <= 1.0
        paint(leaf, (0.18, 0.72, 0.24))

    elif style == "glass":
        # Sharp triangular translucent cyan-white glass shard
        shard = (yr >= -8.5) & (yr <= 7.5) & (xr >= -0.45 * (yr + 8.5)) & (xr <= 0.52 * (yr + 8.5) - 0.8)
        paint(shard, (0.72, 0.92, 0.98), 0.74 + 0.26 * np.clip(-xr / 6.0 + 0.5, 0.0, 1.0))
        glint = shard & (np.abs(xr - 0.1 * yr) < 1.0)
        paint(glint, (0.96, 0.99, 1.00))

    elif style == "feather":
        # Delicate tapered white-silver plume curving gently
        cx_f = 0.05 * (yr ** 2) - 1.2
        w_f = 3.2 * np.sin(np.clip((yr + 8.5) / 17.0, 0.0, 1.0) * np.pi)
        plume = (yr >= -8.5) & (yr <= 8.5) & (np.abs(xr - cx_f) <= w_f)
        paint(plume, (0.90, 0.94, 0.98), 0.78 + 0.22 * np.cos(yr * 1.4))
        quill = (yr >= -8.5) & (yr <= 9.2) & (np.abs(xr - cx_f) <= 0.55)
        paint(quill, (0.74, 0.78, 0.84))

    elif style == "soup":
        # Steaming warm orange-red soup bowl
        bowl = (yr >= 0.0) & (yr <= 8.0) & (((xr / 8.2) ** 2 + ((yr) / 7.8) ** 2) <= 1.0)
        broth = (((xr / 7.6) ** 2 + ((yr) / 2.4) ** 2) <= 1.0)
        paint(bowl, (0.82, 0.80, 0.78), 0.70 + 0.30 * np.clip(-xr / 8.0 + 0.4, 0.0, 1.0))
        paint(broth, (0.90, 0.36, 0.10))
        steam = (yr < -2.6) & (yr > -9.2) & (np.abs(xr - 1.2 * np.sin(yr * 0.9)) < 1.0)
        paint(steam, (0.84, 0.84, 0.88))

    elif style == "ember":
        # Jagged dark charcoal glowing red-orange inside
        ang = np.arctan2(yr, xr)
        r = np.sqrt(xr ** 2 + (yr * 1.15) ** 2)
        body = r <= (6.8 + 1.1 * np.sin(4 * ang + 0.6))
        glow = body & (r < 4.4)
        paint(body, (0.28, 0.14, 0.12))
        paint(glow, (0.98, 0.34, 0.06), 0.75 + 0.25 * np.sin(xr * 1.8 + yr * 1.8))

    else:
        r2 = (xr / 6.5) ** 2 + (yr / 6.5) ** 2
        paint(r2 <= 1.0, (0.7, 0.7, 0.7))

    # Mild sensor/photon noise
    if rng is not None and variation > 0.0:
        img = img + rng.normal(0.0, 0.018 * variation, size=img.shape).astype(np.float32)

    return np.clip(img, 0.0, 1.0)


class EmbodiedWorld:
    """Generator of stochastic embodied multimodal experiences across all 24 core + 6 novel concepts."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.core_concepts = list(CORE_CONCEPTS)
        self.novel_concepts = list(NOVEL_CONCEPTS)
        self.all_concepts = list(CONCEPT_SPECS.keys())
        self.attribute_words = list(ATTRIBUTE_WORDS)

    def sample(
        self,
        concept: str,
        *,
        variation: float = 1.0,
        sensory_noise: float = 0.035,
        rng: Optional[np.random.Generator] = None,
    ) -> SensorySample:
        """Draw a single noisy embodied experience of a concept."""
        r = rng if rng is not None else self.rng
        spec = CONCEPT_SPECS[concept]
        img = _render_retinal_image(spec.visual_style, rng=r if variation > 0 else None, variation=variation)

        def noisy(vec: Tuple[float, ...]) -> np.ndarray:
            arr = np.asarray(vec, dtype=np.float32)
            if sensory_noise > 0.0 and variation > 0.0:
                arr = arr + r.normal(0.0, sensory_noise * variation, size=arr.shape).astype(np.float32)
            return np.clip(arr, 0.0, 1.0)

        return SensorySample(
            concept=concept,
            image=img,
            touch=noisy(spec.touch),
            taste=noisy(spec.taste),
            sound=noisy(spec.sound),
            words=(spec.name, *spec.attributes),
        )

    def canonical(self, concept: str) -> SensorySample:
        """Return the noiseless canonical prototype of a concept."""
        return self.sample(concept, variation=0.0, sensory_noise=0.0)

    def build_dataset(
        self,
        concepts: Sequence[str],
        samples_per_concept: int = 20,
        seed: int = 100,
        variation: float = 1.0,
        sensory_noise: float = 0.035,
    ) -> List[SensorySample]:
        """Generate a reproducible shuffled multimodal dataset for training or evaluation."""
        r = np.random.default_rng(seed)
        out: List[SensorySample] = []
        for c in concepts:
            for _ in range(samples_per_concept):
                out.append(self.sample(c, variation=variation, sensory_noise=sensory_noise, rng=r))
        r.shuffle(out)
        return out
