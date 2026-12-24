"""
Embodied Multi-Step Sequence Reasoning, Coreference & Grounded Generation Dataset.

Generates structured multimodal scenes and natural-language prompts that require:
  1. Multi-object working memory (2-object and 3-object scenes in temporal order)
  2. Grounded sensory simulation (resolving implicit sensory coreference such as
     "I see a red apple next to hot coffee. I bite the cold one." where "cold"
     was never stated next to "apple" — requiring lived sensory contrast!)
  3. Positional & anaphoric coreference ("the first one", "the second one", "it")
  4. Action-conditioned sensory consequence prediction ("bite" -> taste + crunch,
     "touch" -> temperature + hardness/texture, "listen" -> loudness + crunch,
     "look" -> color + brightness/shape, "safe" -> edibility/hazard)
  5. Autoregressive grounded sentence generation token-by-token.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.world.sensory_world import (
    ALL_CONCEPTS,
    ATTRIBUTE_WORDS,
    CONCEPT_SPECS,
    CORE_CONCEPTS,
    NOVEL_CONCEPTS,
    ConceptSpec,
)


# ---------------------------------------------------------------------------
# Action Taxonomy & Sensory-Attribute Groupings
# ---------------------------------------------------------------------------
ACTION_MODES: Tuple[str, ...] = (
    "taste_bite",   # bite, eat, taste, chew, drink -> GC_TASTE + crunch/temp
    "touch_feel",   # touch, feel, hold, grab, poke -> S1_TOUCH
    "look_see",     # look, inspect, observe -> V_IT visual attributes
    "listen_hear",  # listen, hear, tap, drop, ring, hit -> A1_SOUND
    "safety_check", # safe, dangerous, hazard, avoid -> valence + hazard/edible
)

ACTION_KEYWORDS: Dict[str, str] = {
    "bite": "taste_bite",
    "bites": "taste_bite",
    "eat": "taste_bite",
    "eats": "taste_bite",
    "taste": "taste_bite",
    "tastes": "taste_bite",
    "chew": "taste_bite",
    "drink": "taste_bite",
    "sip": "taste_bite",
    "lick": "taste_bite",
    "smell": "taste_bite",
    "touch": "touch_feel",
    "touches": "touch_feel",
    "feel": "touch_feel",
    "feels": "touch_feel",
    "hold": "touch_feel",
    "grab": "touch_feel",
    "poke": "touch_feel",
    "press": "touch_feel",
    "squeeze": "touch_feel",
    "look": "look_see",
    "inspect": "look_see",
    "observe": "look_see",
    "describe": "look_see",
    "listen": "listen_hear",
    "hear": "listen_hear",
    "tap": "listen_hear",
    "drop": "listen_hear",
    "hit": "listen_hear",
    "knock": "listen_hear",
    "ring": "listen_hear",
    "sound": "listen_hear",
    "sounds": "listen_hear",
    "safe": "safety_check",
    "danger": "safety_check",
    "dangerous": "safety_check",
    "hazard": "safety_check",
    "avoid": "safety_check",
    "warn": "safety_check",
    "warning": "safety_check",
}

VISUAL_ATTRS = ("red", "yellow", "green", "blue", "brown", "white", "bright", "round")
TACTILE_ATTRS = ("hot", "cold", "soft", "hard", "smooth", "rough", "sharp", "wet", "dry")
TASTE_ATTRS = ("sweet", "sour", "salty", "bitter", "spicy", "savory", "edible", "hazard")
SOUND_ATTRS = ("loud", "quiet", "crunchy")

# Comparative & synonym cues mapped to (attribute_name, head_name, direction_sign)
COMPARATIVE_CUES: Dict[str, Tuple[str, str, int]] = {
    "hot": ("hot", "tactile", +1),
    "hotter": ("hot", "tactile", +1),
    "warm": ("hot", "tactile", +1),
    "warmer": ("hot", "tactile", +1),
    "burning": ("hot", "tactile", +1),
    "cold": ("cold", "tactile", +1),
    "colder": ("cold", "tactile", +1),
    "cool": ("cold", "tactile", +1),
    "cooler": ("cold", "tactile", +1),
    "freezing": ("cold", "tactile", +1),
    "icy": ("cold", "tactile", +1),
    "soft": ("soft", "tactile", +1),
    "softer": ("soft", "tactile", +1),
    "fluffy": ("soft", "tactile", +1),
    "hard": ("hard", "tactile", +1),
    "harder": ("hard", "tactile", +1),
    "solid": ("hard", "tactile", +1),
    "smooth": ("smooth", "tactile", +1),
    "smoother": ("smooth", "tactile", +1),
    "rough": ("rough", "tactile", +1),
    "rougher": ("rough", "tactile", +1),
    "sharp": ("sharp", "tactile", +1),
    "sharper": ("sharp", "tactile", +1),
    "spiky": ("sharp", "tactile", +1),
    "prickly": ("sharp", "tactile", +1),
    "wet": ("wet", "tactile", +1),
    "wetter": ("wet", "tactile", +1),
    "juicy": ("wet", "tactile", +1),
    "liquid": ("wet", "tactile", +1),
    "dry": ("dry", "tactile", +1),
    "drier": ("dry", "tactile", +1),
    "sweet": ("sweet", "taste", +1),
    "sweeter": ("sweet", "taste", +1),
    "sour": ("sour", "taste", +1),
    "sourer": ("sour", "taste", +1),
    "salty": ("salty", "taste", +1),
    "saltier": ("salty", "taste", +1),
    "bitter": ("bitter", "taste", +1),
    "bitterer": ("bitter", "taste", +1),
    "spicy": ("spicy", "taste", +1),
    "spicier": ("spicy", "taste", +1),
    "savory": ("savory", "taste", +1),
    "edible": ("edible", "taste", +1),
    "food": ("edible", "taste", +1),
    "hazard": ("hazard", "taste", +1),
    "dangerous": ("hazard", "taste", +1),
    "loud": ("loud", "acoustic", +1),
    "louder": ("loud", "acoustic", +1),
    "noisy": ("loud", "acoustic", +1),
    "quiet": ("quiet", "acoustic", +1),
    "quieter": ("quiet", "acoustic", +1),
    "silent": ("quiet", "acoustic", +1),
    "crunchy": ("crunchy", "acoustic", +1),
    "crunchier": ("crunchy", "acoustic", +1),
    "crispy": ("crunchy", "acoustic", +1),
    "red": ("red", "visual", +1),
    "yellow": ("yellow", "visual", +1),
    "green": ("green", "visual", +1),
    "blue": ("blue", "visual", +1),
    "brown": ("brown", "visual", +1),
    "white": ("white", "visual", +1),
    "bright": ("bright", "visual", +1),
    "brighter": ("bright", "visual", +1),
    "round": ("round", "visual", +1),
}

POSITION_CUES: Dict[str, str] = {
    "first": "pos_0",
    "1st": "pos_0",
    "former": "pos_0",
    "second": "pos_1",
    "2nd": "pos_1",
    "third": "pos_2",
    "3rd": "pos_2",
    "last": "pos_last",
    "latter": "pos_last",
    "it": "pos_last",
    "that": "pos_last",
}


# ---------------------------------------------------------------------------
# Unified Grounded Vocabulary (Used by BOTH Spiking GPT & Backprop Mini-GPT)
# ---------------------------------------------------------------------------
_FUNCTION_WORDS: Tuple[str, ...] = (
    "<PAD>", "<BOS>", "<EOS>", "<SEP>", "<UNK>",
    "i", "see", "saw", "a", "an", "the", "next", "to", "and", "then",
    "with", "one", "it", "is", "feels", "tastes", "looks", "sounds",
    "warning", "safe", "not", "very", ",", ".", "?", "->",
    # Action words
    "bite", "eat", "taste", "drink", "touch", "feel", "hold", "look",
    "listen", "drop", "smell", "check", "compare",
    # Positional & comparative words
    "first", "second", "third", "last",
    "hotter", "warmer", "colder", "cooler", "softer", "harder",
    "sharper", "wetter", "drier", "sweeter", "sourer", "saltier",
    "bitterer", "spicier", "louder", "quieter", "crunchier", "brighter",
    "dangerous", "food",
    # Spare slots for live online neurogenesis words (up to 6 custom words)
    "<NEW_0>", "<NEW_1>", "<NEW_2>", "<NEW_3>", "<NEW_4>", "<NEW_5>",
)


def _build_vocab() -> Tuple[str, ...]:
    seen: Set[str] = set()
    tokens: List[str] = []
    for tok in list(_FUNCTION_WORDS) + list(ALL_CONCEPTS) + list(ATTRIBUTE_WORDS):
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return tuple(tokens)


VOCAB: Tuple[str, ...] = _build_vocab()
TOKEN_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(VOCAB)}
ID_TO_TOKEN: Dict[int, str] = {i: t for i, t in enumerate(VOCAB)}


def tokenize_text(text: str) -> List[str]:
    """Deterministic whitespace + punctuation tokenizer shared across all models."""
    cleaned = text.lower().replace("->", " -> ")
    raw = re.findall(r"->|[a-z0-9_]+|[.,?;]", cleaned)
    return raw


def encode_tokens(tokens: Sequence[str], add_bos: bool = False, add_eos: bool = False) -> List[int]:
    ids: List[int] = []
    if add_bos:
        ids.append(TOKEN_TO_ID["<BOS>"])
    unk = TOKEN_TO_ID["<UNK>"]
    for t in tokens:
        ids.append(TOKEN_TO_ID.get(t, unk))
    if add_eos:
        ids.append(TOKEN_TO_ID["<EOS>"])
    return ids


def decode_tokens(ids: Sequence[int]) -> str:
    toks = [
        ID_TO_TOKEN.get(int(i), "<UNK>")
        for i in ids
        if int(i) not in (TOKEN_TO_ID["<PAD>"], TOKEN_TO_ID["<BOS>"], TOKEN_TO_ID["<EOS>"])
    ]
    return join_tokens(toks)


def join_tokens(tokens: Sequence[str]) -> str:
    out = " ".join(tokens)
    out = out.replace(" ,", ",").replace(" .", ".").replace(" ?", "?")
    return out


# ---------------------------------------------------------------------------
# Continuous Sensory Attribute Extraction (Ground Truth for Any Concept)
# ---------------------------------------------------------------------------
def concept_sensory_profile(spec: ConceptSpec) -> Dict[str, float]:
    """
    Map a ConceptSpec's continuous 4-sense vectors into normalized [0, 1] sensory
    attribute intensities across all 28 grounded attribute dimensions.
    """
    touch = spec.touch  # temp, hard, rough, moist, weight, sharp, sticky, elast
    taste = spec.taste  # sweet, sour, salty, bitter, umami, spicy, fruity, roasted, mint, edible
    sound = spec.sound  # loud, pitch, crunch, harm, sustain, liquid
    attrs = set(spec.attributes)

    profile: Dict[str, float] = {
        # Visual attributes (grounded from concept's visual cues)
        "red": 1.0 if "red" in attrs else 0.05,
        "yellow": 1.0 if "yellow" in attrs else 0.05,
        "green": 1.0 if "green" in attrs else 0.05,
        "blue": 1.0 if "blue" in attrs else 0.05,
        "brown": 1.0 if "brown" in attrs else 0.05,
        "white": 1.0 if "white" in attrs else 0.05,
        "bright": 0.95 if "bright" in attrs else 0.25,
        "round": 0.95 if "round" in attrs else 0.15,
        # Tactile attributes (direct continuous physics!)
        "hot": float(touch[0]),
        "cold": float(1.0 - touch[0]),
        "hard": float(touch[1]),
        "soft": float(1.0 - touch[1]),
        "rough": float(touch[2]),
        "smooth": float(1.0 - touch[2]),
        "wet": float(touch[3]),
        "dry": float(1.0 - touch[3]),
        "sharp": float(touch[5]),
        # Taste / valence attributes (direct continuous chemistry!)
        "sweet": float(taste[0]),
        "sour": float(taste[1]),
        "salty": float(taste[2]),
        "bitter": float(taste[3]),
        "savory": float(max(taste[4], 0.55 * taste[7])),
        "spicy": float(taste[5]),
        "edible": float(taste[9]),
        "hazard": float(max(1.0 - taste[9] if "hazard" in attrs else 0.0, 0.85 * touch[5] if touch[5] > 0.7 else 0.0, 0.95 if touch[0] > 0.95 else 0.0)),
        # Acoustic attributes (direct continuous acoustics!)
        "loud": float(sound[0]),
        "quiet": float(1.0 - sound[0]),
        "crunchy": float(sound[2]),
    }
    return profile


def expected_action_attributes(spec: ConceptSpec, action_mode: str, max_k: int = 2) -> List[str]:
    """
    Determine the canonical grounded sensory attributes evoked when performing
    `action_mode` on `spec` (using continuous sensory magnitudes + concept spec).
    """
    prof = concept_sensory_profile(spec)
    attr_set = set(spec.attributes)

    if action_mode == "taste_bite":
        if "hazard" in attr_set or prof["edible"] < 0.25:
            cand = ["hazard", "hot" if prof["hot"] > 0.75 else ("sharp" if prof["sharp"] > 0.7 else "hard")]
            return cand[:max_k]
        # Primary taste + texture/crunch or temperature
        taste_dims = ["sweet", "sour", "salty", "bitter", "spicy", "savory"]
        ranked = sorted(taste_dims, key=lambda a: (a in attr_set, prof[a]), reverse=True)
        chosen = []
        if prof[ranked[0]] >= 0.40 or ranked[0] in attr_set:
            chosen.append(ranked[0])
        if len(chosen) < max_k and (prof[ranked[1]] >= 0.55 or ranked[1] in attr_set):
            chosen.append(ranked[1])
        if len(chosen) < max_k:
            if prof["crunchy"] >= 0.65:
                chosen.append("crunchy")
            elif prof["cold"] >= 0.72:
                chosen.append("cold")
            elif prof["hot"] >= 0.72:
                chosen.append("hot")
            elif prof["wet"] >= 0.75:
                chosen.append("wet")
            else:
                chosen.append("edible")
        return chosen[:max_k]

    if action_mode == "touch_feel":
        if prof["sharp"] >= 0.75:
            return ["sharp", "rough"] if prof["rough"] > 0.6 else ["sharp", "hazard"]
        if prof["hot"] >= 0.85:
            return ["hot", "hazard"] if "hazard" in attr_set else ["hot", "wet" if prof["wet"] > 0.6 else "soft"]
        if prof["cold"] >= 0.78:
            second = "hard" if prof["hard"] > 0.6 else ("soft" if prof["soft"] > 0.65 else "wet")
            return ["cold", second]
        touch_dims = ["hard", "soft", "smooth", "rough", "wet", "dry", "hot", "cold"]
        ranked = sorted(touch_dims, key=lambda a: (a in attr_set, prof[a]), reverse=True)
        return ranked[:max_k]

    if action_mode == "look_see":
        color_dims = ["red", "yellow", "green", "blue", "brown", "white"]
        colors = [c for c in color_dims if c in attr_set]
        extras = [e for e in ("bright", "round") if e in attr_set]
        chosen = colors[:1] + (colors[1:2] if len(colors) > 1 else extras[:1])
        if not chosen:
            chosen = ["hard" if prof["hard"] > 0.7 else "smooth"]
        if len(chosen) < max_k:
            for fallback in ("smooth", "rough", "dry", "wet"):
                if fallback in attr_set and fallback not in chosen:
                    chosen.append(fallback)
                    break
        return chosen[:max_k]

    if action_mode == "listen_hear":
        if prof["crunchy"] >= 0.72:
            second = "loud" if prof["loud"] >= 0.55 else "hard"
            return ["crunchy", second][:max_k]
        if prof["loud"] >= 0.55:
            return ["loud", "hard" if prof["hard"] > 0.6 else "hot" if prof["hot"] > 0.8 else "wet"][:max_k]
        return ["quiet", "soft" if prof["soft"] > 0.6 else "smooth"][:max_k]

    # safety_check
    if "hazard" in attr_set or prof["hazard"] >= 0.75:
        cause = "hot" if prof["hot"] > 0.8 else ("sharp" if prof["sharp"] > 0.7 else "bitter")
        return ["hazard", cause]
    if prof["edible"] >= 0.65:
        return ["edible", "sweet" if prof["sweet"] > 0.65 else ("cold" if prof["cold"] > 0.7 else "smooth")]
    return ["hard" if prof["hard"] > 0.65 else "soft", "dry" if prof["dry"] > 0.6 else "wet"]


def format_grounded_response(target_noun: str, action_mode: str, attrs: Sequence[str]) -> str:
    """Produce a crisp, natural grounded autoregressive response sentence."""
    a1 = attrs[0] if len(attrs) >= 1 else "smooth"
    a2 = attrs[1] if len(attrs) >= 2 else None

    if action_mode == "safety_check":
        if "hazard" in attrs:
            other = [a for a in attrs if a != "hazard"]
            extra = f" and {other[0]}" if other else ""
            return f"warning , the {target_noun} is hazard{extra} ."
        extra = f" and {a2}" if a2 else ""
        return f"the {target_noun} is safe , {a1}{extra} ."

    verb = {
        "taste_bite": "tastes",
        "touch_feel": "feels",
        "look_see": "looks",
        "listen_hear": "sounds",
    }.get(action_mode, "is")

    if a2:
        return f"it is the {target_noun} , it {verb} {a1} and {a2} ."
    return f"it is the {target_noun} , it {verb} {a1} ."


# ---------------------------------------------------------------------------
# Natural-Language Prompt Parser (Supports Free-Form Prompts & Benchmarks)
# ---------------------------------------------------------------------------
@dataclass
class ParsedPrompt:
    raw_text: str
    tokens: List[str]
    scene_entities: List[str]            # Ordered entities mentioned in context (up to 4 slots)
    entity_explicit_attrs: Dict[int, List[str]]  # Explicit adjectives attached before each slot
    query_cues: List[Tuple[str, str]]    # List of (attribute_name, head_name) from query clause
    position_cue: Optional[str]          # pos_0, pos_1, pos_2, pos_last, or None
    action_mode: str                     # taste_bite, touch_feel, look_see, listen_hear, safety_check
    action_word: str                     # Original surface verb (e.g., "bite", "touch", "listen")
    negated_cues: List[Tuple[str, str]] = field(default_factory=list)  # Negated cues (e.g., "not hot")
    relation_cue: Optional[str] = None   # Layer-2 relational cross-slot cue: rel_other, rel_adjacent, rel_left, rel_right, or None
    query_tokens: List[str] = field(default_factory=list)  # Every word of the question itself, in order


def parse_prompt(
    text: str,
    known_nouns: Optional[Sequence[str]] = None,
) -> ParsedPrompt:
    """
    Parse a multi-sentence natural prompt into ordered working-memory entities,
    query cues (sensory/comparative/positional/negated/relational), and action intent.

    Works on free-form inputs like:
      - "I see a red apple next to hot coffee. I bite the cold one."
      - "I saw ice, honey, and cactus. I touch the sharp one."
      - "There is a bell next to a pillow. I listen to the first one."
      - "I see soup next to ice. I taste the hot one."
      - "I see a red apple next to hot coffee. I bite the not hot one."
      - "I see a red apple next to hot coffee. I bite the one next to the hot one."
    """
    toks = tokenize_text(text)
    noun_set = set(known_nouns) if known_nouns is not None else set(ALL_CONCEPTS)

    # Split into context clause(s) and query clause (last sentence or after ';' / '.')
    clauses: List[List[str]] = []
    cur: List[str] = []
    for t in toks:
        if t in (".", "?", ";", "->"):
            if cur:
                clauses.append(cur)
                cur = []
        else:
            cur.append(t)
    if cur:
        clauses.append(cur)

    # Identify entities across clauses in strict chronological order
    scene_entities: List[str] = []
    entity_explicit_attrs: Dict[int, List[str]] = {}

    if len(clauses) >= 2:
        context_clauses = clauses[:-1]
        query_clause = clauses[-1]
        # If query clause itself introduces entities (e.g., single-question prompt), include them
        if not any(t in noun_set for cl in context_clauses for t in cl):
            context_clauses = clauses
    else:
        context_clauses = clauses
        query_clause = clauses[0] if clauses else []

    # Collect entities + immediate preceding explicit adjectives
    all_ctx_toks = [t for cl in context_clauses for t in cl]
    for idx, t in enumerate(all_ctx_toks):
        if t in noun_set and t not in scene_entities and len(scene_entities) < 4:
            slot = len(scene_entities)
            scene_entities.append(t)
            adj = []
            for back in range(max(0, idx - 2), idx):
                bt = all_ctx_toks[back]
                if bt in COMPARATIVE_CUES:
                    adj.append(COMPARATIVE_CUES[bt][0])
            entity_explicit_attrs[slot] = adj

    # Also check query clause if no entities found yet (e.g., "I bite an apple")
    if not scene_entities:
        for idx, t in enumerate(query_clause):
            if t in noun_set and t not in scene_entities and len(scene_entities) < 4:
                slot = len(scene_entities)
                scene_entities.append(t)
                entity_explicit_attrs[slot] = []

    # Extract action mode from query clause (fallback to all tokens)
    action_mode = "taste_bite"
    action_word = "taste"
    found_action = False
    for t in query_clause:
        if t in ACTION_KEYWORDS:
            action_mode = ACTION_KEYWORDS[t]
            action_word = t
            found_action = True
            break
    if not found_action:
        for t in reversed(toks):
            if t in ACTION_KEYWORDS:
                action_mode = ACTION_KEYWORDS[t]
                action_word = t
                found_action = True
                break
        if not found_action:
            action_mode = "look_see"
            action_word = "look"

    # Extract sensory/comparative query cues, negated cues, & positional cues from query clause
    neg_triggers = {"not", "non", "never", "no"}
    query_cues: List[Tuple[str, str]] = []
    negated_cues: List[Tuple[str, str]] = []
    position_cue: Optional[str] = None
    neg_window = 0
    for idx_q, t in enumerate(query_clause):
        if t in neg_triggers:
            neg_window = 2
            continue
        if t in POSITION_CUES and position_cue is None:
            # Avoid treating relative pronoun "that" in "the one that is not hot" as pos_last
            if not (t == "that" and any(nt in query_clause[idx_q:] for nt in neg_triggers)):
                position_cue = POSITION_CUES[t]
        elif t in COMPARATIVE_CUES:
            attr_name, head_name, _ = COMPARATIVE_CUES[t]
            # Avoid treating the action keyword "hazard" in "is it hazard?" as a cue unless paired with "one"
            if t == "hazard" and "one" not in query_clause and len(scene_entities) == 1:
                continue
            if neg_window > 0:
                if (attr_name, head_name) not in negated_cues:
                    negated_cues.append((attr_name, head_name))
                neg_window = 0
            else:
                if (attr_name, head_name) not in query_cues:
                    query_cues.append((attr_name, head_name))
        else:
            if neg_window > 0 and t not in ("very", "too", "so", "really", "the", "a", "an", "is", "be"):
                neg_window -= 1

    # Extract Layer-2 relational cross-slot cues from query clause ONLY
    relation_cue: Optional[str] = None
    q_len = len(query_clause)
    for qi, qt in enumerate(query_clause):
        if qt in ("left", "before"):
            relation_cue = "rel_left"
            break
        if qt in ("right", "after"):
            relation_cue = "rel_right"
            break
        if qt in ("beside", "adjacent", "near") or (
            qt == "next" and qi + 1 < q_len and query_clause[qi + 1] == "to"
        ):
            relation_cue = "rel_adjacent"
            break
        if qt in ("other", "except") or (
            qt == "not" and qi + 1 < q_len and query_clause[qi + 1] == "the"
        ):
            relation_cue = "rel_other"
            break

    # Avoid double-negation when "not the <cue> one, ... the other one" triggers rel_other:
    # move the negated anchor cue into query_cues so Layer-2 rel_other takes the complement once.
    if relation_cue == "rel_other" and negated_cues and not query_cues:
        query_cues = list(negated_cues)
        negated_cues = []

    # If a specific entity was named in the query clause AND there are multiple entities
    if not query_cues and not negated_cues and position_cue is None:
        for t in query_clause:
            if t in scene_entities:
                position_cue = f"pos_{scene_entities.index(t)}"
                break
    if not query_cues and not negated_cues and position_cue is None and len(scene_entities) >= 1:
        position_cue = "pos_last"

    return ParsedPrompt(
        raw_text=text,
        tokens=toks,
        scene_entities=scene_entities,
        entity_explicit_attrs=entity_explicit_attrs,
        query_cues=query_cues,
        position_cue=position_cue,
        action_mode=action_mode,
        action_word=action_word,
        negated_cues=negated_cues,
        relation_cue=relation_cue,
        query_tokens=list(query_clause),
    )


# ---------------------------------------------------------------------------
# Structured Reasoning Episode & Train/Test Benchmark Generator
# ---------------------------------------------------------------------------
@dataclass
class ReasoningEpisode:
    episode_id: str
    category: str                  # "implicit_sensory", "relative_contrast", "positional", "three_object", "novel_continual"
    prompt: str                    # Natural-language input prompt
    target_response: str           # Grounded autoregressive target sentence
    scene_entities: Tuple[str, ...]
    target_slot: int               # Ground-truth working-memory slot (0..len-1)
    target_noun: str               # Ground-truth resolved concept noun
    action_mode: str               # Expected action modality
    expected_attrs: Tuple[str, ...] # Ground-truth action-relevant sensory attributes
    primary_head: str              # Expected dominant attention head ("visual", "tactile", "taste", "acoustic", "position")


# Curated sensory contrast queries: (cue_word, attribute, head, min_gap)
_CONTRAST_SPECS: Tuple[Tuple[str, str, str, float], ...] = (
    ("cold", "cold", "tactile", 0.32),
    ("hot", "hot", "tactile", 0.32),
    ("soft", "soft", "tactile", 0.35),
    ("hard", "hard", "tactile", 0.35),
    ("sharp", "sharp", "tactile", 0.45),
    ("wet", "wet", "tactile", 0.38),
    ("dry", "dry", "tactile", 0.38),
    ("sweet", "sweet", "taste", 0.42),
    ("sour", "sour", "taste", 0.45),
    ("salty", "salty", "taste", 0.45),
    ("bitter", "bitter", "taste", 0.42),
    ("spicy", "spicy", "taste", 0.45),
    ("loud", "loud", "acoustic", 0.32),
    ("quiet", "quiet", "acoustic", 0.32),
    ("crunchy", "crunchy", "acoustic", 0.38),
    ("red", "red", "visual", 0.70),
    ("yellow", "yellow", "visual", 0.70),
    ("green", "green", "visual", 0.70),
    ("blue", "blue", "visual", 0.70),
    ("brown", "brown", "visual", 0.70),
    ("white", "white", "visual", 0.70),
)

_ACTION_SURFACE: Dict[str, Tuple[str, ...]] = {
    "taste_bite": ("bite", "taste"),
    "touch_feel": ("touch", "hold"),
    "look_see": ("look at", "inspect"),
    "listen_hear": ("listen to", "tap"),
    "safety_check": ("check if safe",),
}


def _choose_action_for_concept(spec: ConceptSpec, rng: np.random.Generator) -> Tuple[str, str]:
    if spec.category == "food":
        mode = str(rng.choice(["taste_bite", "taste_bite", "touch_feel", "look_see", "listen_hear"]))
    elif "hazard" in spec.attributes:
        mode = str(rng.choice(["safety_check", "touch_feel", "look_see"]))
    else:
        mode = str(rng.choice(["touch_feel", "listen_hear", "look_see", "safety_check"]))
    verb = str(rng.choice(_ACTION_SURFACE[mode]))
    return mode, verb


def _make_query_sentence(verb: str, mode: str, ref_phrase: str) -> str:
    if mode == "safety_check":
        return f"is {ref_phrase} safe ?"
    if verb in ("look at", "listen to"):
        return f"i {verb} {ref_phrase} ."
    return f"i {verb} {ref_phrase} ."


def _build_pair_episode(
    ep_id: str,
    entities: Tuple[str, ...],
    target_slot: int,
    cue_word: Optional[str],
    primary_head: str,
    category: str,
    rng: np.random.Generator,
    force_action: Optional[Tuple[str, str]] = None,
    include_distractor_adj: bool = False,
) -> ReasoningEpisode:
    target_noun = entities[target_slot]
    target_spec = CONCEPT_SPECS[target_noun]
    if force_action is not None:
        action_mode, verb = force_action
    else:
        action_mode, verb = _choose_action_for_concept(target_spec, rng)

    # Optionally include a realistic adjective on a non-target or target (just like "red apple next to hot coffee")
    def _render_entity(idx: int, name: str) -> str:
        if include_distractor_adj and idx != target_slot:
            sp = CONCEPT_SPECS[name]
            # Pick a natural adjective that does NOT leak the target cue
            for a in sp.attributes:
                if a != cue_word and a in ("red", "hot", "cold", "green", "yellow", "hard", "soft", "bright"):
                    return f"{a} {name}"
        return f"a {name}"

    if len(entities) == 2:
        scene = f"i see {_render_entity(0, entities[0])} next to {_render_entity(1, entities[1])} ."
    else:
        scene = f"i see {_render_entity(0, entities[0])} , {_render_entity(1, entities[1])} , and {_render_entity(2, entities[2])} ."

    if cue_word is not None:
        ref_phrase = f"the {cue_word} one"
    else:
        pos_map = {0: "the first one", 1: "the second one", 2: "the third one"}
        ref_phrase = "it" if (target_slot == len(entities) - 1 and rng.random() < 0.35) else pos_map[target_slot]

    query = _make_query_sentence(verb, action_mode, ref_phrase)
    prompt = f"{scene} {query}"
    attrs = tuple(expected_action_attributes(target_spec, action_mode, max_k=2))
    target_resp = format_grounded_response(target_noun, action_mode, attrs)

    return ReasoningEpisode(
        episode_id=ep_id,
        category=category,
        prompt=prompt,
        target_response=target_resp,
        scene_entities=entities,
        target_slot=target_slot,
        target_noun=target_noun,
        action_mode=action_mode,
        expected_attrs=attrs,
        primary_head=primary_head,
    )


def build_reasoning_datasets(seed: int = 42) -> Dict[str, List[ReasoningEpisode]]:
    """
    Construct deterministic, strictly separated train / held-out-unseen-pair / novel-continual
    embodied reasoning datasets.

    Guarantee:
      - No unordered object pair (A, B) in `test_unseen_pairs` EVER appears together in `train`.
      - `test_novel_continual` uses unseen novel concepts (`orange`, `soup`, `glass`) paired with
        core concepts — testing true zero-backprop continual reasoning after 6-shot sensory teaching!
    """
    rng = np.random.default_rng(seed)
    profiles = {name: concept_sensory_profile(CONCEPT_SPECS[name]) for name in ALL_CONCEPTS}

    # Partition all unordered pairs of the 24 core concepts into 75% train pairs / 25% strictly held-out test pairs
    all_core_pairs: List[Tuple[str, str]] = []
    for i in range(len(CORE_CONCEPTS)):
        for j in range(i + 1, len(CORE_CONCEPTS)):
            all_core_pairs.append((CORE_CONCEPTS[i], CORE_CONCEPTS[j]))
    perm = rng.permutation(len(all_core_pairs))
    split_idx = int(0.75 * len(all_core_pairs))
    train_pairs = [all_core_pairs[int(k)] for k in perm[:split_idx]]
    test_pairs = [all_core_pairs[int(k)] for k in perm[split_idx:]]

    # Always reserve the canonical user example pair ("apple", "coffee") in held-out test!
    canonical_pair = ("apple", "coffee")
    if canonical_pair in train_pairs:
        train_pairs.remove(canonical_pair)
        test_pairs.insert(0, canonical_pair)

    def _find_clean_contrasts(a: str, b: str) -> List[Tuple[int, str, str, float]]:
        """Return (winning_slot, cue_word, head_name, gap) where one object strictly dominates."""
        hits = []
        pa, pb = profiles[a], profiles[b]
        for cue, attr, head, min_gap in _CONTRAST_SPECS:
            va, vb = pa[attr], pb[attr]
            if va - vb >= min_gap and va >= 0.55:
                hits.append((0, cue, head, va - vb))
            elif vb - va >= min_gap and vb >= 0.55:
                hits.append((1, cue, head, vb - va))
        return hits

    # 1. Build Train Set (~320 diverse multi-step episodes on train_pairs only)
    train_eps: List[ReasoningEpisode] = []
    ep_counter = 0

    for a, b in train_pairs:
        # Randomize presentation order
        entities = (a, b) if rng.random() < 0.5 else (b, a)
        contrasts = _find_clean_contrasts(entities[0], entities[1])
        if contrasts:
            # Pick 1 sensory contrast episode
            c_idx = int(rng.integers(0, len(contrasts)))
            win_slot, cue, head, _ = contrasts[c_idx]
            ep_counter += 1
            train_eps.append(
                _build_pair_episode(
                    ep_id=f"tr_{ep_counter:04d}",
                    entities=entities,
                    target_slot=win_slot,
                    cue_word=cue,
                    primary_head=head,
                    category="implicit_sensory",
                    rng=rng,
                    include_distractor_adj=bool(rng.random() < 0.35),
                )
            )
        # Add positional/coreference episodes on ~45% of train pairs
        if rng.random() < 0.45:
            win_slot = int(rng.integers(0, 2))
            ep_counter += 1
            train_eps.append(
                _build_pair_episode(
                    ep_id=f"tr_{ep_counter:04d}",
                    entities=entities,
                    target_slot=win_slot,
                    cue_word=None,
                    primary_head="position",
                    category="positional",
                    rng=rng,
                )
            )

    # Also add 30 three-object working-memory episodes drawn exclusively from train pairs
    train_pair_set = {tuple(sorted(p)) for p in train_pairs}
    triples_added = 0
    for _ in range(400):
        if triples_added >= 32:
            break
        idxs = rng.choice(len(CORE_CONCEPTS), size=3, replace=False)
        e0, e1, e2 = CORE_CONCEPTS[int(idxs[0])], CORE_CONCEPTS[int(idxs[1])], CORE_CONCEPTS[int(idxs[2])]
        # Ensure none of the pairs leak into test_pairs
        if (
            tuple(sorted((e0, e1))) in train_pair_set
            and tuple(sorted((e1, e2))) in train_pair_set
            and tuple(sorted((e0, e2))) in train_pair_set
        ):
            # Find a cue uniquely identifying one of the 3
            best_hit = None
            for cue, attr, head, min_gap in _CONTRAST_SPECS:
                vals = [profiles[e0][attr], profiles[e1][attr], profiles[e2][attr]]
                order = np.argsort(vals)[::-1]
                if vals[int(order[0])] >= 0.65 and (vals[int(order[0])] - vals[int(order[1])]) >= min_gap:
                    best_hit = (int(order[0]), cue, head)
                    break
            if best_hit is not None:
                ep_counter += 1
                triples_added += 1
                train_eps.append(
                    _build_pair_episode(
                        ep_id=f"tr_{ep_counter:04d}",
                        entities=(e0, e1, e2),
                        target_slot=best_hit[0],
                        cue_word=best_hit[1],
                        primary_head=best_hit[2],
                        category="three_object",
                        rng=rng,
                    )
                )

    # 2. Build Held-Out Unseen-Pair Test Set (80 rigorous episodes)
    test_eps: List[ReasoningEpisode] = []
    # First: the user's exact motivating example!
    test_eps.append(
        ReasoningEpisode(
            episode_id="te_0001_canonical",
            category="relative_contrast",
            prompt="i see a red apple next to hot coffee . i bite the cold one .",
            target_response=format_grounded_response(
                "apple", "taste_bite", expected_action_attributes(CONCEPT_SPECS["apple"], "taste_bite", 2)
            ),
            scene_entities=("apple", "coffee"),
            target_slot=0,
            target_noun="apple",
            action_mode="taste_bite",
            expected_attrs=tuple(expected_action_attributes(CONCEPT_SPECS["apple"], "taste_bite", 2)),
            primary_head="tactile",
        )
    )
    # Reverse order check on the same pair (proves true order-invariant sensory attention, not slot bias!)
    test_eps.append(
        ReasoningEpisode(
            episode_id="te_0002_canonical_rev",
            category="relative_contrast",
            prompt="i see hot coffee next to a red apple . i bite the cold one .",
            target_response=format_grounded_response(
                "apple", "taste_bite", expected_action_attributes(CONCEPT_SPECS["apple"], "taste_bite", 2)
            ),
            scene_entities=("coffee", "apple"),
            target_slot=1,
            target_noun="apple",
            action_mode="taste_bite",
            expected_attrs=tuple(expected_action_attributes(CONCEPT_SPECS["apple"], "taste_bite", 2)),
            primary_head="tactile",
        )
    )

    te_counter = 2
    for a, b in test_pairs:
        if len(test_eps) >= 64:
            break
        if tuple(sorted((a, b))) == canonical_pair:
            continue
        entities = (a, b) if rng.random() < 0.5 else (b, a)
        contrasts = _find_clean_contrasts(entities[0], entities[1])
        if contrasts:
            # Prefer implicit tactile/taste/acoustic cues (harder for text-only transformers!)
            non_vis = [c for c in contrasts if c[2] != "visual"]
            pool = non_vis if non_vis else contrasts
            win_slot, cue, head, _ = pool[int(rng.integers(0, len(pool)))]
            te_counter += 1
            test_eps.append(
                _build_pair_episode(
                    ep_id=f"te_{te_counter:04d}",
                    entities=entities,
                    target_slot=win_slot,
                    cue_word=cue,
                    primary_head=head,
                    category="implicit_sensory",
                    rng=rng,
                    include_distractor_adj=False,
                )
            )

    # Add 16 positional & coreference held-out episodes on unseen pairs
    for a, b in test_pairs[:16]:
        entities = (a, b) if rng.random() < 0.5 else (b, a)
        win_slot = int(te_counter % 2)
        te_counter += 1
        test_eps.append(
            _build_pair_episode(
                ep_id=f"te_{te_counter:04d}",
                entities=entities,
                target_slot=win_slot,
                cue_word=None,
                primary_head="position",
                category="positional",
                rng=rng,
            )
        )

    # 3. Build Novel-Concept Continual Reasoning Test Set (orange, soup, glass x core objects)
    novel_test_eps: List[ReasoningEpisode] = []
    novel_scenarios = [
        # (entities, target_slot, cue, head, action_mode, verb)
        (("soup", "ice"), 0, "hot", "tactile", "taste_bite", "taste"),
        (("ice", "soup"), 1, "hot", "tactile", "taste_bite", "taste"),
        (("soup", "pretzel"), 0, "wet", "tactile", "taste_bite", "taste"),
        (("soup", "coffee"), 0, "salty", "taste", "taste_bite", "taste"),
        (("soup", "watermelon"), 0, "hot", "tactile", "touch_feel", "touch"),
        (("orange", "lemon"), 0, "sweet", "taste", "taste_bite", "bite"),
        (("lemon", "orange"), 1, "sweet", "taste", "taste_bite", "bite"),
        (("orange", "coffee"), 0, "cold", "tactile", "taste_bite", "bite"),
        (("orange", "rock"), 0, "wet", "tactile", "taste_bite", "eat"),
        (("orange", "cactus"), 0, "sweet", "taste", "taste_bite", "bite"),
        (("glass", "pillow"), 0, "hard", "tactile", "touch_feel", "touch"),
        (("pillow", "glass"), 1, "hard", "tactile", "listen_hear", "tap"),
        (("glass", "water"), 0, "hard", "tactile", "touch_feel", "hold"),
        (("glass", "sponge"), 0, "smooth", "tactile", "touch_feel", "touch"),
        (("glass", "fire"), 0, "cold", "tactile", "touch_feel", "hold"),
        (("orange", "soup"), 0, "sweet", "taste", "taste_bite", "bite"),
        (("orange", "soup"), 1, "hot", "tactile", "taste_bite", "taste"),
        (("soup", "glass"), 0, "hot", "tactile", "taste_bite", "taste"),
        (("soup", "glass"), 1, "hard", "tactile", "touch_feel", "touch"),
        (("glass", "orange"), 1, "sweet", "taste", "taste_bite", "bite"),
        (("soup", "apple"), 0, None, "position", "taste_bite", "taste"),
        (("apple", "orange"), 1, None, "position", "taste_bite", "bite"),
        (("pillow", "glass"), 1, None, "position", "touch_feel", "touch"),
        (("ice", "soup"), 1, "savory", "taste", "taste_bite", "taste"),
    ]
    for idx, (ents, tslot, cue, head, amode, verb) in enumerate(novel_scenarios, 1):
        novel_test_eps.append(
            _build_pair_episode(
                ep_id=f"nov_{idx:04d}",
                entities=ents,
                target_slot=tslot,
                cue_word=cue,
                primary_head=head,
                category="novel_continual",
                rng=rng,
                force_action=(amode, verb),
            )
        )

    return {
        "train": train_eps,
        "test_unseen_pairs": test_eps,
        "test_novel_continual": novel_test_eps,
    }
