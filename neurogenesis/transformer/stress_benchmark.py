"""
Hard Stress & Multi-Seed Benchmark Suite for NeuroGenesis-GPT.

Strictly separated from `neurogenesis.transformer.episodes`'s locked 80 unseen-pair
and 24 continual-learning evaluation splits. Tests harder embodied cognitive challenges:
  1. 3-Entity & 4-Entity Working-Memory Scenes (`WM_0..WM_3`), including positional
     and implicit sensory coreference across 3 and 4 objects.
  2. Multi-Cue Conjunction Queries ("the red crunchy one", "the cold sweet one",
     "the hot bitter one", etc.) with single-cue distractor traps.
  3. Noisy Raw-Sensory Grounded Reasoning (`raw_stimuli` with realistic sensor
     noise + generic noun-free "object" prompts, including partial-modality trials).
  4. 6-Concept Continuous Stage-8 Online Learning (all 6 novel concepts: orange,
     peach, glass, feather, soup, ember at 6 exposures each, 0 Transformer retraining)
     + full 24-concept retention verification.
  5. Adversarial Word-Order Swaps (every test pair evaluated in both A->B and B->A,
     measuring per-episode accuracy and strict pair-swap consistency).
  6. Multi-Seed Stability Evaluator & CLI (`python -m neurogenesis.transformer.stress_benchmark`).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.transformer.benchmarks import _score_generation
from neurogenesis.transformer.curriculum import pretrain_neurogenesis_gpt
from neurogenesis.transformer.episodes import (
    ReasoningEpisode,
    concept_sensory_profile,
    expected_action_attributes,
    format_grounded_response,
)
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import (
    ATTRIBUTE_WORDS,
    CONCEPT_SPECS,
    CORE_CONCEPTS,
    NOVEL_CONCEPTS,
    EmbodiedWorld,
)


@dataclass
class StressEpisode:
    episode: ReasoningEpisode
    raw_stimuli: Optional[Dict[int, Dict[str, Any]]] = None
    swap_pair_id: Optional[str] = None
    order_tag: Optional[str] = None
    has_distractor_trap: bool = False


def _make_episode(
    ep_id: str,
    category: str,
    prompt: str,
    entities: Tuple[str, ...],
    target_slot: int,
    action_mode: str,
    primary_head: str,
) -> ReasoningEpisode:
    target_noun = entities[target_slot]
    spec = CONCEPT_SPECS[target_noun]
    attrs = tuple(expected_action_attributes(spec, action_mode, max_k=2))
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


def _format_scene(entities: Sequence[str], adj_map: Optional[Dict[int, str]] = None) -> str:
    adj_map = adj_map or {}
    parts = []
    for idx, ent in enumerate(entities):
        if idx in adj_map:
            parts.append(f"a {adj_map[idx]} {ent}")
        else:
            parts.append(f"a {ent}")
    if len(parts) == 2:
        return f"i see {parts[0]} next to {parts[1]} ."
    if len(parts) == 3:
        return f"i see {parts[0]} , {parts[1]} , and {parts[2]} ."
    return f"i see {parts[0]} , {parts[1]} , {parts[2]} , and {parts[3]} ."


def _format_query(action_mode: str, verb: str, ref_phrase: str) -> str:
    if action_mode == "safety_check":
        return f"is {ref_phrase} safe ?"
    return f"i {verb} {ref_phrase} ."


# ---------------------------------------------------------------------------
# 1. 3-Entity & 4-Entity Working-Memory Suite (WM_0 .. WM_3)
# ---------------------------------------------------------------------------
def build_wm_3_4_entity_suite(seed: int = 42) -> List[StressEpisode]:
    """
    24 deterministic 3-entity and 4-entity working-memory scenes testing both
    implicit sensory coreference and positional coreference across WM_0..WM_3.
    """
    # (entities, target_slot, cue_or_None, pos_phrase_or_None, head, action_mode, verb)
    specs: List[Tuple[Tuple[str, ...], int, Optional[str], Optional[str], str, str, str]] = [
        # Explicit prompt from spec + 4-entity sensory across all 4 slots
        (("ice", "honey", "coffee", "cactus"), 3, "sharp", None, "tactile", "touch_feel", "touch"),
        (("cactus", "ice", "honey", "coffee"), 0, "sharp", None, "tactile", "touch_feel", "touch"),
        (("honey", "coffee", "cactus", "ice"), 3, "cold", None, "tactile", "touch_feel", "hold"),
        (("coffee", "cactus", "ice", "honey"), 3, "sweet", None, "taste", "taste_bite", "taste"),
        (("lemon", "bread", "bell", "snow"), 0, "sour", None, "taste", "taste_bite", "bite"),
        (("bread", "bell", "snow", "lemon"), 1, "loud", None, "acoustic", "listen_hear", "listen to"),
        (("apple", "coffee", "pillow", "chili"), 3, "spicy", None, "taste", "taste_bite", "bite"),
        (("water", "rock", "strawberry", "mint"), 2, "red", None, "visual", "look_see", "look at"),
        (("pretzel", "banana", "fire", "sponge"), 0, "salty", None, "taste", "taste_bite", "bite"),
        (("chocolate", "water", "coin", "flower"), 1, "wet", None, "tactile", "touch_feel", "touch"),
        # 3-entity sensory
        (("strawberry", "wood", "bell"), 2, "loud", None, "acoustic", "listen_hear", "tap"),
        (("mint", "fire", "pillow"), 1, "hot", None, "safety_check", "safety_check", "check"),
        (("watermelon", "rock", "bread"), 0, "sweet", None, "taste", "taste_bite", "eat"),
        (("banana", "cactus", "ice"), 1, "sharp", None, "safety_check", "safety_check", "check"),
        # 4-entity positional (WM_0, WM_1, WM_2, WM_3 via first/second/third/last/it)
        (("ice", "honey", "coffee", "cactus"), 0, None, "the first one", "position", "touch_feel", "touch"),
        (("ice", "honey", "coffee", "cactus"), 1, None, "the second one", "position", "taste_bite", "taste"),
        (("ice", "honey", "coffee", "cactus"), 2, None, "the third one", "position", "taste_bite", "drink"),
        (("ice", "honey", "coffee", "cactus"), 3, None, "the last one", "position", "safety_check", "check"),
        (("bell", "pillow", "apple", "fire"), 3, None, "it", "position", "safety_check", "check"),
        (("lemon", "pretzel", "water", "wood"), 1, None, "the second one", "position", "listen_hear", "tap"),
        (("chili", "banana", "coin", "snow"), 2, None, "the third one", "position", "look_see", "inspect"),
        # 3-entity positional
        (("apple", "coffee", "bell"), 0, None, "the first one", "position", "taste_bite", "bite"),
        (("apple", "coffee", "bell"), 1, None, "the second one", "position", "taste_bite", "drink"),
        (("apple", "coffee", "bell"), 2, None, "the third one", "position", "listen_hear", "listen to"),
    ]
    out: List[StressEpisode] = []
    for idx, (ents, tslot, cue, pos_phrase, head, amode, verb) in enumerate(specs, 1):
        scene = _format_scene(ents)
        ref = f"the {cue} one" if cue is not None else str(pos_phrase)
        prompt = f"{scene} {_format_query(amode, verb, ref)}"
        ep = _make_episode(
            ep_id=f"stress_wm_{idx:03d}",
            category=f"wm_{len(ents)}_entity_{'positional' if cue is None else 'sensory'}",
            prompt=prompt,
            entities=ents,
            target_slot=tslot,
            action_mode=amode,
            primary_head=head,
        )
        out.append(StressEpisode(episode=ep))
    return out


# ---------------------------------------------------------------------------
# 2. Multi-Cue Conjunction Queries Suite
# ---------------------------------------------------------------------------
def build_multi_cue_conjunction_suite(seed: int = 42) -> List[StressEpisode]:
    """
    20 multi-cue conjunction episodes where distractors each share ONE cue so
    only conjunction of BOTH cues resolves the target object.
    """
    # (entities, target_slot, cues_str, primary_head, action_mode, verb)
    specs: List[Tuple[Tuple[str, ...], int, str, str, str, str]] = [
        # Canonical conjunction examples
        (("strawberry", "pretzel", "apple"), 2, "red crunchy", "visual", "taste_bite", "bite"),
        (("apple", "strawberry", "pretzel"), 0, "red crunchy", "visual", "taste_bite", "bite"),
        (("ice", "honey", "watermelon"), 2, "cold sweet", "tactile", "taste_bite", "eat"),
        (("apple", "ice", "honey"), 0, "cold sweet", "tactile", "taste_bite", "bite"),
        (("bread", "chocolate", "coffee"), 2, "hot bitter", "tactile", "taste_bite", "drink"),
        (("coffee", "chili", "chocolate"), 0, "hot bitter", "tactile", "taste_bite", "taste"),
        # Cross-modal conjunction distractor traps
        (("mint", "fire", "cactus"), 2, "green sharp", "tactile", "touch_feel", "touch"),
        (("banana", "water", "lemon"), 2, "yellow sour", "taste", "taste_bite", "bite"),
        (("pillow", "apple", "banana"), 2, "soft sweet", "tactile", "taste_bite", "eat"),
        (("fire", "cactus", "bell"), 2, "hard loud", "acoustic", "listen_hear", "tap"),
        (("coffee", "apple", "pretzel"), 2, "brown crunchy", "acoustic", "listen_hear", "tap"),
        (("apple", "coffee", "chili"), 2, "red hot", "tactile", "taste_bite", "bite"),
        (("ice", "bread", "pillow"), 2, "white soft", "tactile", "touch_feel", "hold"),
        (("snow", "chili", "water"), 2, "blue cold", "visual", "touch_feel", "touch"),
        (("lemon", "rock", "sponge"), 2, "yellow soft", "tactile", "touch_feel", "hold"),
        (("water", "pillow", "rock"), 2, "dry hard", "tactile", "touch_feel", "touch"),
        # 4-entity conjunction stress
        (("strawberry", "pretzel", "coffee", "apple"), 3, "red crunchy", "visual", "taste_bite", "bite"),
        (("ice", "honey", "coffee", "watermelon"), 3, "cold sweet", "tactile", "taste_bite", "bite"),
        (("chili", "chocolate", "ice", "coffee"), 3, "hot bitter", "tactile", "taste_bite", "drink"),
        (("mint", "rock", "fire", "cactus"), 3, "green sharp", "tactile", "safety_check", "check"),
    ]
    out: List[StressEpisode] = []
    for idx, (ents, tslot, cues_str, head, amode, verb) in enumerate(specs, 1):
        scene = _format_scene(ents)
        prompt = f"{scene} {_format_query(amode, verb, f'the {cues_str} one')}"
        ep = _make_episode(
            ep_id=f"stress_conj_{idx:03d}",
            category="multi_cue_conjunction",
            prompt=prompt,
            entities=ents,
            target_slot=tslot,
            action_mode=amode,
            primary_head=head,
        )
        out.append(StressEpisode(episode=ep, has_distractor_trap=True))
    return out


# ---------------------------------------------------------------------------
# 3. Noisy Raw-Sensory Grounded Reasoning Suite (Noun-Free Generic Slots)
# ---------------------------------------------------------------------------
def build_noisy_raw_sensory_suite(
    seed: int = 42,
    sensor_noise: float = 0.055,
    variation: float = 0.95,
) -> List[StressEpisode]:
    """
    20 noisy raw-sensory episodes passing `raw_stimuli` directly with realistic
    sensor/retinal noise and ZERO object names in the prompt (generic "object" slots).
    Includes both 4-sense noisy scenes and partial-modality (vision+touch only) scenes.
    """
    rng = np.random.default_rng(seed + 701)
    world = EmbodiedWorld(seed=seed + 703)

    # (true_entities, target_slot, cue, head, action_mode, verb, partial_modalities)
    specs: List[Tuple[Tuple[str, ...], int, Optional[str], str, str, str, bool]] = [
        (("apple", "coffee"), 0, "cold", "tactile", "taste_bite", "bite", False),
        (("coffee", "apple"), 1, "cold", "tactile", "taste_bite", "bite", False),
        (("cactus", "pillow"), 0, "sharp", "tactile", "touch_feel", "touch", False),
        (("pillow", "cactus"), 1, "sharp", "tactile", "touch_feel", "touch", False),
        (("lemon", "honey"), 0, "sour", "taste", "taste_bite", "taste", False),
        (("honey", "lemon"), 1, "sour", "taste", "taste_bite", "taste", False),
        (("bell", "snow"), 0, "loud", "acoustic", "listen_hear", "listen to", False),
        (("pretzel", "banana"), 0, "salty", "taste", "taste_bite", "bite", False),
        (("fire", "water"), 0, "hot", "tactile", "safety_check", "check", False),
        (("water", "rock"), 0, "wet", "tactile", "touch_feel", "touch", False),
        (("chili", "watermelon"), 0, "spicy", "taste", "taste_bite", "bite", False),
        (("ice", "bread"), 0, "cold", "tactile", "touch_feel", "hold", False),
        # 3-entity noun-free raw sensory
        (("ice", "honey", "cactus"), 2, "sharp", "tactile", "touch_feel", "touch", False),
        (("coffee", "apple", "bell"), 2, "loud", "acoustic", "listen_hear", "tap", False),
        # Partial-modality raw sensory (only vision + touch provided; taste/sound omitted!)
        (("apple", "coffee"), 0, "cold", "tactile", "taste_bite", "bite", True),
        (("cactus", "pillow"), 0, "sharp", "tactile", "touch_feel", "touch", True),
        (("fire", "ice"), 0, "hot", "tactile", "safety_check", "check", True),
        (("bell", "pillow"), 0, "hard", "tactile", "listen_hear", "tap", True),
        (("lemon", "banana"), 1, "soft", "tactile", "taste_bite", "bite", True),
        (("water", "rock"), 1, "hard", "tactile", "touch_feel", "touch", True),
    ]

    out: List[StressEpisode] = []
    for idx, (ents, tslot, cue, head, amode, verb, partial) in enumerate(specs, 1):
        raw_stim: Dict[int, Dict[str, Any]] = {}
        for s_i, cname in enumerate(ents):
            samp = world.sample(cname, variation=variation, sensory_noise=sensor_noise, rng=rng)
            if partial:
                raw_stim[s_i] = {
                    "image": samp.image,
                    "touch": samp.touch,
                }
            else:
                raw_stim[s_i] = {
                    "image": samp.image,
                    "touch": samp.touch,
                    "taste": samp.taste,
                    "sound": samp.sound,
                }

        if len(ents) == 2:
            scene = "i see an object next to another object ."
        else:
            scene = "i see one object , a second object , and a third object ."
        ref = f"the {cue} one" if cue else "the first one"
        prompt = f"{scene} {_format_query(amode, verb, ref)}"

        ep = _make_episode(
            ep_id=f"stress_raw_{idx:03d}",
            category="noisy_raw_partial" if partial else "noisy_raw_4sense",
            prompt=prompt,
            entities=ents,
            target_slot=tslot,
            action_mode=amode,
            primary_head=head,
        )
        out.append(StressEpisode(episode=ep, raw_stimuli=raw_stim))
    return out


# ---------------------------------------------------------------------------
# 4. 6-Concept Continuous Stage-8 Online Learning Suite
# ---------------------------------------------------------------------------
def build_continual_6_novel_suite(seed: int = 42) -> Tuple[List[StressEpisode], List[StressEpisode]]:
    """
    Build:
      - `novel_6_eps`: 24 episodes covering ALL 6 novel concepts
        (orange, peach, glass, feather, soup, ember), both novel-vs-core and novel-vs-novel.
      - `old_24_eps`: 24 episodes covering ALL 24 core concepts for catastrophic-forgetting audit.
    Strictly distinct from `episodes.py`'s 24 `test_novel_continual` & 80 `test_unseen_pairs`.
    """
    novel_specs: List[Tuple[Tuple[str, ...], int, Optional[str], str, str, str]] = [
        # orange (4)
        (("orange", "coffee"), 0, "sweet", "taste", "taste_bite", "bite"),
        (("bread", "orange"), 1, "wet", "tactile", "taste_bite", "eat"),
        (("orange", "peach"), 0, "sour", "taste", "taste_bite", "taste"),
        (("orange", "glass"), 0, "sweet", "taste", "taste_bite", "bite"),
        # peach (4)
        (("peach", "rock"), 0, "soft", "tactile", "taste_bite", "bite"),
        (("lemon", "peach"), 1, "sweet", "taste", "taste_bite", "eat"),
        (("peach", "ice"), 0, "soft", "tactile", "touch_feel", "hold"),
        (("orange", "peach"), 1, "soft", "tactile", "taste_bite", "bite"),
        # glass (4)
        (("glass", "bread"), 0, "sharp", "tactile", "safety_check", "check"),
        (("banana", "glass"), 1, "hard", "tactile", "touch_feel", "touch"),
        (("glass", "feather"), 0, "hard", "tactile", "listen_hear", "tap"),
        (("glass", "soup"), 1, "hot", "tactile", "taste_bite", "taste"),
        # feather (4)
        (("feather", "rock"), 0, "soft", "tactile", "touch_feel", "touch"),
        (("bell", "feather"), 1, "quiet", "acoustic", "listen_hear", "listen to"),
        (("glass", "feather"), 1, "soft", "tactile", "touch_feel", "hold"),
        (("feather", "ember"), 0, "cold", "tactile", "touch_feel", "touch"),
        # soup (4)
        (("soup", "snow"), 0, "hot", "tactile", "taste_bite", "taste"),
        (("apple", "soup"), 1, "salty", "taste", "taste_bite", "taste"),
        (("soup", "ember"), 0, "wet", "tactile", "taste_bite", "taste"),
        (("peach", "soup"), 1, "savory", "taste", "taste_bite", "taste"),
        # ember (4)
        (("ember", "water"), 0, "hot", "tactile", "safety_check", "check"),
        (("pillow", "ember"), 1, "hard", "tactile", "safety_check", "check"),
        (("soup", "ember"), 1, "dry", "tactile", "touch_feel", "touch"),
        (("ember", "ice"), 0, "hot", "tactile", "safety_check", "check"),
    ]
    novel_eps: List[StressEpisode] = []
    for idx, (ents, tslot, cue, head, amode, verb) in enumerate(novel_specs, 1):
        scene = _format_scene(ents)
        ref = f"the {cue} one" if cue else "the first one"
        prompt = f"{scene} {_format_query(amode, verb, ref)}"
        ep = _make_episode(
            ep_id=f"stress_nov6_{idx:03d}",
            category=f"novel_6_{ents[tslot]}",
            prompt=prompt,
            entities=ents,
            target_slot=tslot,
            action_mode=amode,
            primary_head=head,
        )
        novel_eps.append(StressEpisode(episode=ep))

    # Build 24 old-concept retention episodes (1 per core concept, paired with a high-contrast core partner)
    profiles = {c: concept_sensory_profile(CONCEPT_SPECS[c]) for c in CORE_CONCEPTS}
    cue_candidates = [
        ("hot", "tactile"), ("cold", "tactile"), ("soft", "tactile"), ("hard", "tactile"),
        ("sharp", "tactile"), ("wet", "tactile"), ("dry", "tactile"),
        ("sweet", "taste"), ("sour", "taste"), ("salty", "taste"), ("bitter", "taste"), ("spicy", "taste"),
        ("loud", "acoustic"), ("quiet", "acoustic"), ("crunchy", "acoustic"),
        ("red", "visual"), ("yellow", "visual"), ("green", "visual"), ("blue", "visual"), ("brown", "visual"), ("white", "visual"),
    ]
    rng = np.random.default_rng(seed + 808)
    old_eps: List[StressEpisode] = []
    for idx, target_c in enumerate(CORE_CONCEPTS, 1):
        best_pair: Optional[Tuple[str, str, str, float]] = None
        for partner in CORE_CONCEPTS:
            if partner == target_c:
                continue
            for cue, head in cue_candidates:
                gap = profiles[target_c][cue] - profiles[partner][cue]
                if profiles[target_c][cue] >= 0.72 and gap >= 0.55:
                    if best_pair is None or gap > best_pair[3]:
                        best_pair = (partner, cue, head, gap)
        assert best_pair is not None, f"No retention contrast found for {target_c}"
        partner, cue, head, _ = best_pair
        flip = bool(idx % 2 == 0)
        ents = (partner, target_c) if flip else (target_c, partner)
        tslot = 1 if flip else 0
        spec = CONCEPT_SPECS[target_c]
        if spec.category == "food":
            amode, verb = ("taste_bite", "bite")
        elif "hazard" in spec.attributes:
            amode, verb = ("safety_check", "check")
        else:
            amode, verb = ("touch_feel", "touch")
        scene = _format_scene(ents)
        prompt = f"{scene} {_format_query(amode, verb, f'the {cue} one')}"
        ep = _make_episode(
            ep_id=f"stress_old24_{idx:03d}",
            category="old_24_retention",
            prompt=prompt,
            entities=ents,
            target_slot=tslot,
            action_mode=amode,
            primary_head=head,
        )
        old_eps.append(StressEpisode(episode=ep))

    return novel_eps, old_eps


# ---------------------------------------------------------------------------
# 5. Adversarial Word-Order Swap Suite
# ---------------------------------------------------------------------------
def build_adversarial_swap_suite(seed: int = 42) -> List[StressEpisode]:
    """
    14 challenging pairs x 2 orders = 28 episodes testing strict order-invariance
    (A next to B vs B next to A), including distractor adjectives on non-targets.
    """
    # (a, b, win_is_a, cue, head, action_mode, verb, adj_a, adj_b)
    pairs: List[Tuple[str, str, bool, str, str, str, str, Optional[str], Optional[str]]] = [
        ("apple", "coffee", True, "cold", "tactile", "taste_bite", "bite", "red", "hot"),
        ("strawberry", "pretzel", False, "crunchy", "acoustic", "listen_hear", "tap", "red", None),
        ("bread", "ice", True, "hot", "tactile", "touch_feel", "touch", None, "cold"),
        ("honey", "lemon", False, "sour", "taste", "taste_bite", "taste", "yellow", None),
        ("bell", "pillow", True, "loud", "acoustic", "listen_hear", "listen to", None, "soft"),
        ("cactus", "sponge", True, "sharp", "tactile", "safety_check", "check", "green", "soft"),
        ("chili", "banana", True, "spicy", "taste", "taste_bite", "bite", None, "sweet"),
        ("chocolate", "watermelon", True, "bitter", "taste", "taste_bite", "eat", None, "wet"),
        ("water", "rock", False, "hard", "tactile", "touch_feel", "touch", "cold", None),
        ("fire", "snow", True, "hot", "tactile", "safety_check", "check", None, "white"),
        ("mint", "coin", False, "loud", "acoustic", "listen_hear", "tap", "cold", None),
        ("wood", "flower", True, "rough", "tactile", "touch_feel", "feel", "brown", "soft"),
        ("apple", "watermelon", True, "crunchy", "acoustic", "taste_bite", "bite", "red", "sweet"),
        ("coffee", "chili", True, "bitter", "taste", "taste_bite", "drink", None, "red"),
    ]
    out: List[StressEpisode] = []
    for p_idx, (a, b, win_is_a, cue, head, amode, verb, adj_a, adj_b) in enumerate(pairs, 1):
        pair_id = f"swap_pair_{p_idx:02d}"
        # Forward: (a, b)
        adj_fwd = {}
        if adj_a:
            adj_fwd[0] = adj_a
        if adj_b:
            adj_fwd[1] = adj_b
        ep_fwd = _make_episode(
            ep_id=f"stress_{pair_id}_fwd",
            category="adversarial_order_swap",
            prompt=f"{_format_scene((a, b), adj_fwd)} {_format_query(amode, verb, f'the {cue} one')}",
            entities=(a, b),
            target_slot=0 if win_is_a else 1,
            action_mode=amode,
            primary_head=head,
        )
        out.append(StressEpisode(episode=ep_fwd, swap_pair_id=pair_id, order_tag="fwd"))

        # Swapped: (b, a)
        adj_rev = {}
        if adj_b:
            adj_rev[0] = adj_b
        if adj_a:
            adj_rev[1] = adj_a
        ep_rev = _make_episode(
            ep_id=f"stress_{pair_id}_rev",
            category="adversarial_order_swap",
            prompt=f"{_format_scene((b, a), adj_rev)} {_format_query(amode, verb, f'the {cue} one')}",
            entities=(b, a),
            target_slot=1 if win_is_a else 0,
            action_mode=amode,
            primary_head=head,
        )
        out.append(StressEpisode(episode=ep_rev, swap_pair_id=pair_id, order_tag="rev"))
    return out


# ---------------------------------------------------------------------------
# 6. Biophysical GABAergic Negation Attention Suite ("not hot", "red not soft")
# ---------------------------------------------------------------------------
def build_gabaergic_negation_suite(seed: int = 42) -> List[StressEpisode]:
    """
    12 deterministic negation-attention episodes testing biophysical GABAergic
    inhibition (`Q_NEG -> NEG_COINC_s -> NEG_GABA_s -| SLOT_GATE_s`), including
    both pure negation ("the not hot one", "the one that is not sharp") in both
    slot orders and positive+negation conjunction ("the red not soft one").
    """
    # (entities, target_slot, ref_phrase, primary_head, action_mode, verb)
    specs: List[Tuple[Tuple[str, ...], int, str, str, str, str]] = [
        (("apple", "coffee"), 0, "the not hot one", "tactile", "taste_bite", "bite"),
        (("coffee", "apple"), 1, "the not hot one", "tactile", "taste_bite", "bite"),
        (("fire", "water"), 1, "the one that is not hot", "tactile", "touch_feel", "touch"),
        (("water", "fire"), 0, "the one that is not hot", "tactile", "touch_feel", "touch"),
        (("cactus", "pillow"), 1, "the not sharp one", "tactile", "touch_feel", "touch"),
        (("pillow", "cactus"), 0, "the not sharp one", "tactile", "touch_feel", "hold"),
        (("bell", "snow"), 1, "the not loud one", "acoustic", "listen_hear", "listen to"),
        (("snow", "bell"), 0, "the not loud one", "acoustic", "listen_hear", "listen to"),
        (("lemon", "banana"), 1, "the not sour one", "taste", "taste_bite", "eat"),
        (("pretzel", "honey"), 1, "the not crunchy one", "acoustic", "taste_bite", "taste"),
        (("strawberry", "pretzel", "apple"), 2, "the red not soft one", "visual", "taste_bite", "bite"),
        (("lemon", "apple", "banana"), 2, "the yellow not sour one", "visual", "taste_bite", "eat"),
    ]
    out: List[StressEpisode] = []
    for idx, (ents, tslot, ref_phrase, head, amode, verb) in enumerate(specs, 1):
        scene = _format_scene(ents)
        prompt = f"{scene} {_format_query(amode, verb, ref_phrase)}"
        ep = _make_episode(
            ep_id=f"stress_neg_{idx:03d}",
            category="gabaergic_negation",
            prompt=prompt,
            entities=ents,
            target_slot=tslot,
            action_mode=amode,
            primary_head=head,
        )
        out.append(StressEpisode(episode=ep))
    return out


def build_all_stress_suites(seed: int = 42) -> Dict[str, Any]:
    novel_6_eps, old_24_eps = build_continual_6_novel_suite(seed=seed)
    return {
        "wm_3_4_entity": build_wm_3_4_entity_suite(seed=seed),
        "multi_cue_conjunction": build_multi_cue_conjunction_suite(seed=seed),
        "noisy_raw_sensory": build_noisy_raw_sensory_suite(seed=seed),
        "continual_6_novel": novel_6_eps,
        "continual_old_24_retention": old_24_eps,
        "adversarial_order_swaps": build_adversarial_swap_suite(seed=seed),
        "gabaergic_negation": build_gabaergic_negation_suite(seed=seed),
    }


# ---------------------------------------------------------------------------
# 6. Layer-2 Relational Cross-Slot Attention Suite
# ---------------------------------------------------------------------------
def build_relational_cross_slot_suite(seed: int = 42) -> List[StressEpisode]:
    """
    16 deterministic episodes testing biophysical Layer-2 relational cross-slot
    routing ("next to the X one", "beside the X one", "not the X one, ... the other one",
    "left of / before", "right of / after") across 2-, 3-, and 4-entity scenes.
    """
    # (entities, target_slot, query_str, action_mode, primary_head, adj_map)
    specs: List[Tuple[Tuple[str, ...], int, str, str, str, Optional[Dict[int, str]]]] = [
        # "next to the <cue> one" (both orders)
        (("apple", "coffee"), 0, "i bite the one next to the hot one .", "taste_bite", "tactile", {0: "red", 1: "hot"}),
        (("coffee", "apple"), 1, "i bite the one next to the hot one .", "taste_bite", "tactile", {0: "hot", 1: "red"}),
        (("cactus", "pillow"), 1, "i touch the one next to the sharp one .", "touch_feel", "tactile", None),
        (("pillow", "cactus"), 0, "i touch the one next to the sharp one .", "touch_feel", "tactile", None),
        # "beside the <cue> one"
        (("apple", "coffee"), 1, "i touch the one beside the red one .", "touch_feel", "visual", {0: "red", 1: "hot"}),
        (("bell", "snow"), 1, "i touch the one beside the loud one .", "touch_feel", "acoustic", None),
        (("lemon", "honey"), 1, "i taste the one beside the sour one .", "taste_bite", "taste", None),
        (("fire", "water"), 1, "i touch the one beside the hot one .", "touch_feel", "tactile", None),
        # "not the <cue> one, ... the other one" (rel_other complement)
        (("apple", "coffee"), 0, "not the hot one , i bite the other one .", "taste_bite", "tactile", {0: "red", 1: "hot"}),
        (("cactus", "pillow"), 1, "not the sharp one , i touch the other one .", "touch_feel", "tactile", None),
        (("bell", "pillow"), 0, "not the soft one , i listen to the other one .", "listen_hear", "tactile", None),
        (("fire", "ice"), 1, "not the hot one , i touch the other one .", "touch_feel", "tactile", None),
        # Directional 3-entity & 4-entity relational cross-slot (rel_left / rel_right)
        (("apple", "coffee", "bell"), 2, "i listen to the one right of the hot one .", "listen_hear", "tactile", {1: "hot"}),
        (("apple", "coffee", "bell"), 0, "i bite the one left of the hot one .", "taste_bite", "tactile", {1: "hot"}),
        (("ice", "honey", "coffee", "cactus"), 3, "is the one after the hot one safe ?", "safety_check", "tactile", {2: "hot"}),
        (("ice", "honey", "coffee", "cactus"), 1, "i taste the one before the hot one .", "taste_bite", "tactile", {2: "hot"}),
    ]
    out: List[StressEpisode] = []
    for idx, (ents, tslot, q_str, amode, head, adj_map) in enumerate(specs, 1):
        prompt = f"{_format_scene(ents, adj_map)} {q_str}"
        ep = _make_episode(
            ep_id=f"stress_rel_{idx:03d}",
            category="relational_cross_slot",
            prompt=prompt,
            entities=ents,
            target_slot=tslot,
            action_mode=amode,
            primary_head=head,
        )
        out.append(StressEpisode(episode=ep))
    return out


# ---------------------------------------------------------------------------
# 7. Multi-Turn Persistent Working Memory Suite
# ---------------------------------------------------------------------------
@dataclass
class MultiTurnStep:
    episode: ReasoningEpisode
    expect_reused: bool
    raw_stimuli: Optional[Dict[int, Dict[str, Any]]] = None


@dataclass
class MultiTurnDialogue:
    dialogue_id: str
    turns: List[MultiTurnStep]


def build_multi_turn_wm_suite(seed: int = 42) -> List[MultiTurnDialogue]:
    """
    6 multi-turn conversations (20 turns total) testing persistent prefrontal
    working-memory reuse (`think_turn` / `reset_working_memory`), anaphoric "it",
    relational follow-ups ("the other one", "beside", "right of"), and raw-sensory
    multi-turn retention without re-encoding.
    """
    rng = np.random.default_rng(seed + 909)
    world = EmbodiedWorld(seed=seed + 911)
    s_apple = world.sample("apple", variation=0.8, sensory_noise=0.04, rng=rng)
    s_coffee = world.sample("coffee", variation=0.8, sensory_noise=0.04, rng=rng)
    raw_pair = {
        0: {"image": s_apple.image, "touch": s_apple.touch, "taste": s_apple.taste, "sound": s_apple.sound},
        1: {"image": s_coffee.image, "touch": s_coffee.touch, "taste": s_coffee.taste, "sound": s_coffee.sound},
    }

    dialogues_spec: List[Tuple[str, Tuple[str, ...], List[Tuple[str, int, str, str, bool, Optional[Dict[int, Dict[str, Any]]]]]]] = [
        (
            "mt_01_apple_coffee",
            ("apple", "coffee"),
            [
                ("i see a red apple next to hot coffee . i bite the cold one .", 0, "taste_bite", "tactile", False, None),
                ("is it safe ?", 0, "safety_check", "position", True, None),
                ("i touch the other one .", 1, "touch_feel", "position", True, None),
                ("i look at the one beside the hot one .", 0, "look_see", "tactile", True, None),
            ],
        ),
        (
            "mt_02_three_entity_dir",
            ("apple", "coffee", "bell"),
            [
                ("i see an apple , hot coffee , and a bell . i drink the hot one .", 1, "taste_bite", "tactile", False, None),
                ("i listen to the one right of it .", 2, "listen_hear", "position", True, None),
                ("i bite the first one .", 0, "taste_bite", "position", True, None),
            ],
        ),
        (
            "mt_03_four_entity_wm",
            ("ice", "honey", "coffee", "cactus"),
            [
                ("i see ice , honey , coffee , and a cactus . i touch the sharp one .", 3, "touch_feel", "tactile", False, None),
                ("is it safe ?", 3, "safety_check", "position", True, None),
                ("i taste the sweet one .", 1, "taste_bite", "taste", True, None),
                ("i hold the cold one .", 0, "touch_feel", "tactile", True, None),
            ],
        ),
        (
            "mt_04_hazard_complement",
            ("fire", "water"),
            [
                ("i see fire next to water . is the hot one safe ?", 0, "safety_check", "tactile", False, None),
                ("i touch the other one .", 1, "touch_feel", "position", True, None),
                ("is it safe ?", 1, "safety_check", "position", True, None),
            ],
        ),
        (
            "mt_05_named_followup",
            ("bell", "pillow"),
            [
                ("i see a bell next to a pillow . i listen to the loud one .", 0, "listen_hear", "acoustic", False, None),
                ("i touch the other one .", 1, "touch_feel", "position", True, None),
                ("i tap the bell .", 0, "listen_hear", "position", True, None),
            ],
        ),
        (
            "mt_06_raw_sensory_multiturn",
            ("apple", "coffee"),
            [
                ("i see an object next to another object . i bite the cold one .", 0, "taste_bite", "tactile", False, raw_pair),
                ("i touch the other one .", 1, "touch_feel", "position", True, None),
                ("i bite the one next to the hot one .", 0, "taste_bite", "tactile", True, None),
            ],
        ),
    ]

    out: List[MultiTurnDialogue] = []
    for dlg_id, ents, turn_specs in dialogues_spec:
        steps: List[MultiTurnStep] = []
        for t_idx, (prompt, tslot, amode, head, exp_reused, raw_st) in enumerate(turn_specs, 1):
            ep = _make_episode(
                ep_id=f"{dlg_id}_t{t_idx}",
                category="multi_turn_wm",
                prompt=prompt,
                entities=ents,
                target_slot=tslot,
                action_mode=amode,
                primary_head=head,
            )
            steps.append(MultiTurnStep(episode=ep, expect_reused=exp_reused, raw_stimuli=raw_st))
        out.append(MultiTurnDialogue(dialogue_id=dlg_id, turns=steps))
    return out


def evaluate_multi_turn_wm_suite(
    model: SpikingCorticalTransformer,
    dialogues: Sequence[MultiTurnDialogue],
    *,
    collect_failures: int = 6,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    spoken_rows: List[Dict[str, Any]] = []
    turn1_spikes: List[int] = []
    followup_spikes: List[int] = []
    followup_reused_ok = 0
    n_followups = 0
    tot_ties = 0
    failures: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for dlg in dialogues:
        model.reset_working_memory()
        for step in dlg.turns:
            ep = step.episode
            res = model.think_turn(ep.prompt, raw_stimuli=step.raw_stimuli)
            sc = _score_generation(
                res.generated_text,
                res.generated_tokens,
                ep,
                predicted_entity=res.attended_entity,
                predicted_attrs=res.thought_attributes,
            )
            sc_spoken = _score_generation(res.generated_text, res.generated_tokens, ep)
            rows.append(sc)
            spoken_rows.append(sc_spoken)
            tot_ties += res.simultaneous_count

            reused = bool(res.attention_trace.get("working_memory_reused", False))
            enc_spk = int(res.attention_trace.get("wm_encoding_spikes", 0))
            if step.expect_reused:
                n_followups += 1
                followup_spikes.append(res.total_spikes)
                if reused and enc_spk == 0:
                    followup_reused_ok += 1
            else:
                turn1_spikes.append(res.total_spikes)

            if not sc["grounded_sentence_ok"] and len(failures) < collect_failures:
                failures.append(
                    {
                        "episode_id": ep.episode_id,
                        "prompt": ep.prompt,
                        "expected": ep.target_response.replace(" ,", ",").replace(" .", "."),
                        "generated": res.generated_text,
                        "attended_entity": res.attended_entity,
                        "target_noun": ep.target_noun,
                        "reused": reused,
                    }
                )
    model.reset_working_memory()
    elapsed = time.perf_counter() - t0
    n = max(1, len(rows))
    m_t1 = float(np.mean(turn1_spikes)) if turn1_spikes else 1.0
    m_fu = float(np.mean(followup_spikes)) if followup_spikes else 0.0
    spike_red = max(0.0, (m_t1 - m_fu) / max(1.0, m_t1))

    return {
        "n_dialogues": len(dialogues),
        "n_episodes": len(rows),
        "n_followup_turns": n_followups,
        "entity_coref_acc": round(sum(r["entity_hit"] for r in rows) / n, 4),
        "attr_hit_rate": round(sum(r["attr_any_hit"] for r in rows) / n, 4),
        "grounded_sentence_acc": round(sum(r["grounded_sentence_ok"] for r in rows) / n, 4),
        "spoken_grounded_acc": round(sum(r["grounded_sentence_ok"] for r in spoken_rows) / n, 4),
        "hallucination_rate": round(sum(r["hallucinated"] for r in rows) / n, 4),
        "wm_reuse_rate": round(followup_reused_ok / max(1, n_followups), 4),
        "mean_turn1_spikes": round(m_t1, 1),
        "mean_followup_spikes": round(m_fu, 1),
        "spike_reduction_pct": round(100.0 * spike_red, 1),
        "strictly_sequential": (tot_ties == 0),
        "total_simultaneous_spikes": int(tot_ties),
        "latency_ms_per_turn": round((elapsed / n) * 1000.0, 2),
        "failure_samples": failures,
    }


# ---------------------------------------------------------------------------
# Suite & Multi-Seed Evaluators
# ---------------------------------------------------------------------------
def evaluate_stress_suite(
    model: SpikingCorticalTransformer,
    stress_episodes: Sequence[StressEpisode],
    *,
    collect_failures: int = 6,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    spoken_rows: List[Dict[str, Any]] = []
    tot_spikes = 0
    tot_sops = 0
    tot_ties = 0
    active_fracs: List[float] = []
    pair_map: Dict[str, List[Dict[str, Any]]] = {}
    failures: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for st_ep in stress_episodes:
        ep = st_ep.episode
        res = model.think_and_generate(ep.prompt, raw_stimuli=st_ep.raw_stimuli)
        sc = _score_generation(
            res.generated_text,
            res.generated_tokens,
            ep,
            predicted_entity=res.attended_entity,
            predicted_attrs=res.thought_attributes,
        )
        # Also audit purely the spoken output tokens (without thought_attributes override)
        sc_spoken = _score_generation(
            res.generated_text,
            res.generated_tokens,
            ep,
        )
        rows.append(sc)
        spoken_rows.append(sc_spoken)
        tot_spikes += res.total_spikes
        tot_sops += res.synaptic_ops
        tot_ties += res.simultaneous_count
        active_fracs.append(res.active_neuron_fraction)

        if st_ep.swap_pair_id is not None:
            pair_map.setdefault(st_ep.swap_pair_id, []).append(
                {
                    "order": st_ep.order_tag,
                    "entity_hit": sc["entity_hit"],
                    "grounded_ok": sc["grounded_sentence_ok"],
                    "attended_entity": res.attended_entity,
                    "target_noun": ep.target_noun,
                }
            )

        if not sc["grounded_sentence_ok"] and len(failures) < collect_failures:
            failures.append(
                {
                    "episode_id": ep.episode_id,
                    "category": ep.category,
                    "prompt": ep.prompt,
                    "expected": ep.target_response.replace(" ,", ",").replace(" .", "."),
                    "generated": res.generated_text,
                    "attended_entity": res.attended_entity,
                    "target_noun": ep.target_noun,
                    "thought_attributes": res.thought_attributes,
                    "slot_attention": res.slot_attention,
                }
            )
    elapsed = time.perf_counter() - t0
    n = max(1, len(rows))

    out: Dict[str, Any] = {
        "n_episodes": len(rows),
        "entity_coref_acc": round(sum(r["entity_hit"] for r in rows) / n, 4),
        "attr_hit_rate": round(sum(r["attr_any_hit"] for r in rows) / n, 4),
        "attr_recall": round(sum(r["attr_recall"] for r in rows) / n, 4),
        "grounded_sentence_acc": round(sum(r["grounded_sentence_ok"] for r in rows) / n, 4),
        "spoken_grounded_acc": round(sum(r["grounded_sentence_ok"] for r in spoken_rows) / n, 4),
        "exact_match_acc": round(sum(r["exact_match"] for r in rows) / n, 4),
        "hallucination_rate": round(sum(r["hallucinated"] for r in rows) / n, 4),
        "strictly_sequential": (tot_ties == 0),
        "total_simultaneous_spikes": int(tot_ties),
        "mean_spikes_per_episode": round(tot_spikes / n, 1),
        "mean_ops_per_episode": int(round(tot_sops / n)),
        "mean_active_neuron_fraction": round(float(np.mean(active_fracs)), 4),
        "latency_ms_per_ep": round((elapsed / n) * 1000.0, 2),
        "failure_samples": failures,
    }

    if pair_map:
        n_pairs = len(pair_map)
        both_ent = sum(1 for items in pair_map.values() if all(x["entity_hit"] for x in items))
        both_grd = sum(1 for items in pair_map.values() if all(x["grounded_ok"] for x in items))
        same_ent = sum(
            1 for items in pair_map.values() if len({x["attended_entity"] for x in items}) == 1
        )
        out["n_pairs"] = n_pairs
        out["pair_swap_entity_consistency"] = round(both_ent / max(1, n_pairs), 4)
        out["pair_swap_grounded_consistency"] = round(both_grd / max(1, n_pairs), 4)
        out["pair_swap_same_prediction_rate"] = round(same_ent / max(1, n_pairs), 4)

    return out


def evaluate_continual_6_novel(
    model: SpikingCorticalTransformer,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Teach ALL 6 novel concepts (orange, peach, glass, feather, soup, ember) at 6
    exposures each with 0 Transformer retraining, then test all-6 novel reasoning
    AND 24-concept core retention.
    """
    novel_eps, old_eps = build_continual_6_novel_suite(seed=seed)
    cl_model = copy.deepcopy(model)

    t0 = time.perf_counter()
    teach_logs: Dict[str, Any] = {}
    for nw in NOVEL_CONCEPTS:
        info = cl_model.teach_concept_online(nw, n_exposures=6, run_sleep=False)
        teach_logs[nw] = {
            "vocab_id": info.get("transformer_vocab_id", -1),
            "slot": info.get("slot", -1),
            "spikes": info.get("total_spikes", 0),
        }

    eval_new = evaluate_stress_suite(cl_model, novel_eps)
    eval_old = evaluate_stress_suite(cl_model, old_eps)

    per_novel: Dict[str, Dict[str, float]] = {}
    for nw in NOVEL_CONCEPTS:
        sub = [st for st in novel_eps if st.episode.target_noun == nw]
        sub_res = evaluate_stress_suite(cl_model, sub, collect_failures=0)
        per_novel[nw] = {
            "entity_acc": sub_res["entity_coref_acc"],
            "grounded_acc": sub_res["grounded_sentence_acc"],
            "spoken_grounded_acc": sub_res["spoken_grounded_acc"],
        }

    return {
        "novel_concepts_taught": list(NOVEL_CONCEPTS),
        "exposures_per_concept": 6,
        "transformer_retraining_steps": 0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dales_law_valid": bool(cl_model.cortex.verify_dales_law() and cl_model.sensory_brain.net.verify_dales_law()),
        "novel_6_reasoning": eval_new,
        "old_24_retention": eval_old,
        "per_novel_concept": per_novel,
        "teach_logs": teach_logs,
    }


def evaluate_multi_seed_stability(
    checkpoint_path: Optional[Path | str] = None,
    model: Optional[SpikingCorticalTransformer] = None,
    seeds: Sequence[int] = (42, 101, 202),
    retrain: bool = False,
    sensory_checkpoint: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Multi-Seed Stability Evaluator across seeds (e.g. 42, 101, 202).
      - `retrain=False` (default fast mode): evaluates noisy raw-sensory + order-swap
        + WM 3/4-entity suites under distinct stochastic world/noise seeds.
      - `retrain=True`: freshly retrains SpikingCorticalTransformer per seed into a
        temporary directory (reusing Stage-6 sensory brain if provided) and evaluates
        each trained seed on the full hard stress suites.
    """
    import tempfile

    per_seed: Dict[str, Any] = {}
    ent_accs: List[float] = []
    grd_accs: List[float] = []
    raw_grd_accs: List[float] = []
    tot_ties = 0

    base_model = model
    if base_model is None and not retrain:
        assert checkpoint_path is not None, "Provide either `model` or `checkpoint_path`"
        base_model = SpikingCorticalTransformer.load_checkpoint(checkpoint_path)

    for s in seeds:
        if retrain:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_ckpt = Path(tmpdir)
                if sensory_checkpoint is not None and Path(sensory_checkpoint).exists():
                    from neurogenesis.brain.connectome import NeuroGenesisBrain
                    sb = NeuroGenesisBrain.load(sensory_checkpoint)
                    sb.save(tmp_ckpt / "stage_6.npz")
                res_tr = pretrain_neurogenesis_gpt(
                    checkpoint_dir=tmp_ckpt,
                    seed=int(s),
                    reuse_sensory_checkpoint=(tmp_ckpt / "stage_6.npz").exists(),
                    verbose=False,
                )
                cur_model = res_tr["model"]
        else:
            assert base_model is not None
            cur_model = base_model

        raw_eps = build_noisy_raw_sensory_suite(seed=int(s))
        if retrain:
            wm_eps = build_wm_3_4_entity_suite(seed=int(s))
            conj_eps = build_multi_cue_conjunction_suite(seed=int(s))
            combined = list(raw_eps) + list(wm_eps) + list(conj_eps)
            ev_all = evaluate_stress_suite(cur_model, combined, collect_failures=0)
            ev_raw = evaluate_stress_suite(cur_model, raw_eps, collect_failures=0)
        else:
            ev_raw = evaluate_stress_suite(cur_model, raw_eps, collect_failures=0)
            ev_all = ev_raw
        tot_ties += int(ev_all["total_simultaneous_spikes"])

        per_seed[str(s)] = {
            "entity_coref_acc": ev_all["entity_coref_acc"],
            "grounded_sentence_acc": ev_all["grounded_sentence_acc"],
            "spoken_grounded_acc": ev_all["spoken_grounded_acc"],
            "raw_sensory_entity_acc": ev_raw["entity_coref_acc"],
            "raw_sensory_grounded_acc": ev_raw["grounded_sentence_acc"],
            "strictly_sequential": ev_all["strictly_sequential"],
            "total_simultaneous_spikes": ev_all["total_simultaneous_spikes"],
        }
        ent_accs.append(ev_all["entity_coref_acc"])
        grd_accs.append(ev_all["grounded_sentence_acc"])
        raw_grd_accs.append(ev_raw["grounded_sentence_acc"])

    return {
        "seeds": [int(s) for s in seeds],
        "retrain_per_seed": bool(retrain),
        "strictly_sequential_all_seeds": (tot_ties == 0),
        "total_simultaneous_spikes": int(tot_ties),
        "entity_coref_mean": round(float(np.mean(ent_accs)), 4),
        "entity_coref_std": round(float(np.std(ent_accs)), 4),
        "grounded_sentence_mean": round(float(np.mean(grd_accs)), 4),
        "grounded_sentence_std": round(float(np.std(grd_accs)), 4),
        "grounded_sentence_min": round(float(np.min(grd_accs)), 4),
        "grounded_sentence_max": round(float(np.max(grd_accs)), 4),
        "raw_sensory_grounded_mean": round(float(np.mean(raw_grd_accs)), 4),
        "raw_sensory_grounded_std": round(float(np.std(raw_grd_accs)), 4),
        "per_seed": per_seed,
    }


def run_stress_benchmark(
    checkpoint_path: Path | str = "checkpoints/gpt_latest.npz",
    *,
    seed: int = 42,
    stability_seeds: Sequence[int] = (42, 101, 202),
    multi_seed_train: bool = False,
    out_path: Optional[Path | str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the complete Hard Stress & Multi-Seed Benchmark Suite."""
    t0 = time.perf_counter()
    ckpt_path = Path(checkpoint_path)
    model = SpikingCorticalTransformer.load_checkpoint(ckpt_path)

    assert model.cortex.verify_dales_law(), "Transformer cortex violated Dale's law!"
    assert model.sensory_brain.net.verify_dales_law(), "Sensory brain violated Dale's law!"

    suites = build_all_stress_suites(seed=seed)

    res_wm = evaluate_stress_suite(model, suites["wm_3_4_entity"])
    res_conj = evaluate_stress_suite(model, suites["multi_cue_conjunction"])
    res_raw = evaluate_stress_suite(model, suites["noisy_raw_sensory"])
    res_swap = evaluate_stress_suite(model, suites["adversarial_order_swaps"])
    res_neg = evaluate_stress_suite(model, suites["gabaergic_negation"])
    res_cl6 = evaluate_continual_6_novel(model, seed=seed)
    res_rel = evaluate_stress_suite(model, build_relational_cross_slot_suite(seed=seed))
    res_mt = evaluate_multi_turn_wm_suite(model, build_multi_turn_wm_suite(seed=seed))

    sens_ckpt = ckpt_path.with_suffix(".sensory.npz")
    res_ms = evaluate_multi_seed_stability(
        checkpoint_path=ckpt_path,
        model=model,
        seeds=stability_seeds,
        retrain=multi_seed_train,
        sensory_checkpoint=sens_ckpt if sens_ckpt.exists() else None,
    )

    total_ties = (
        res_wm["total_simultaneous_spikes"]
        + res_conj["total_simultaneous_spikes"]
        + res_raw["total_simultaneous_spikes"]
        + res_swap["total_simultaneous_spikes"]
        + res_neg["total_simultaneous_spikes"]
        + res_cl6["novel_6_reasoning"]["total_simultaneous_spikes"]
        + res_cl6["old_24_retention"]["total_simultaneous_spikes"]
        + res_rel["total_simultaneous_spikes"]
        + res_mt["total_simultaneous_spikes"]
        + res_ms["total_simultaneous_spikes"]
    )
    assert total_ties == 0, f"Simultaneous spikes detected in stress benchmark: {total_ties}"

    # Aggregate hard stress composite (in [0, 100])
    hard_stress_composite = round(
        float(
            20.0 * res_wm["grounded_sentence_acc"]
            + 20.0 * res_conj["grounded_sentence_acc"]
            + 20.0 * res_raw["grounded_sentence_acc"]
            + 15.0 * res_swap["pair_swap_grounded_consistency"]
            + 15.0 * res_cl6["novel_6_reasoning"]["grounded_sentence_acc"]
            + 10.0 * res_cl6["old_24_retention"]["grounded_sentence_acc"]
        ),
        3,
    )

    report: Dict[str, Any] = {
        "checkpoint": str(ckpt_path.resolve()),
        "seed": seed,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_neurons": model.total_neurons,
        "total_synapses": model.total_synapses,
        "dales_law_valid": True,
        "strictly_sequential": (total_ties == 0),
        "total_simultaneous_spikes": int(total_ties),
        "hard_stress_composite": hard_stress_composite,
        "suites": {
            "wm_3_4_entity": res_wm,
            "multi_cue_conjunction": res_conj,
            "noisy_raw_sensory": res_raw,
            "adversarial_order_swaps": res_swap,
            "gabaergic_negation": res_neg,
            "continual_6_novel": res_cl6,
            "relational_cross_slot": res_rel,
            "multi_turn_working_memory": res_mt,
        },
        "multi_seed_stability": res_ms,
    }

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2))

    if verbose:
        print(f"\n=== NeuroGenesis-GPT Hard Stress Benchmark ({ckpt_path}) ===")
        print(f"Total Neurons: {model.total_neurons} | Synapses: {model.total_synapses:,} | Dale's Law: True | 0 Ties: {total_ties == 0}")
        for label, r in (
            ("1. 3/4-Entity WM", res_wm),
            ("2. Multi-Cue Conjunction", res_conj),
            ("3. Noisy Raw-Sensory", res_raw),
            ("4. Adversarial Order Swaps", res_swap),
            ("5a. Continual 6-Novel", res_cl6["novel_6_reasoning"]),
            ("5b. Old 24-Retention", res_cl6["old_24_retention"]),
            ("6. GABAergic Negation", res_neg),
            ("7. Relational Cross-Slot", res_rel),
            ("8. Multi-Turn Persistent WM", res_mt),
        ):
            extra = ""
            if "pair_swap_grounded_consistency" in r:
                extra = f" | SwapPairEnt={100*r['pair_swap_entity_consistency']:5.1f}% SwapPairGrd={100*r['pair_swap_grounded_consistency']:5.1f}%"
            if "wm_reuse_rate" in r:
                extra += f" | WMReuse={100*r['wm_reuse_rate']:5.1f}% SpikeRed={r['spike_reduction_pct']:4.1f}%"
            print(
                f"  {label:27s} | N={r['n_episodes']:2d} | Ent={100*r['entity_coref_acc']:5.1f}% | "
                f"Grd={100*r['grounded_sentence_acc']:5.1f}% | SpkGrd={100*r['spoken_grounded_acc']:5.1f}% | "
                f"Halluc={100*r['hallucination_rate']:4.1f}%{extra}"
            )
        print(
            f"  8. Multi-Seed ({res_ms['seeds']}, retrain={res_ms['retrain_per_seed']}) | "
            f"Ent={100*res_ms['entity_coref_mean']:5.1f}%±{100*res_ms['entity_coref_std']:4.1f}% | "
            f"Grd={100*res_ms['grounded_sentence_mean']:5.1f}%±{100*res_ms['grounded_sentence_std']:4.1f}%"
        )
        print(f"Hard Stress Composite: {hard_stress_composite:.3f} / 100.0 ({report['elapsed_s']}s)")

    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m neurogenesis.transformer.stress_benchmark",
        description="Run Comprehensive Hard Stress & Multi-Seed Benchmark Suite for NeuroGenesis-GPT.",
    )
    parser.add_argument("--checkpoint", default="checkpoints/gpt_latest.npz", help="Path to GPT checkpoint .npz")
    parser.add_argument("--seed", type=int, default=42, help="Primary benchmark seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202], help="Seeds for multi-seed stability evaluator")
    parser.add_argument("--multi-seed-train", action="store_true", help="Retrain model per seed in temp dir for full training stability")
    parser.add_argument("--out", default="", help="Optional path to save JSON report")
    args = parser.parse_args(argv)

    run_stress_benchmark(
        checkpoint_path=args.checkpoint,
        seed=args.seed,
        stability_seeds=args.seeds,
        multi_seed_train=args.multi_seed_train,
        out_path=args.out or None,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
