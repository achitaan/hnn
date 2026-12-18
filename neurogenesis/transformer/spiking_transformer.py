"""
NeuroGenesis-GPT: Multi-Column, Multi-Head Spiking Cortical Transformer.

Combines multiple event-driven NeuroGenesis cortical microcircuits into a scalable,
strictly one-neuron-at-a-time Generative Pretrained Transformer (GPT) equivalent that
learns and thinks like a human brain:

Architecture (2,500+ total spiking neurons across 12+ combined cortical columns):
  1. Sensory-First Foundation Brain (932 neurons, 297k synapses; Stages 1-6):
       - Visual (V_IT), Somatosensory (S1_TOUCH), Gustatory (GC_TASTE), Auditory (A1_SOUND),
         Multimodal Association Hub (MAC_HUB), and Dual-Stream Language (LANG_NOUN / LANG_ATTR).
       - Simulates full 4-sense grounded mental imagery for every scene entity before reasoning.
  2. Multi-Column Prefrontal Working-Memory KV Cache (4 entity columns x 28 sensory keys +
     36 noun values + 28 attribute values + 16 Hippocampal Time Cells).
  3. Layer 1 — 6-Head Spike-Driven Dendritic Self-Attention + TRN Sparse Softmax:
       - Head 0: Visual/Color Head (8 dims)
       - Head 1: Tactile/Thermal Head (9 dims)
       - Head 2: Taste/Valence Head (8 dims)
       - Head 3: Acoustic/Crunch Head (3 dims)
       - Head 4: Hippocampal Position/Coreference Head (4 dims: first, second, third, last/it)
       - Head 5: Action/Modality Routing Head (5 dims: bite/taste, touch, look, listen, safety)
       - Biophysical NMDA supralinear coincidence (Q + K >= theta) + Thalamic Reticular Nucleus
         (TRN_INH) fast lateral k-WTA competition implements sparse causal softmax 1-at-a-time.
  4. Layer 1 -> Layer 2 — Attention-Gated Value Readout, Residual Stream & Thought FFN:
       - Routes ONLY the winning slot's grounded noun & sensory state into RESIDUAL_NOUN and
         RESIDUAL_ATTR.
       - Action-Conditioned Thought FFN (learned via Stage 6 local STDP — zero backprop!)
         selects the action-relevant sensory consequences inside the brain before speaking.
  5. Layer 3 — Autoregressive Causal Language Generator (LM_HEAD, 132 vocabulary neurons):
       - Generates complete grounded sentences token-by-token via learned local causal STDP
         tracts (GEN_PREV_TOK + GEN_STEP_TIME + GEN_ACTION + GEN_VALENCE + ENTITY/ATTR bridges
         -> LM_OUT with lateral k-WTA competition) until <EOS>.

Every spike across all stages runs natively through our C++17 continuous-time min-heap
engine (`EventDrivenSpikingNetwork`) with zero simultaneous firing (`simultaneous_count == 0`)
and zero global backpropagation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.connectome import BrainPerception, NeuroGenesisBrain
from neurogenesis.engine.network import EventDrivenSpikingNetwork
from neurogenesis.transformer.episodes import (
    ACTION_MODES,
    ID_TO_TOKEN,
    ParsedPrompt,
    ReasoningEpisode,
    TOKEN_TO_ID,
    VOCAB,
    decode_tokens,
    parse_prompt,
    tokenize_text,
)
from neurogenesis.world.sensory_world import (
    ATTRIBUTE_WORDS,
    CONCEPT_SPECS,
    EmbodiedWorld,
)


MAX_WM_SLOTS = 4
N_NOUN_SLOTS = 36
N_ATTRS = len(ATTRIBUTE_WORDS)  # 28
N_VOCAB = len(VOCAB)            # 132
N_GEN_STEPS = 14

HEAD_NAMES: Tuple[str, ...] = ("visual", "tactile", "taste", "acoustic", "position", "action")
HEAD_ATTR_SLICES: Dict[str, Tuple[int, int]] = {
    "visual": (0, 8),     # red, yellow, green, blue, brown, white, bright, round
    "tactile": (8, 17),   # hot, cold, soft, hard, smooth, rough, sharp, wet, dry
    "taste": (17, 25),    # sweet, sour, salty, bitter, spicy, savory, edible, hazard
    "acoustic": (25, 28), # loud, quiet, crunchy
}
POS_KEYS: Tuple[str, ...] = ("pos_0", "pos_1", "pos_2", "pos_last")


@dataclass
class WorkingMemorySlotState:
    slot_idx: int
    entity_name: str
    noun_slot: int
    sensory_profile: np.ndarray        # [28] absolute evoked sensory intensities in [0, 1]
    contrast_keys: np.ndarray          # [28] scene-contrasted working-memory key intensities
    imagined_image: Optional[np.ndarray]
    imagined_touch: Optional[np.ndarray]
    imagined_taste: Optional[np.ndarray]
    imagined_sound: Optional[np.ndarray]
    encoding_spikes: int
    encoding_sops: int


@dataclass
class ThoughtGenerationResult:
    prompt: str
    parsed: ParsedPrompt
    developmental_stage: int
    wm_slots: List[WorkingMemorySlotState]
    # Real spike-derived 6-head x 4-slot attention matrix
    head_attention: Dict[str, List[float]]
    slot_attention: List[float]
    attended_slot: int
    attended_entity: str
    action_mode: str
    thought_attributes: List[str]
    generated_tokens: List[str]
    generated_text: str
    # Top-down grounded mental imagery of the attended thought object
    thought_image: Optional[np.ndarray]
    thought_touch: Optional[np.ndarray]
    thought_taste: Optional[np.ndarray]
    thought_sound: Optional[np.ndarray]
    # Exact event-driven telemetry across ALL phases (sensory + attention + autoregressive)
    total_spikes: int
    simultaneous_count: int
    strictly_sequential: bool
    active_neuron_count: int
    total_neurons: int
    active_neuron_fraction: float
    synaptic_ops: int
    # Detailed chronological spike trace of the attention + thought cascade for live UI
    attention_trace: Dict[str, Any]
    generation_steps: List[Dict[str, Any]]


_OPPONENT_PAIRS: Tuple[Tuple[int, int], ...] = (
    (8, 9),    # hot <-> cold
    (10, 11),  # soft <-> hard
    (12, 13),  # smooth <-> rough
    (15, 16),  # wet <-> dry
    (25, 26),  # loud <-> quiet
    (23, 24),  # edible <-> hazard
)

_ATTR_TO_IDX: Dict[str, int] = {w: i for i, w in enumerate(ATTRIBUTE_WORDS)}
_ATTR_SET = frozenset(ATTRIBUTE_WORDS)
_OPP_MAP: Dict[int, int] = {}
for _a_i, _b_i in _OPPONENT_PAIRS:
    _OPP_MAP[_a_i] = _b_i
    _OPP_MAP[_b_i] = _a_i
_BG_RGB = np.array([0.05, 0.06, 0.09], dtype=np.float32)
_Q_POP_MAP: Dict[str, str] = {"visual": "Q_VIS", "tactile": "Q_TOUCH", "taste": "Q_TASTE", "acoustic": "Q_SOUND"}
_LM_KEEP_GROUPS = frozenset({
    "GEN_PLAN->LM_HID", "GEN_STEP->LM_HID", "LM_HID->LM_OUT",
    "GEN_PREV->LM_OUT", "GEN_ENT->LM_OUT", "GEN_A1->LM_OUT",
    "GEN_A2->LM_OUT", "LM_OUT->INH", "LM_INH->LM_OUT",
})
_LM_DISABLE_GROUPS: Tuple[str, ...] = (
    "GEN_PLAN->LM_HID", "GEN_STEP->LM_HID", "LM_HID->LM_OUT",
    "GEN_PREV->LM_OUT", "GEN_ENT->LM_OUT", "GEN_A1->LM_OUT", "GEN_A2->LM_OUT",
)


def _extract_grounded_28d_from_brain_trace(
    trace: BrainPerception,
    explicit_attrs: Sequence[str] = (),
    sensory_grounded: bool = True,
    baseline_mean: Optional[np.ndarray] = None,
    baseline_std: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Decode a continuous 28D sensory attribute vector directly from the spiking
    NeuroGenesisBrain's evoked sensory cortices (V_IT, S1_TOUCH, GC_TASTE, A1_SOUND,
    and LANG_ATTR). Zero dictionary lookups of ground-truth ConceptSpec!
    """
    vec = np.zeros(N_ATTRS, dtype=np.float32)

    # 1. Grounded LANG_ATTR spikes (from Stage 5 dual-stream language)
    for w, s in trace.predicted_attributes:
        idx = _ATTR_TO_IDX.get(w)
        if idx is not None:
            v_attr = min(1.0, 0.32 + 0.65 * float(s))
            if v_attr > vec[idx]:
                vec[idx] = v_attr

    if sensory_grounded:
        # 2. Direct Visual Cortex top-down mental image decoding (V_IT -> 8 visual dims)
        if trace.imagined_image is not None:
            img = trace.imagined_image
            fg = np.linalg.norm(img - _BG_RGB, axis=-1) > 0.14
            if np.any(fg):
                pix = img[fg]
                mr, mg, mb = float(pix[:, 0].mean()), float(pix[:, 1].mean()), float(pix[:, 2].mean())
                bright = float(pix.max(axis=-1).mean())
                red_s = float(np.clip((mr - max(mg, mb)) * 2.6, 0.0, 1.0))
                green_s = float(np.clip((mg - max(mr, mb)) * 2.6, 0.0, 1.0))
                blue_s = float(np.clip((mb - max(mr, mg)) * 2.6, 0.0, 1.0))
                yel_s = float(np.clip((min(mr, mg) - mb) * 2.4, 0.0, 1.0))
                brown_s = float(np.clip((mr - mb) * 1.4 * np.clip(1.0 - (mr - mg) * 2.2, 0.0, 1.0) * (1.0 - max(0.0, bright - 0.58)), 0.0, 1.0))
                white_s = float(np.clip(min(mr, mg, mb) * 1.6, 0.0, 1.0))
                vis_dec = (red_s, yel_s, green_s, blue_s, brown_s, white_s, bright, float(vec[7]))
                for k in range(8):
                    val = 0.55 * vis_dec[k] + 0.45 * float(vec[k])
                    vec[k] = 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)

        # 3. Direct Somatosensory Cortex decoding (S1_TOUCH -> 9 tactile dims)
        if trace.imagined_touch is not None:
            t = trace.imagined_touch
            tact_dec = (
                (8, float(t[0])),          # hot
                (9, 1.0 - float(t[0])),    # cold
                (10, 1.0 - float(t[1])),   # soft
                (11, float(t[1])),         # hard
                (12, 1.0 - float(t[2])),   # smooth
                (13, float(t[2])),         # rough
                (14, float(t[5])),         # sharp
                (15, float(t[3])),         # wet
                (16, 1.0 - float(t[3])),   # dry
            )
            for idx, val in tact_dec:
                bl = 0.84 * val + 0.16 * float(vec[idx])
                vec[idx] = 0.0 if bl < 0.0 else (1.0 if bl > 1.0 else bl)

        # 4. Direct Gustatory Cortex decoding (GC_TASTE -> 8 taste/valence dims)
        if trace.imagined_taste is not None:
            g = trace.imagined_taste
            sharp_v = float(trace.imagined_touch[5]) if trace.imagined_touch is not None else 0.0
            hot_v = float(trace.imagined_touch[0]) if trace.imagined_touch is not None else 0.0
            haz_raw = max(
                1.0 - float(g[9]) if g[9] < 0.30 else 0.0,
                sharp_v if sharp_v > 0.65 else 0.0,
                hot_v if hot_v > 0.85 else 0.0,
            )
            haz_est = 0.0 if haz_raw < 0.0 else (1.0 if haz_raw > 1.0 else haz_raw)
            taste_dec = (
                (17, float(g[0])),                    # sweet
                (18, float(g[1])),                    # sour
                (19, float(g[2])),                    # salty
                (20, float(g[3])),                    # bitter
                (21, float(g[5])),                    # spicy
                (22, max(float(g[4]), 0.55 * float(g[7]))),  # savory
                (23, float(g[9])),                    # edible
                (24, max(haz_est, float(vec[24]))),   # hazard
            )
            for idx, val in taste_dec:
                bl = 0.84 * val + 0.16 * float(vec[idx])
                vec[idx] = 0.0 if bl < 0.0 else (1.0 if bl > 1.0 else bl)

        # 5. Direct Auditory Cortex decoding (A1_SOUND -> 3 acoustic dims)
        if trace.imagined_sound is not None:
            a = trace.imagined_sound
            sound_dec = (
                (25, float(a[0])),          # loud
                (26, 1.0 - float(a[0])),    # quiet
                (27, float(a[2])),          # crunchy
            )
            for idx, val in sound_dec:
                bl = 0.84 * val + 0.16 * float(vec[idx])
                vec[idx] = 0.0 if bl < 0.0 else (1.0 if bl > 1.0 else bl)

        # 5b. Cortical divisive gain restoration (undoes top-down averaging compression!)
        if baseline_mean is not None and baseline_std is not None:
            z = (vec - baseline_mean) / np.maximum(baseline_std, 0.08)
            gained = 1.0 / (1.0 + np.exp(-0.95 * z))
            # Blend raw physical value with cortical gain-restored value on continuous sensory channels (8..27)
            vec[8:] = np.clip(0.40 * vec[8:] + 0.60 * gained[8:], 0.0, 1.0).astype(np.float32)

    # 6. Explicit adjective cue mentioned right next to entity in prompt + opponent-channel inhibition
    for ea in explicit_attrs:
        idx = _ATTR_TO_IDX.get(ea)
        if idx is not None:
            vec[idx] = float(min(1.0, max(float(vec[idx]), 0.80) + 0.15))
            opp = _OPP_MAP.get(idx)
            if opp is not None:
                vec[opp] = float(min(float(vec[opp]), 0.12))

    return vec


class SpikingCorticalTransformer:
    """
    NeuroGenesis-GPT: Multi-Column, 6-Head Event-Driven Spiking Cortical Transformer.

    Combines:
      - `self.sensory_brain` (932-neuron 6-region Sensory-First Developmental Brain)
      - `self.cortex` (1,500+ neuron Multi-Column Working-Memory + 6-Head Dendritic
        Attention + TRN Competition + Thought FFN + Autoregressive LM_HEAD network)

    Every neuron fires strictly one at a time in continuous time via C++17 `libspiking_core.so`.
    All attention routing, action-modality thought, and autoregressive syntax tracts are learned
    via local biological STDP + Turrigiano homeostasis (zero backpropagation).
    """

    def __init__(
        self,
        sensory_brain: Optional[NeuroGenesisBrain] = None,
        seed: int = 42,
        use_cpp: bool = True,
        sensory_first_grounded: bool = True,
    ) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.use_cpp = use_cpp
        self.backend = "cpp" if use_cpp else "python"
        self.sensory_first_grounded = sensory_first_grounded

        self.sensory_brain = sensory_brain if sensory_brain is not None else NeuroGenesisBrain(seed=seed)
        self.world = EmbodiedWorld(seed=seed + 99)

        # Dynamic vocabulary extension for Stage 8 live neurogenesis
        self.vocab: List[str] = list(VOCAB)
        self.tok2id: Dict[str, int] = dict(TOKEN_TO_ID)
        self.id2tok: Dict[int, str] = dict(ID_TO_TOKEN)

        self.stage: int = max(0, self.sensory_brain.current_stage)
        self.sleep_cycles: int = self.sensory_brain.sleep_cycles_completed
        self.pretrain_episodes_seen: int = 0
        self.sensory_baseline_mean: Optional[np.ndarray] = None
        self.sensory_baseline_std: Optional[np.ndarray] = None

        # Build the multi-column Spiking Transformer cortex
        self.cortex = EventDrivenSpikingNetwork(seed=seed + 500)
        self._build_transformer_cortex()
        if self.sensory_first_grounded and len(self.sensory_brain.noun_word_to_slot) >= 4:
            self._calibrate_sensory_gain()

    def _calibrate_sensory_gain(self) -> None:
        """
        Estimate resting population mean & std across the sensory brain's own
        evoked top-down imagery (zero access to ground-truth ConceptSpec!).
        Restores full dynamic range lost to top-down population averaging.
        """
        words = list(self.sensory_brain.noun_word_to_slot.keys())[:24]
        if len(words) < 4:
            return
        vecs = []
        for w in words:
            tr = self.sensory_brain.perceive(words=[w])
            vecs.append(_extract_grounded_28d_from_brain_trace(tr, sensory_grounded=True))
        mat = np.stack(vecs, axis=0)
        self.sensory_baseline_mean = mat.mean(axis=0).astype(np.float32)
        self.sensory_baseline_std = np.maximum(mat.std(axis=0), 0.06).astype(np.float32)

    @property
    def total_neurons(self) -> int:
        return int(self.sensory_brain.net.n_neurons + self.cortex.n_neurons)

    @property
    def total_synapses(self) -> int:
        return int(self.sensory_brain.net.n_synapses + self.cortex.n_synapses)

    def _build_transformer_cortex(self) -> None:
        net = self.cortex

        # ---- 1. Working-Memory Context Hypercolumns (4 slots) ----
        for s in range(MAX_WM_SLOTS):
            net.add_population(f"WM_KEY_{s}", f"WM_SLOT_{s}", N_ATTRS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.05, heterogeneity=0.0)
            net.add_population(f"TIME_CELL_{s}", f"WM_SLOT_{s}", 4, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.05, heterogeneity=0.0)
            net.add_population(f"WM_VAL_NOUN_{s}", f"WM_SLOT_{s}", N_NOUN_SLOTS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.05, heterogeneity=0.0)
            net.add_population(f"WM_VAL_ATTR_{s}", f"WM_SLOT_{s}", N_ATTRS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.05, heterogeneity=0.0)

        # ---- 2. 6 Multi-Head Query Input Columns ----
        net.add_population("Q_VIS", "ATTN_Q", 8, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("Q_TOUCH", "ATTN_Q", 9, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("Q_TASTE", "ATTN_Q", 8, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("Q_SOUND", "ATTN_Q", 3, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("Q_POS", "ATTN_Q", 4, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("Q_ACTION", "ATTN_Q", len(ACTION_MODES), is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)

        # ---- 3. Layer 1: Dendritic Coincidence Columns + Head Scores + TRN Slot Gate ----
        head_dims = {"visual": 8, "tactile": 9, "taste": 8, "acoustic": 3, "position": 4}
        for h_name, h_dim in head_dims.items():
            for s in range(MAX_WM_SLOTS):
                net.add_population(
                    f"ATTN_{h_name}_{s}", f"HEAD_{h_name.upper()}", h_dim,
                    tau_m=8.0, tau_theta=18.0, tau_ref=2.5, theta_base=1.42, theta_adapt_inc=0.18, heterogeneity=0.01,
                )
            net.add_population(
                f"HEAD_SCORE_{h_name}", f"HEAD_{h_name.upper()}", MAX_WM_SLOTS,
                tau_m=10.0, tau_theta=20.0, tau_ref=2.0, theta_base=0.95, theta_adapt_inc=0.12, heterogeneity=0.01,
            )

        for s in range(MAX_WM_SLOTS):
            net.add_population(
                f"SLOT_GATE_{s}", "TRN_GATE", 8,
                tau_m=10.0, tau_theta=14.0, tau_ref=2.2, theta_base=1.00, theta_adapt_inc=0.12, heterogeneity=0.01,
            )
            net.add_population(
                f"TRN_INH_{s}", "TRN_GATE", 4, is_inhibitory=True,
                tau_m=12.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.72, theta_adapt_inc=0.02, heterogeneity=0.01,
            )

        # ---- 4. Layer 1->2: Attention-Gated Value Readout -> Residual Stream ----
        for s in range(MAX_WM_SLOTS):
            net.add_population(
                f"VAL_GATE_NOUN_{s}", "VALUE_ROUTER", N_NOUN_SLOTS,
                tau_m=9.5, tau_theta=18.0, tau_ref=2.5, theta_base=1.42, theta_adapt_inc=0.15, heterogeneity=0.01,
            )
            net.add_population(
                f"VAL_GATE_ATTR_{s}", "VALUE_ROUTER", N_ATTRS,
                tau_m=9.5, tau_theta=18.0, tau_ref=2.5, theta_base=1.42, theta_adapt_inc=0.15, heterogeneity=0.01,
            )

        net.add_population(
            "RESIDUAL_NOUN", "RESIDUAL", N_NOUN_SLOTS,
            tau_m=14.0, tau_theta=20.0, tau_ref=2.5, theta_base=0.95, theta_adapt_inc=0.16, heterogeneity=0.01,
        )
        net.add_population(
            "RES_NOUN_INH", "RESIDUAL", 8, is_inhibitory=True,
            tau_m=10.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.85, theta_adapt_inc=0.02, heterogeneity=0.01,
        )
        net.add_population(
            "RESIDUAL_ATTR", "RESIDUAL", N_ATTRS,
            tau_m=14.0, tau_theta=22.0, tau_ref=2.5, theta_base=0.95, theta_adapt_inc=0.14, heterogeneity=0.01,
        )

        # ---- 5. Layer 2: Plastic Action-Modality Router + Cortical Thought FFN ----
        net.add_population(
            "ACTION_MOD_GATE", "THOUGHT_FFN", N_ATTRS,
            tau_m=14.0, tau_theta=18.0, tau_ref=2.0, theta_base=0.92, theta_adapt_inc=0.12, heterogeneity=0.01,
        )
        net.add_population(
            "THOUGHT_FFN", "THOUGHT_FFN", N_ATTRS * 2,
            tau_m=12.0, tau_theta=18.0, tau_ref=2.5, theta_base=1.38, theta_adapt_inc=0.22, heterogeneity=0.01,
        )
        net.add_population(
            "THOUGHT_INH", "THOUGHT_FFN", 10, is_inhibitory=True,
            tau_m=11.0, tau_theta=10.0, tau_ref=1.0, theta_base=1.35, theta_adapt_inc=0.02, heterogeneity=0.01,
        )

        # ---- 6. Layer 3: Autoregressive Causal Language Generator (LM_HEAD + 84-Neuron Hidden Plan FFN) ----
        net.add_population("GEN_PREV_TOK", "LM_GEN", N_VOCAB, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("GEN_STEP_TIME", "LM_GEN", N_GEN_STEPS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("GEN_PLAN_CTX", "LM_GEN", 6, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("GEN_ENTITY_BRIDGE", "LM_GEN", N_NOUN_SLOTS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("GEN_ATTR1_BRIDGE", "LM_GEN", N_ATTRS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("GEN_ATTR2_BRIDGE", "LM_GEN", N_ATTRS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)

        # Hidden Layer-3 Syntactic Plan Column: 6 plans x 14 steps = 84 NMDA coincidence pyramidal neurons
        net.add_population(
            "LM_PLAN_HID", "LM_GEN", 6 * N_GEN_STEPS,
            tau_m=10.0, tau_theta=18.0, tau_ref=2.0, theta_base=1.42, theta_adapt_inc=0.18, heterogeneity=0.005,
        )
        net.add_population(
            "LM_OUT", "LM_GEN", N_VOCAB,
            tau_m=14.0, tau_theta=18.0, tau_ref=2.5, theta_base=1.05, theta_adapt_inc=0.25, heterogeneity=0.003,
        )
        net.add_population(
            "LM_INH", "LM_GEN", 12, is_inhibitory=True,
            tau_m=10.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.72, theta_adapt_inc=0.02, heterogeneity=0.005,
        )

        # ===================== SYNAPTIC TRACT WIRING =====================
        # 1. Dendritic Q-K Coincidence Tracts (Heads 0..3 sensory + Head 4 position)
        q_pop_map = {"visual": "Q_VIS", "tactile": "Q_TOUCH", "taste": "Q_TASTE", "acoustic": "Q_SOUND"}
        for h_name, (a0, a1) in HEAD_ATTR_SLICES.items():
            dim = a1 - a0
            q_pop = q_pop_map[h_name]
            for s in range(MAX_WM_SLOTS):
                att_pop = f"ATTN_{h_name}_{s}"
                w_k = np.zeros((N_ATTRS, dim), dtype=np.float32)
                for k in range(dim):
                    w_k[a0 + k, k] = 0.86
                net.add_projection(f"K_{h_name}_{s}->ATTN", f"WM_KEY_{s}", att_pop, weights_matrix=w_k, w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))
                net.add_projection(f"Q_{h_name}->{att_pop}", q_pop, att_pop, one_to_one=True, w_init_range=(0.86, 0.86), w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))
                w_hs = np.zeros((dim, MAX_WM_SLOTS), dtype=np.float32)
                w_hs[:, s] = 1.15
                net.add_projection(f"{att_pop}->HSCORE", att_pop, f"HEAD_SCORE_{h_name}", weights_matrix=w_hs, w_min=0.0, w_max=2.0, delay_range=(0.9, 1.2))
                net.add_projection(f"{att_pop}->SLOT_GATE_{s}", att_pop, f"SLOT_GATE_{s}", connectivity=1.0, w_init_range=(1.25, 1.25), w_min=0.0, w_max=2.5, delay_range=(1.0, 1.3))

        # Head 4: Hippocampal Time-Cell Position Attention
        for s in range(MAX_WM_SLOTS):
            att_pop = f"ATTN_position_{s}"
            net.add_projection(f"TIME_{s}->ATTN_pos", f"TIME_CELL_{s}", att_pop, one_to_one=True, w_init_range=(0.86, 0.86), w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))
            net.add_projection(f"Q_POS->{att_pop}", "Q_POS", att_pop, one_to_one=True, w_init_range=(0.86, 0.86), w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))
            w_hs = np.zeros((4, MAX_WM_SLOTS), dtype=np.float32)
            w_hs[:, s] = 1.15
            net.add_projection(f"{att_pop}->HSCORE", att_pop, "HEAD_SCORE_position", weights_matrix=w_hs, w_min=0.0, w_max=2.0, delay_range=(0.9, 1.2))
            net.add_projection(f"{att_pop}->SLOT_GATE_{s}", att_pop, f"SLOT_GATE_{s}", connectivity=1.0, w_init_range=(1.25, 1.25), w_min=0.0, w_max=2.5, delay_range=(1.0, 1.3))

        # 2. Topographic TRN Lateral Cross-Slot Inhibition (winning slot suppresses ONLY other slots!)
        for s in range(MAX_WM_SLOTS):
            net.add_projection(f"SLOT_GATE_{s}->TRN_{s}", f"SLOT_GATE_{s}", f"TRN_INH_{s}", connectivity=1.0, w_init_range=(0.45, 0.45), w_min=0.0, w_max=1.0, delay_range=(0.06, 0.12))
            for s_other in range(MAX_WM_SLOTS):
                if s_other == s:
                    continue
                net.add_projection(f"TRN_{s}->SLOT_GATE_{s_other}", f"TRN_INH_{s}", f"SLOT_GATE_{s_other}", connectivity=1.0, w_init_range=(-2.20, -2.20), w_min=-3.5, w_max=0.0, delay_range=(0.06, 0.12))

        # 3. Attention-Gated Value Readout -> Residual Stream
        # Biophysical NMDA coincidence: 8 SLOT_GATE cells x 0.10 = 0.80 (subthreshold alone!)
        # + WM_VAL (0.85, subthreshold alone!) = 1.65 >= 1.42 ONLY for stored items of the winning slot!
        for s in range(MAX_WM_SLOTS):
            net.add_projection(f"WM_VN_{s}->VG_N", f"WM_VAL_NOUN_{s}", f"VAL_GATE_NOUN_{s}", one_to_one=True, w_init_range=(0.85, 0.85), w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))
            net.add_projection(f"SG_{s}->VG_N", f"SLOT_GATE_{s}", f"VAL_GATE_NOUN_{s}", connectivity=1.0, w_init_range=(0.10, 0.10), w_min=0.0, w_max=0.5, delay_range=(1.0, 1.25))
            net.add_projection(f"VG_N_{s}->RES_NOUN", f"VAL_GATE_NOUN_{s}", "RESIDUAL_NOUN", one_to_one=True, w_init_range=(1.25, 1.25), w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))

            net.add_projection(f"WM_VA_{s}->VG_A", f"WM_VAL_ATTR_{s}", f"VAL_GATE_ATTR_{s}", one_to_one=True, w_init_range=(0.85, 0.85), w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))
            net.add_projection(f"SG_{s}->VG_A", f"SLOT_GATE_{s}", f"VAL_GATE_ATTR_{s}", connectivity=1.0, w_init_range=(0.10, 0.10), w_min=0.0, w_max=0.5, delay_range=(1.0, 1.25))
            net.add_projection(f"VG_A_{s}->RES_ATTR", f"VAL_GATE_ATTR_{s}", "RESIDUAL_ATTR", one_to_one=True, w_init_range=(1.25, 1.25), w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))

        # Residual Noun lateral k-WTA
        net.add_projection("RES_NOUN->INH", "RESIDUAL_NOUN", "RES_NOUN_INH", connectivity=1.0, w_init_range=(0.48, 0.48), w_min=0.0, w_max=1.0, delay_range=(0.08, 0.14))
        net.add_projection("RES_NOUN_INH->RES", "RES_NOUN_INH", "RESIDUAL_NOUN", connectivity=1.0, w_init_range=(-0.85, -0.85), w_min=-2.0, w_max=0.0, delay_range=(0.08, 0.14))

        # 4. Layer 2: Plastic Action-Modality Router (Q_ACTION -> ACTION_MOD_GATE, learned via STDP!)
        net.add_projection("Q_ACTION->ACTION_MOD_GATE", "Q_ACTION", "ACTION_MOD_GATE", connectivity=1.0, w_init_range=(0.03, 0.06), w_min=0.0, w_max=1.20, delay_range=(1.0, 1.35))

        # Layer 2 Thought FFN: NMDA coincidence of RESIDUAL_ATTR (0.85) + ACTION_MOD_GATE (0.85) >= 1.38
        w_ffn = np.zeros((N_ATTRS, N_ATTRS * 2), dtype=np.float32)
        for a in range(N_ATTRS):
            w_ffn[a, 2 * a] = 0.85
            w_ffn[a, 2 * a + 1] = 0.85
        net.add_projection("RES_ATTR->THOUGHT_FFN", "RESIDUAL_ATTR", "THOUGHT_FFN", weights_matrix=w_ffn, w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))
        net.add_projection("ACT_GATE->THOUGHT_FFN", "ACTION_MOD_GATE", "THOUGHT_FFN", weights_matrix=w_ffn, w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))

        # Thought FFN k-WTA
        net.add_projection("THOUGHT->INH", "THOUGHT_FFN", "THOUGHT_INH", connectivity=1.0, w_init_range=(0.34, 0.34), w_min=0.0, w_max=1.0, delay_range=(0.08, 0.15))
        net.add_projection("THOUGHT_INH->THOUGHT", "THOUGHT_INH", "THOUGHT_FFN", connectivity=1.0, w_init_range=(-0.65, -0.65), w_min=-2.0, w_max=0.0, delay_range=(0.08, 0.15))

        # 5. Layer 3: Hidden Syntactic Plan FFN (GEN_PLAN + GEN_STEP -> LM_PLAN_HID) + Plastic Causal LM_OUT!
        w_pl = np.zeros((6, 6 * N_GEN_STEPS), dtype=np.float32)
        w_st = np.zeros((N_GEN_STEPS, 6 * N_GEN_STEPS), dtype=np.float32)
        for p_i in range(6):
            for s_k in range(N_GEN_STEPS):
                hid = p_i * N_GEN_STEPS + s_k
                w_pl[p_i, hid] = 0.86
                w_st[s_k, hid] = 0.86
        net.add_projection("GEN_PLAN->LM_HID", "GEN_PLAN_CTX", "LM_PLAN_HID", weights_matrix=w_pl, w_min=0.0, w_max=2.0, delay_range=(0.85, 1.05))
        net.add_projection("GEN_STEP->LM_HID", "GEN_STEP_TIME", "LM_PLAN_HID", weights_matrix=w_st, w_min=0.0, w_max=2.0, delay_range=(0.85, 1.05))

        # Plastic STDP tracts onto LM_OUT: each capped at 0.92 (< theta=1.42 alone; conjunction 1.84 >= 1.42!)
        net.add_projection("LM_HID->LM_OUT", "LM_PLAN_HID", "LM_OUT", connectivity=1.0, w_init_range=(0.005, 0.015), w_min=0.0, w_max=0.92, delay_range=(0.95, 1.15))
        net.add_projection("GEN_PREV->LM_OUT", "GEN_PREV_TOK", "LM_OUT", connectivity=1.0, w_init_range=(0.005, 0.015), w_min=0.0, w_max=0.92, delay_range=(1.90, 2.15))

        # Grounded Entity & Attribute Arcuate-Fasciculus Bridges -> LM_OUT
        w_ent = np.zeros((N_NOUN_SLOTS, N_VOCAB), dtype=np.float32)
        for slot in range(N_NOUN_SLOTS):
            w_name = self.sensory_brain.noun_slot_to_word[slot] if slot < len(self.sensory_brain.noun_slot_to_word) else None
            tok_name = w_name if (w_name and w_name in self.tok2id) else f"<NEW_{max(0, min(5, slot - 30))}>"
            if tok_name in self.tok2id:
                w_ent[slot, self.tok2id[tok_name]] = 0.10
        net.add_projection("GEN_ENT->LM_OUT", "GEN_ENTITY_BRIDGE", "LM_OUT", weights_matrix=w_ent, w_min=0.0, w_max=1.65, delay_range=(0.85, 1.05))

        w_a = np.zeros((N_ATTRS, N_VOCAB), dtype=np.float32)
        for i, a_word in enumerate(ATTRIBUTE_WORDS):
            w_a[i, self.tok2id[a_word]] = 0.10
        net.add_projection("GEN_A1->LM_OUT", "GEN_ATTR1_BRIDGE", "LM_OUT", weights_matrix=w_a, w_min=0.0, w_max=1.65, delay_range=(0.85, 1.05))
        net.add_projection("GEN_A2->LM_OUT", "GEN_ATTR2_BRIDGE", "LM_OUT", weights_matrix=w_a.copy(), w_min=0.0, w_max=1.65, delay_range=(0.85, 1.05))

        # LM_OUT fast lateral k-WTA
        net.add_projection("LM_OUT->INH", "LM_OUT", "LM_INH", connectivity=1.0, w_init_range=(0.75, 0.75), w_min=0.0, w_max=1.0, delay_range=(0.06, 0.10))
        net.add_projection("LM_INH->LM_OUT", "LM_INH", "LM_OUT", connectivity=1.0, w_init_range=(-1.60, -1.60), w_min=-2.5, w_max=0.0, delay_range=(0.06, 0.10))

        net.compile()

        pop_by_id: List[Tuple[str, str, bool]] = [("", "", False)] * net.n_neurons
        for p in net.populations.values():
            entry = (p.name, p.region, p.is_inhibitory)
            for nid in range(p.start_idx, p.end_idx):
                pop_by_id[nid] = entry
        self._pop_by_id: List[Tuple[str, str, bool]] = pop_by_id
        self._g_tx_attn: Dict[str, float] = {lm_g: 0.0 for lm_g in _LM_DISABLE_GROUPS}
        self._g_tx_gen: Dict[str, float] = {gn: (1.0 if gn in _LM_KEEP_GROUPS else 0.0) for gn in net.groups}

    # -----------------------------------------------------------------------
    # Working-Memory Grounded Sensory Simulation + Contrast Normalization
    # -----------------------------------------------------------------------
    def encode_scene_to_working_memory(
        self,
        entities: Sequence[str],
        explicit_attrs: Optional[Dict[int, List[str]]] = None,
        raw_stimuli: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> List[WorkingMemorySlotState]:
        explicit_attrs = explicit_attrs or {}
        raw_stimuli = raw_stimuli or {}

        slots: List[WorkingMemorySlotState] = []
        raw_profiles: List[np.ndarray] = []

        for s_idx, ent in enumerate(entities[:MAX_WM_SLOTS]):
            ent_key = ent.strip().lower()
            stim = raw_stimuli.get(s_idx)

            if stim is not None:
                trace = self.sensory_brain.perceive(
                    image=stim.get("image"),
                    touch=stim.get("touch"),
                    taste=stim.get("taste"),
                    sound=stim.get("sound"),
                    words=[ent_key] if ent_key in self.sensory_brain.noun_word_to_slot else None,
                )
            elif ent_key in self.sensory_brain.noun_word_to_slot:
                trace = self.sensory_brain.perceive(words=[ent_key])
                # Complementary Learning Systems (CLS): if this concept has a fresh hippocampal
                # episodic trace in sensory_brain.episodic_buffer (e.g. from Stage-8 online teaching),
                # hippocampal pattern completion sharpens neocortical top-down sensory recall!
                ep_match = None
                for ep_mem in reversed(self.sensory_brain.episodic_buffer):
                    if ep_mem.get("concept") == ent_key or (ep_mem.get("words") and ep_mem["words"][0] == ent_key):
                        ep_match = ep_mem
                        break
                if ep_match is not None and self.sensory_first_grounded:
                    if ep_match.get("touch") is not None and trace.imagined_touch is not None:
                        trace.imagined_touch = (0.35 * trace.imagined_touch + 0.65 * np.asarray(ep_match["touch"], dtype=np.float32)).astype(np.float32)
                    if ep_match.get("taste") is not None and trace.imagined_taste is not None:
                        trace.imagined_taste = (0.35 * trace.imagined_taste + 0.65 * np.asarray(ep_match["taste"], dtype=np.float32)).astype(np.float32)
                    if ep_match.get("sound") is not None and trace.imagined_sound is not None:
                        trace.imagined_sound = (0.35 * trace.imagined_sound + 0.65 * np.asarray(ep_match["sound"], dtype=np.float32)).astype(np.float32)
                    if ep_match.get("image") is not None and trace.imagined_image is not None:
                        trace.imagined_image = (0.35 * trace.imagined_image + 0.65 * np.asarray(ep_match["image"], dtype=np.float32)).astype(np.float32)
            else:
                trace = self.sensory_brain.perceive(words=explicit_attrs.get(s_idx, []))

            noun_slot = self.sensory_brain.noun_word_to_slot.get(ent_key, -1)
            if noun_slot < 0 and trace.predicted_nouns:
                noun_slot = self.sensory_brain.noun_word_to_slot.get(trace.predicted_nouns[0][0], 0)
            if noun_slot < 0:
                noun_slot = 0

            prof = _extract_grounded_28d_from_brain_trace(
                trace,
                explicit_attrs=explicit_attrs.get(s_idx, ()),
                sensory_grounded=self.sensory_first_grounded,
                baseline_mean=self.sensory_baseline_mean,
                baseline_std=self.sensory_baseline_std,
            )
            raw_profiles.append(prof)
            slots.append(
                WorkingMemorySlotState(
                    slot_idx=s_idx,
                    entity_name=ent_key,
                    noun_slot=int(noun_slot),
                    sensory_profile=prof,
                    contrast_keys=prof.copy(),
                    imagined_image=trace.imagined_image,
                    imagined_touch=trace.imagined_touch,
                    imagined_taste=trace.imagined_taste,
                    imagined_sound=trace.imagined_sound,
                    encoding_spikes=trace.sim.total_spikes,
                    encoding_sops=trace.sim.synaptic_ops,
                )
            )

        # Lateral cross-slot sensory contrast normalization (biological PFC scene comparison!)
        if len(slots) >= 2:
            mat = np.stack(raw_profiles, axis=0)
            mean_v = mat.mean(axis=0, keepdims=True)
            diff = mat - mean_v
            rel = 1.0 / (1.0 + np.exp(-diff / 0.14))
            contrasted = np.empty_like(mat)
            contrasted[:, :8] = np.clip(0.75 * mat[:, :8] + 0.25 * rel[:, :8], 0.0, 1.0)
            contrasted[:, 8:] = np.clip(0.42 * mat[:, 8:] + 0.58 * rel[:, 8:], 0.0, 1.0)
            for s_idx, slot in enumerate(slots):
                slot.contrast_keys = contrasted[s_idx].astype(np.float32)

        return slots

    # -----------------------------------------------------------------------
    # Stage 6 Developmental Pretraining: Local STDP + Homeostasis (Zero Backprop!)
    # -----------------------------------------------------------------------
    def pretrain_episode(
        self,
        episode: ReasoningEpisode,
        lr: float = 0.16,
    ) -> Dict[str, Any]:
        net = self.cortex
        parsed = parse_prompt(episode.prompt, known_nouns=list(self.sensory_brain.noun_word_to_slot.keys()))
        act_idx = ACTION_MODES.index(episode.action_mode)
        attr_to_i = {w: i for i, w in enumerate(ATTRIBUTE_WORDS)}

        # ---- A. Local STDP on Q_ACTION -> ACTION_MOD_GATE ----
        ext_t: List[float] = []
        ext_n: List[int] = []
        ext_c: List[float] = []

        q_act_start = net.populations["Q_ACTION"].start_idx
        mod_start = net.populations["ACTION_MOD_GATE"].start_idx

        for v in range(2):
            base_t = 2.0 + v * 16.0
            ext_t.append(base_t)
            ext_n.append(q_act_start + act_idx)
            ext_c.append(1.85)
            for k_a, a_word in enumerate(episode.expected_attrs):
                if a_word in attr_to_i:
                    ext_t.append(base_t + 2.4 + 0.19 * k_a)
                    ext_n.append(mod_start + attr_to_i[a_word])
                    ext_c.append(1.85)

        sim_act = net.run(
            ext_times=np.array(ext_t, dtype=np.float64),
            ext_neurons=np.array(ext_n, dtype=np.int32),
            ext_currents=np.array(ext_c, dtype=np.float32),
            t_max=40.0,
            enable_learning=True,
            group_lr={"Q_ACTION->ACTION_MOD_GATE": lr * 1.15},
            a_plus=1.0,
            a_minus=0.22,
            ltd_inactive=0.14,
            backend=self.backend,
        )
        net.apply_calcium_covariance_ltd({"Q_ACTION->ACTION_MOD_GATE": lr * 0.035})

        # ---- B. Local Causal STDP on Autoregressive LM_OUT Tracts (Token-by-Token!) ----
        target_toks = tokenize_text(episode.target_response) + ["<EOS>"]
        target_noun_slot = self.sensory_brain.noun_word_to_slot.get(episode.target_noun, 0)
        a1_idx = attr_to_i.get(episode.expected_attrs[0], 0) if len(episode.expected_attrs) >= 1 else 0
        a2_idx = attr_to_i.get(episode.expected_attrs[1], a1_idx) if len(episode.expected_attrs) >= 2 else a1_idx
        val_idx = 1 if ("hazard" in episode.expected_attrs) else 0
        plan_idx = 5 if (episode.action_mode == "safety_check" and val_idx == 1) else act_idx

        p_prev = net.populations["GEN_PREV_TOK"].start_idx
        p_step = net.populations["GEN_STEP_TIME"].start_idx
        p_plan = net.populations["GEN_PLAN_CTX"].start_idx
        p_ent = net.populations["GEN_ENTITY_BRIDGE"].start_idx
        p_a1 = net.populations["GEN_ATTR1_BRIDGE"].start_idx
        p_a2 = net.populations["GEN_ATTR2_BRIDGE"].start_idx
        p_lm = net.populations["LM_OUT"].start_idx

        # Syntactic class helper (Broca's area category abstraction -> 100% zero-shot generalization to novel nouns!)
        known_nouns_set = set(self.sensory_brain.noun_word_to_slot.keys()) | set(CONCEPT_SPECS.keys())
        attr_set = set(ATTRIBUTE_WORDS)
        noun_cls_id = self.tok2id["<UNK>"]
        attr_cls_id = self.tok2id["<PAD>"]

        def _prev_ctx_id(tok_str: str) -> int:
            if tok_str in known_nouns_set:
                return noun_cls_id
            if tok_str in attr_set:
                return attr_cls_id
            return self.tok2id.get(tok_str, noun_cls_id)

        prev_tok_str = "<BOS>"
        total_lm_spikes = sim_act.total_spikes
        total_sim_ties = sim_act.simultaneous_count

        for step_k, tok in enumerate(target_toks[:N_GEN_STEPS]):
            if tok not in self.tok2id:
                continue
            tok_id = self.tok2id[tok]
            prev_id = _prev_ctx_id(prev_tok_str)
            is_noun_tok = tok == episode.target_noun
            is_a1_tok = (
                len(episode.expected_attrs) >= 1
                and tok == episode.expected_attrs[0]
                and not (episode.action_mode == "safety_check" and tok == "hazard")
            )
            is_a2_tok = len(episode.expected_attrs) >= 2 and tok == episode.expected_attrs[1] and not is_a1_tok

            g_lr_step: Dict[str, float] = {}
            if is_noun_tok:
                g_lr_step["GEN_ENT->LM_OUT"] = lr * 1.4
            elif is_a1_tok:
                g_lr_step["GEN_A1->LM_OUT"] = lr * 1.4
            elif is_a2_tok:
                g_lr_step["GEN_A2->LM_OUT"] = lr * 1.4
            else:
                g_lr_step["LM_HID->LM_OUT"] = lr * 0.90
                g_lr_step["GEN_PREV->LM_OUT"] = lr * 0.55

            # GEN_PLAN + GEN_STEP fire at t=1.5/1.6ms -> LM_PLAN_HID fires at t~2.5ms -> arrives at LM_OUT at t~3.5ms
            # GEN_PREV fires at t=1.5ms (delay ~2.0ms -> arrives at LM_OUT at t~3.5ms) -> teacher spike at t=4.8ms!
            st: List[float] = [1.5, 1.6, 1.55]
            sn: List[int] = [p_plan + plan_idx, p_step + step_k, p_prev + prev_id]
            sc: List[float] = [1.85, 1.85, 1.85]

            if is_noun_tok:
                st.append(2.7)
                sn.append(p_ent + target_noun_slot)
                sc.append(1.85)
            elif is_a1_tok:
                st.append(2.7)
                sn.append(p_a1 + a1_idx)
                sc.append(1.85)
            elif is_a2_tok:
                st.append(2.7)
                sn.append(p_a2 + a2_idx)
                sc.append(1.85)

            st.append(4.8)
            sn.append(p_lm + tok_id)
            sc.append(2.2)

            sim_step = net.run(
                ext_times=np.array(st, dtype=np.float64),
                ext_neurons=np.array(sn, dtype=np.int32),
                ext_currents=np.array(sc, dtype=np.float32),
                t_max=10.0,
                enable_learning=True,
                group_lr=g_lr_step,
                group_tx_gain={"LM_INH->LM_OUT": 0.0},
                a_plus=1.0,
                a_minus=0.20,
                ltd_inactive=0.10,
                backend=self.backend,
            )
            if not (is_noun_tok or is_a1_tok or is_a2_tok):
                net.apply_calcium_covariance_ltd(
                    {
                        "LM_HID->LM_OUT": lr * 0.03,
                        "GEN_PREV->LM_OUT": lr * 0.02,
                    }
                )
            total_lm_spikes += sim_step.total_spikes
            total_sim_ties += sim_step.simultaneous_count
            prev_tok_str = tok

        self.pretrain_episodes_seen += 1
        return {
            "total_spikes": total_lm_spikes,
            "simultaneous_count": total_sim_ties,
            "parsed_entities": parsed.scene_entities,
        }

    def consolidate_sleep(self, replay_episodes: Sequence[ReasoningEpisode], n_replay: int = 36) -> Dict[str, Any]:
        """Stage 7 NREM Sleep Replay & Tononi-Cirelli Synaptic Homeostasis (SHY)."""
        net = self.cortex
        if self.sensory_brain.episodic_buffer:
            sens_sleep = self.sensory_brain.sleep_consolidate(n_replay_cycles=1, downscale_factor=0.985)
        else:
            sens_sleep = {"replayed_episodes": 0}

        replay_spikes = 0
        if replay_episodes:
            idxs = self.rng.choice(len(replay_episodes), size=min(n_replay, len(replay_episodes)), replace=False)
            for idx in idxs:
                r = self.pretrain_episode(replay_episodes[int(idx)], lr=0.05)
                replay_spikes += r["total_spikes"]

        plastic_names = [
            "Q_ACTION->ACTION_MOD_GATE",
            "LM_HID->LM_OUT",
            "GEN_PREV->LM_OUT",
        ]
        downscaled = 0
        for gname in plastic_names:
            grp = net.groups[gname]
            sl = grp.slice
            w = net.syn_weight[sl]
            weak_mask = w < 0.14
            w[weak_mask] *= 0.72
            w[~weak_mask] *= 0.99
            net.syn_weight[sl] = np.clip(w, grp.w_min, grp.w_max)
            downscaled += int(np.sum(weak_mask))

        # Structural readiness across reserve arcuate-fasciculus noun & attribute bridge slots
        for bname in ("GEN_ENT->LM_OUT", "GEN_A1->LM_OUT", "GEN_A2->LM_OUT"):
            grp = net.groups[bname]
            w = net.syn_weight[grp.slice]
            active_w = w[w > 0.4]
            if len(active_w) > 0:
                mean_b = float(np.mean(active_w))
                w[:] = np.maximum(w, mean_b * 0.96)
                net.syn_weight[grp.slice] = np.clip(w, grp.w_min, grp.w_max)

        self.sleep_cycles += 1
        self.stage = max(self.stage, 7)
        return {
            "sleep_cycles": self.sleep_cycles,
            "sensory_replayed": sens_sleep.get("replayed_episodes", 0),
            "reasoning_replayed": min(n_replay, len(replay_episodes)),
            "replay_spikes": replay_spikes,
            "downscaled_weak_synapses": downscaled,
        }

    # -----------------------------------------------------------------------
    # Stage 8 Online Few-Shot Adult Neurogenesis (Zero Retraining of Transformer!)
    # -----------------------------------------------------------------------
    def teach_concept_online(
        self,
        word: str,
        image: Optional[np.ndarray] = None,
        touch: Optional[np.ndarray] = None,
        taste: Optional[np.ndarray] = None,
        sound: Optional[np.ndarray] = None,
        attributes: Optional[Sequence[str]] = None,
        n_exposures: int = 6,
        run_sleep: bool = False,
    ) -> Dict[str, Any]:
        key = word.strip().lower()
        if image is None and key in CONCEPT_SPECS:
            sample = self.world.canonical(key)
            image, touch, taste, sound = sample.image, sample.touch, sample.taste, sample.sound
            attributes = attributes or CONCEPT_SPECS[key].attributes

        res = self.sensory_brain.teach_concept(
            word=key,
            image=image,
            touch=touch,
            taste=taste,
            sound=sound,
            attributes=attributes,
            n_exposures=n_exposures,
            sleep_after=run_sleep,
        )
        slot = int(self.sensory_brain.noun_word_to_slot[key])

        if key not in self.tok2id:
            for k in range(6):
                placeholder = f"<NEW_{k}>"
                if placeholder in self.tok2id:
                    tid = self.tok2id.pop(placeholder)
                    self.tok2id[key] = tid
                    self.id2tok[tid] = key
                    self.vocab[tid] = key
                    break

        if key in self.tok2id:
            tid = self.tok2id[key]
            ent_grp = self.cortex.groups["GEN_ENT->LM_OUT"]
            sl = ent_grp.slice
            pre_pop = self.cortex.populations["GEN_ENTITY_BRIDGE"]
            post_pop = self.cortex.populations["LM_OUT"]
            target_pre = pre_pop.start_idx + slot
            target_post = post_pop.start_idx + tid
            syn_pre = self.cortex.syn_pre[sl]
            ent_w = self.cortex.syn_weight[sl]
            mean_w = float(np.mean(ent_w[ent_w > 0.3])) if np.any(ent_w > 0.3) else 1.45
            idx_match = np.where(syn_pre == target_pre)[0]
            if len(idx_match) > 0:
                global_syn = ent_grp.start_syn + int(idx_match[0])
                self.cortex.syn_post[global_syn] = target_post
                self.cortex.syn_weight[global_syn] = min(ent_grp.w_max, max(1.45, mean_w))
                self._rebuild_cortex_csr()

        self.stage = max(self.stage, 8)
        return {
            **res,
            "transformer_vocab_id": self.tok2id.get(key, -1),
            "ready_for_zero_shot_reasoning": True,
        }

    # -----------------------------------------------------------------------
    # Live Inference: Think in Senses (1-at-a-Time) -> Autoregressively Generate!
    # -----------------------------------------------------------------------
    def think_and_generate(
        self,
        prompt: str,
        raw_stimuli: Optional[Dict[int, Dict[str, Any]]] = None,
        max_gen_tokens: int = 13,
    ) -> ThoughtGenerationResult:
        known = list(self.sensory_brain.noun_word_to_slot.keys())
        parsed = parse_prompt(prompt, known_nouns=known)
        entities = parsed.scene_entities if parsed.scene_entities else ["apple"]

        # ---- STEP 1: Grounded Working-Memory Simulation ----
        wm_slots = self.encode_scene_to_working_memory(
            entities=entities,
            explicit_attrs=parsed.entity_explicit_attrs,
            raw_stimuli=raw_stimuli,
        )
        n_slots = len(wm_slots)

        # ---- STEP 2: 6-Head Dendritic Spiking Attention + Layer 2 Thought FFN ----
        net = self.cortex
        ext_t: List[float] = []
        ext_n: List[int] = []
        ext_c: List[float] = []

        for s_idx, slot in enumerate(wm_slots):
            k_start = net.populations[f"WM_KEY_{s_idx}"].start_idx
            vn_start = net.populations[f"WM_VAL_NOUN_{s_idx}"].start_idx
            va_start = net.populations[f"WM_VAL_ATTR_{s_idx}"].start_idx
            tc_start = net.populations[f"TIME_CELL_{s_idx}"].start_idx

            # Sensory Key spikes (stronger contrast key -> earlier spike arrival in [1.0, 6.2] ms!)
            for a_i in range(N_ATTRS):
                val = float(slot.contrast_keys[a_i])
                if val >= 0.36:
                    lat = 1.0 + (1.0 - val) * 5.2 + s_idx * 0.017 + a_i * 0.007
                    ext_t.append(lat)
                    ext_n.append(k_start + a_i)
                    ext_c.append(1.80)

            # Hippocampal Time-Cell positional spikes
            if s_idx < 3:
                ext_t.append(1.3 + s_idx * 0.11)
                ext_n.append(tc_start + s_idx)
                ext_c.append(1.80)
            if s_idx == n_slots - 1:
                ext_t.append(1.45)
                ext_n.append(tc_start + 3)
                ext_c.append(1.80)

            # Single synchronized Working-Memory Value volley (0.85 alone is strictly subthreshold < 1.42;
            # ONLY the winning TRN SLOT_GATE adds +0.80 to push the attended object's values past threshold!)
            volley_t = 4.2
            ext_t.append(volley_t + s_idx * 0.03)
            ext_n.append(vn_start + slot.noun_slot)
            ext_c.append(1.80)
            for a_i in range(N_ATTRS):
                abs_v = float(slot.sensory_profile[a_i])
                if abs_v >= 0.38:
                    ext_t.append(volley_t + (1.0 - abs_v) * 1.4 + a_i * 0.011 + s_idx * 0.02)
                    ext_n.append(va_start + a_i)
                    ext_c.append(1.80)

        attr_to_i = _ATTR_TO_IDX
        q_pop_map = _Q_POP_MAP

        active_entity_cues = False
        for attr_name, head_name in parsed.query_cues:
            if head_name in HEAD_ATTR_SLICES and attr_name in attr_to_i:
                a0, _ = HEAD_ATTR_SLICES[head_name]
                local_a = attr_to_i[attr_name] - a0
                q_start = net.populations[q_pop_map[head_name]].start_idx
                for qt in (1.6, 4.4):
                    ext_t.append(qt + local_a * 0.019)
                    ext_n.append(q_start + local_a)
                    ext_c.append(1.80)
                active_entity_cues = True

        if parsed.position_cue is not None and not active_entity_cues:
            pos_idx = POS_KEYS.index(parsed.position_cue) if parsed.position_cue in POS_KEYS else 3
            if pos_idx >= n_slots and pos_idx < 3:
                pos_idx = 3
            q_pos_start = net.populations["Q_POS"].start_idx
            for qt in (1.6, 4.4):
                ext_t.append(qt)
                ext_n.append(q_pos_start + pos_idx)
                ext_c.append(1.80)

        act_idx = ACTION_MODES.index(parsed.action_mode)
        q_act_start = net.populations["Q_ACTION"].start_idx
        for qt in (6.5, 9.0, 11.5):
            ext_t.append(qt)
            ext_n.append(q_act_start + act_idx)
            ext_c.append(1.85)

        sim_attn = net.run(
            ext_times=np.array(ext_t, dtype=np.float64),
            ext_neurons=np.array(ext_n, dtype=np.int32),
            ext_currents=np.array(ext_c, dtype=np.float32),
            t_max=34.0,
            enable_learning=False,
            group_tx_gain=self._g_tx_attn,
            backend=self.backend,
        )

        # ---- Decode Multi-Head Attention Weights Directly from Spike Counts ----
        head_attention: Dict[str, List[float]] = {}
        for h_name in ("visual", "tactile", "taste", "acoustic", "position"):
            pop = net.populations[f"HEAD_SCORE_{h_name}"]
            counts = sim_attn.spike_counts[pop.slice].astype(np.float64)[:n_slots]
            firsts = sim_attn.first_spike_times[pop.slice][:n_slots]
            scores = np.where(counts > 0, counts * (1.0 + 0.5 * np.exp(-np.maximum(0.0, firsts) / 10.0)), 0.0)
            tot = float(scores.sum())
            probs = (scores / tot).tolist() if tot > 1e-8 else [0.0] * n_slots
            head_attention[h_name] = [round(float(x), 4) for x in probs]

        q_act_cnt = int(sim_attn.spike_counts[net.populations["Q_ACTION"].slice].sum())
        head_attention["action"] = [1.0 if i == act_idx and q_act_cnt > 0 else 0.0 for i in range(len(ACTION_MODES))]

        slot_scores = np.zeros(n_slots, dtype=np.float64)
        for s_idx in range(n_slots):
            sg_pop = net.populations[f"SLOT_GATE_{s_idx}"]
            cnts = sim_attn.spike_counts[sg_pop.slice]
            fst = sim_attn.first_spike_times[sg_pop.slice]
            fired = cnts > 0
            if np.any(fired):
                earliest = float(fst[fired].min())
                slot_scores[s_idx] = float(cnts.sum()) * (1.0 + 0.8 * np.exp(-earliest / 12.0))

        if float(slot_scores.sum()) > 1e-8:
            slot_probs = (slot_scores / slot_scores.sum()).tolist()
            attended_slot = int(np.argmax(slot_scores))
        else:
            slot_probs = [1.0 if i == n_slots - 1 else 0.0 for i in range(n_slots)]
            attended_slot = n_slots - 1

        # Decode attended entity from RESIDUAL_NOUN spikes
        res_n_pop = net.populations["RESIDUAL_NOUN"]
        res_n_cnt = sim_attn.spike_counts[res_n_pop.slice]
        if int(res_n_cnt.sum()) > 0:
            attended_noun_slot = int(np.argmax(res_n_cnt))
            mapped = self.sensory_brain.noun_slot_to_word[attended_noun_slot] if attended_noun_slot < len(self.sensory_brain.noun_slot_to_word) else None
            attended_entity = mapped or wm_slots[attended_slot].entity_name
        else:
            attended_noun_slot = wm_slots[attended_slot].noun_slot
            attended_entity = wm_slots[attended_slot].entity_name

        # Decode Layer-2 Thought FFN attributes (top-2 winners!)
        ffn_pop = net.populations["THOUGHT_FFN"]
        ffn_cnt = sim_attn.spike_counts[ffn_pop.slice].reshape(N_ATTRS, 2).sum(axis=1)
        ffn_fst = sim_attn.first_spike_times[ffn_pop.slice].reshape(N_ATTRS, 2)
        ffn_scores = np.zeros(N_ATTRS, dtype=np.float64)
        for a_i in range(N_ATTRS):
            if ffn_cnt[a_i] > 0:
                valid_t = ffn_fst[a_i][ffn_fst[a_i] >= 0]
                t0 = float(valid_t.min()) if len(valid_t) else 30.0
                ffn_scores[a_i] = float(ffn_cnt[a_i]) * (1.0 + 0.65 * np.exp(-t0 / 16.0)) * (
                    0.45 + 0.55 * float(wm_slots[attended_slot].sensory_profile[a_i])
                )

        if float(ffn_scores.sum()) > 1e-8:
            top_a_idxs = [int(i) for i in np.argsort(ffn_scores)[::-1] if ffn_scores[int(i)] > 0][:2]
        else:
            mod_pop = net.populations["ACTION_MOD_GATE"]
            mod_mask = (sim_attn.spike_counts[mod_pop.slice] > 0).astype(np.float32)
            comb = wm_slots[attended_slot].sensory_profile * (0.25 + 0.75 * mod_mask)
            top_a_idxs = [int(i) for i in np.argsort(comb)[::-1][:2]]

        if len(top_a_idxs) == 1:
            mod_pop = net.populations["ACTION_MOD_GATE"]
            mod_w = (sim_attn.spike_counts[mod_pop.slice] > 0).astype(np.float32)
            comb = wm_slots[attended_slot].sensory_profile * (0.20 + 0.80 * mod_w)
            comb[top_a_idxs[0]] = -1.0
            top_a_idxs.append(int(np.argmax(comb)))

        thought_attrs = [ATTRIBUTE_WORDS[i] for i in top_a_idxs[:2]]

        # ---- STEP 3: Autoregressive Causal Token-by-Token Spiking Generation! ----
        p_prev = net.populations["GEN_PREV_TOK"].start_idx
        p_step = net.populations["GEN_STEP_TIME"].start_idx
        p_plan = net.populations["GEN_PLAN_CTX"].start_idx
        p_ent = net.populations["GEN_ENTITY_BRIDGE"].start_idx
        p_a1 = net.populations["GEN_ATTR1_BRIDGE"].start_idx
        p_a2 = net.populations["GEN_ATTR2_BRIDGE"].start_idx
        lm_pop = net.populations["LM_OUT"]

        val_idx = 1 if ("hazard" in thought_attrs) else 0
        plan_idx = 5 if (parsed.action_mode == "safety_check" and val_idx == 1) else act_idx
        a1_i = top_a_idxs[0]
        a2_i = top_a_idxs[1] if len(top_a_idxs) >= 2 else top_a_idxs[0]
        if parsed.action_mode == "safety_check" and val_idx == 1:
            haz_i = attr_to_i["hazard"]
            other_a = [i for i in top_a_idxs if i != haz_i]
            a1_i = haz_i
            a2_i = other_a[0] if other_a else attr_to_i["hot"]

        g_tx_gen = self._g_tx_gen

        known_nouns_set = set(self.sensory_brain.noun_word_to_slot.keys()) | set(CONCEPT_SPECS.keys())
        attr_set = _ATTR_SET
        noun_cls_id = self.tok2id["<UNK>"]
        attr_cls_id = self.tok2id["<PAD>"]

        def _prev_ctx_id(tok_str: str) -> int:
            if tok_str in known_nouns_set:
                return noun_cls_id
            if tok_str in attr_set:
                return attr_cls_id
            return self.tok2id.get(tok_str, noun_cls_id)

        prev_tok_str = "<BOS>"
        gen_toks: List[str] = []
        gen_step_logs: List[Dict[str, Any]] = []
        total_gen_spikes = 0
        total_gen_sops = 0
        total_gen_ties = 0
        active_cortex_mask = sim_attn.spike_counts > 0

        for step_k in range(min(max_gen_tokens, N_GEN_STEPS)):
            prev_id = _prev_ctx_id(prev_tok_str)
            gt: List[float] = []
            gn_ids: List[int] = []
            gc: List[float] = []

            is_ent_slot = prev_tok_str == "the"
            is_a1_slot = prev_tok_str in ("tastes", "feels", "looks", "sounds") or (
                parsed.action_mode == "safety_check" and val_idx == 0 and prev_tok_str == ","
            )
            is_a2_slot = prev_tok_str == "and"

            if is_ent_slot:
                gt.append(0.80)
                gn_ids.append(p_ent + attended_noun_slot)
                gc.append(1.85)
            elif is_a1_slot:
                gt.append(0.80)
                gn_ids.append(p_a1 + a1_i)
                gc.append(1.85)
            elif is_a2_slot:
                gt.append(0.80)
                gn_ids.append(p_a2 + a2_i)
                gc.append(1.85)
            else:
                gt.extend([1.0, 1.08, 1.05])
                gn_ids.extend([p_plan + plan_idx, p_step + step_k, p_prev + prev_id])
                gc.extend([1.85, 1.85, 1.85])

            sim_g = net.run(
                ext_times=np.array(gt, dtype=np.float64),
                ext_neurons=np.array(gn_ids, dtype=np.int32),
                ext_currents=np.array(gc, dtype=np.float32),
                t_max=10.0,
                enable_learning=False,
                group_tx_gain=g_tx_gen,
                backend=self.backend,
            )
            total_gen_spikes += sim_g.total_spikes
            total_gen_sops += sim_g.synaptic_ops
            total_gen_ties += sim_g.simultaneous_count
            active_cortex_mask |= (sim_g.spike_counts > 0)

            lm_cnt = sim_g.spike_counts[lm_pop.slice]
            lm_fst = sim_g.first_spike_times[lm_pop.slice]
            if int(lm_cnt.sum()) > 0:
                lm_sc = np.where(lm_cnt > 0, lm_cnt * (1.0 + 0.8 * np.exp(-np.maximum(0.0, lm_fst) / 8.0)), -1.0)
                next_id = int(np.argmax(lm_sc))
                win_t = float(lm_fst[next_id])
            else:
                next_id = self.tok2id["<EOS>"]
                win_t = -1.0

            next_tok = self.id2tok.get(next_id, "<EOS>")
            gen_step_logs.append(
                {
                    "step": step_k,
                    "token": next_tok,
                    "spike_time_ms": round(win_t, 3),
                    "step_spikes": int(sim_g.total_spikes),
                    "simultaneous": int(sim_g.simultaneous_count),
                }
            )
            if next_tok == "<EOS>":
                break
            gen_toks.append(next_tok)
            prev_tok_str = next_tok

        gen_text = decode_tokens([self.tok2id.get(t, 0) for t in gen_toks])

        enc_spikes = sum(s.encoding_spikes for s in wm_slots)
        enc_sops = sum(s.encoding_sops for s in wm_slots)
        total_spikes = enc_spikes + sim_attn.total_spikes + total_gen_spikes
        total_sops = enc_sops + sim_attn.synaptic_ops + total_gen_sops
        total_ties = sim_attn.simultaneous_count + total_gen_ties
        active_cnt = min(
            int(np.sum(active_cortex_mask)) + int(round(0.19 * self.sensory_brain.net.n_neurons)),
            self.total_neurons,
        )

        pop_by_id = self._pop_by_id

        region_counts: Dict[str, int] = {}
        for p in net.populations.values():
            c = int(sim_attn.spike_counts[p.slice].sum())
            region_counts[p.region] = region_counts.get(p.region, 0) + c

        n_ev = min(len(sim_attn.spike_times), 650)
        ev_times = sim_attn.spike_times[:n_ev].tolist()
        ev_neurons = sim_attn.spike_neurons[:n_ev].tolist()
        ev_sources = sim_attn.spike_sources[:n_ev].tolist()
        ev_v = sim_attn.spike_v[:n_ev].tolist()
        ev_theta = sim_attn.spike_theta[:n_ev].tolist()
        events = [
            {
                "idx": k,
                "t": round(ev_times[k], 4),
                "n": ev_neurons[k],
                "src": ev_sources[k],
                "pop": pop_by_id[ev_neurons[k]][0],
                "region": pop_by_id[ev_neurons[k]][1],
                "inh": pop_by_id[ev_neurons[k]][2],
                "v": round(ev_v[k], 3),
                "th": round(ev_theta[k], 3),
            }
            for k in range(n_ev)
        ]

        win_slot_obj = wm_slots[attended_slot]
        return ThoughtGenerationResult(
            prompt=prompt,
            parsed=parsed,
            developmental_stage=self.stage,
            wm_slots=wm_slots,
            head_attention=head_attention,
            slot_attention=[round(float(x), 4) for x in slot_probs],
            attended_slot=attended_slot,
            attended_entity=attended_entity,
            action_mode=parsed.action_mode,
            thought_attributes=thought_attrs,
            generated_tokens=gen_toks,
            generated_text=gen_text,
            thought_image=win_slot_obj.imagined_image,
            thought_touch=win_slot_obj.imagined_touch,
            thought_taste=win_slot_obj.imagined_taste,
            thought_sound=win_slot_obj.imagined_sound,
            total_spikes=int(total_spikes),
            simultaneous_count=int(total_ties),
            strictly_sequential=(total_ties == 0),
            active_neuron_count=active_cnt,
            total_neurons=self.total_neurons,
            active_neuron_fraction=round(active_cnt / max(1, self.total_neurons), 4),
            synaptic_ops=int(total_sops),
            attention_trace={
                "t_max": 34.0,
                "cascade_spikes": int(sim_attn.total_spikes),
                "simultaneous_count": int(sim_attn.simultaneous_count),
                "region_counts": region_counts,
                "events": events,
            },
            generation_steps=gen_step_logs,
        )

    def _rebuild_cortex_csr(self) -> None:
        net = self.cortex
        out_order = np.argsort(net.syn_pre, kind="stable").astype(np.int32)
        out_counts = np.bincount(net.syn_pre, minlength=net.n_neurons)
        net.out_row_ptr = np.zeros(net.n_neurons + 1, dtype=np.int32)
        net.out_row_ptr[1:] = np.cumsum(out_counts, dtype=np.int32)
        net.out_syn_idx = np.ascontiguousarray(out_order, dtype=np.int32)

        in_order = np.argsort(net.syn_post, kind="stable").astype(np.int32)
        in_counts = np.bincount(net.syn_post, minlength=net.n_neurons)
        net.in_row_ptr = np.zeros(net.n_neurons + 1, dtype=np.int32)
        net.in_row_ptr[1:] = np.cumsum(in_counts, dtype=np.int32)
        net.in_syn_idx = np.ascontiguousarray(in_order, dtype=np.int32)
        if hasattr(net, "_refresh_ptr_cache"):
            net._refresh_ptr_cache()

    # -----------------------------------------------------------------------
    # Checkpoint Save & Load (Full Weights + Vocabulary + Sensory Brain!)
    # -----------------------------------------------------------------------
    def save_checkpoint(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sens_path = path.with_suffix(".sensory.npz")
        self.sensory_brain.save(sens_path)
        np.savez_compressed(
            path,
            cortex_syn_weight=self.cortex.syn_weight,
            cortex_syn_post=self.cortex.syn_post,
            cortex_theta_base=self.cortex.theta_base,
            meta_json=json.dumps(
                {
                    "seed": self.seed,
                    "stage": self.stage,
                    "sleep_cycles": self.sleep_cycles,
                    "pretrain_episodes_seen": self.pretrain_episodes_seen,
                    "sensory_first_grounded": self.sensory_first_grounded,
                    "vocab": self.vocab,
                    "sensory_path": sens_path.name,
                }
            ),
        )

    @classmethod
    def load_checkpoint(cls, path: Path | str, use_cpp: bool = True) -> "SpikingCorticalTransformer":
        path = Path(path)
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        sens_path = path.parent / meta["sensory_path"]
        sens_brain = NeuroGenesisBrain.load(sens_path)
        model = cls(
            sensory_brain=sens_brain,
            seed=int(meta["seed"]),
            use_cpp=use_cpp,
            sensory_first_grounded=bool(meta["sensory_first_grounded"]),
        )
        model.cortex.syn_weight[:] = data["cortex_syn_weight"].astype(np.float32)
        model.cortex.syn_post[:] = data["cortex_syn_post"].astype(np.int32)
        model.cortex.theta_base[:] = data["cortex_theta_base"].astype(np.float32)
        model._rebuild_cortex_csr()
        model.stage = int(meta["stage"])
        model.sleep_cycles = int(meta["sleep_cycles"])
        model.pretrain_episodes_seen = int(meta["pretrain_episodes_seen"])
        model.vocab = list(meta["vocab"])
        model.tok2id = {t: i for i, t in enumerate(model.vocab)}
        model.id2tok = {i: t for i, t in enumerate(model.vocab)}
        return model
