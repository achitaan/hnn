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
import math
import re
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Deque, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.consequences import Consequences
from neurogenesis.brain.connectome import BrainPerception, NeuroGenesisBrain
from neurogenesis.brain.exploration import Explorer
from neurogenesis.brain.notebook import Notebook, Page
from neurogenesis.engine.network import EventDrivenSpikingNetwork, SimulationResult
from neurogenesis.transformer.episodes import (
    ACTION_MODES,
    ID_TO_TOKEN,
    ParsedPrompt,
    ReasoningEpisode,
    TOKEN_TO_ID,
    VOCAB,
    join_tokens,
    parse_prompt,
    tokenize_text,
)
from neurogenesis.transformer import reasoning
from neurogenesis.transformer.operations import Described, Operations, described_things
from neurogenesis.transformer.word_learning import MEANINGS, NOT, WordLesson, related_slots
from neurogenesis.world.sensory_world import (
    ATTRIBUTE_WORDS,
    CONCEPT_SPECS,
    EmbodiedWorld,
    SensorySample,
)


def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


MAX_WM_SLOTS = 4
N_ATTRS = len(ATTRIBUTE_WORDS)  # 28
N_VOCAB = len(VOCAB)            # 132
N_GEN_STEPS = 14
N_PLANS = 6           # kinds of sentence it learns to say first: one per act, and a warning
N_HEARD_WORDS = 192  # different words a brain with learned attention can tell apart

HEAD_NAMES: Tuple[str, ...] = ("visual", "tactile", "taste", "acoustic", "position", "action")
HEAD_ATTR_SLICES: Dict[str, Tuple[int, int]] = {
    "visual": (0, 8),     # red, yellow, green, blue, brown, white, bright, round
    "tactile": (8, 17),   # hot, cold, soft, hard, smooth, rough, sharp, wet, dry
    "taste": (17, 25),    # sweet, sour, salty, bitter, spicy, savory, edible, hazard
    "acoustic": (25, 28), # loud, quiet, crunchy
}
POS_KEYS: Tuple[str, ...] = ("pos_0", "pos_1", "pos_2", "pos_last")
REL_KEYS: Tuple[str, ...] = ("rel_other", "rel_adjacent", "rel_left", "rel_right")
_SCENE_INTRO_WORDS = frozenset({"see", "saw", "there", "here"})
_EXPLICIT_POS_WORDS = frozenset({"first", "1st", "former", "second", "2nd", "third", "3rd", "last", "latter"})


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
    felt_now: bool = False             # what is felt live overrules what was told (see `_recall_told_words`)
    stated_attrs: Tuple[str, ...] = () # adjectives the prompt gave this object
    surprises: Tuple[int, ...] = ()    # qualities far stronger than remembered, most telling first
    unfamiliar: bool = False           # unlike anything met before (needs a second take, see `ask`)
    takes: Tuple[Dict[str, np.ndarray], ...] = ()  # what an unfamiliar object felt like
    only_on_paper: bool = False        # known from the notebook alone, without a word neuron of its own
    doubted_page: Optional[str] = None # name on a page that fits the object but cannot be right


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
    # True when the words came from memory of being told, False when read off the senses
    description_recalled: bool = False
    # True when the object is unfamiliar and the brain asked what it is (see `hear_answer`)
    asked: bool = False
    # Events the brain thought through to get to its answer, in order (see `reasoning`)
    imagined_events: Tuple[str, ...] = ()
    # True when the name or the describing words were read in the notebook
    looked_up: bool = False
    # True when a note was found but not believed, because it goes against the senses
    doubted_note: bool = False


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
_FREE_WORDS = ("<NEW_", "<FREE_")
QUESTION = "i do not know this . what is it ?"
_NAMING_WORDS = frozenset({"is", "called", "a", "an", "the"})
_DESCRIBING_WORDS: Dict[str, str] = {
    "tastes": "taste_bite", "feels": "touch_feel", "looks": "look_see", "sounds": "listen_hear",
    "safe": "safety_check", "warning": "safety_check",
}
_OPP_MAP: Dict[int, int] = {}
for _a_i, _b_i in _OPPONENT_PAIRS:
    _OPP_MAP[_a_i] = _b_i
    _OPP_MAP[_b_i] = _a_i
_HEAD_OF: Dict[str, str] = {ATTRIBUTE_WORDS[i]: h for h, (a, b) in HEAD_ATTR_SLICES.items() for i in range(a, b)}
_MEANING_IDX: Dict[str, int] = {m: i for i, m in enumerate(MEANINGS)}
_Q_POP_MAP: Dict[str, str] = {"visual": "Q_VIS", "tactile": "Q_TOUCH", "taste": "Q_TASTE", "acoustic": "Q_SOUND"}
_SENSES = ("image", "touch", "taste", "sound")
_SENSE_CORTEX = {"image": "V_IT", "touch": "S1_TOUCH", "taste": "GC_TASTE", "sound": "A1_SOUND"}
# A sensation overrules memory when it is off by at least this much, and by this many times the typical error
_SURPRISE_MIN = 0.35
_SURPRISE_RATIO = 4.0
_JUDGEMENTS = frozenset(_ATTR_TO_IDX[w] for w in ("edible", "hazard"))
# How much more of a quality than remembered makes it the thing to mention, at least and against the typical error
_TELLING_MIN = 0.25
_TELLING_RATIO = 3.0
# Checking notes: a new teller counts as right this often, on the strength of this many notes; later
# ones are judged by this many of their latest notes. A note is used from this probability on.
_FIRST_TRUST, _FIRST_NOTES = 0.9, 5
_NOTES_REMEMBERED = 20
_BELIEVED_FROM = 0.5
_FIT_STEPS = 8         # strengths of a quality told apart when judging whether a word fits
_FIT_WEIGHT = 0.35     # the parts of the evidence say much the same, so they count for less
_OTHER_SAYINGS = 10    # about how many different things a mistaken teller could have said
# A word goes against the senses when its opposite is felt this much more, or when it is this faint
_OPPOSED = 0.20
_UNFELT = 0.15
_BORDER_BUF_28D = np.empty((96, 3), dtype=np.float32)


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
    attr_to_i = _ATTR_TO_IDX

    # 1. Grounded LANG_ATTR spikes (from Stage 5 dual-stream language)
    for w, s in trace.predicted_attributes:
        idx = attr_to_i.get(w)
        if idx is not None:
            v_a = 0.15 + 0.80 * float(s)
            if v_a > 1.0:
                v_a = 1.0
            if v_a > vec[idx]:
                vec[idx] = v_a

    if sensory_grounded:
        # 2. Direct Visual Cortex V1/V4 pixel-level color & brightness decoding (V_IT -> 8 visual dims)
        img = trace.imagined_image
        if img is not None:
            bb = _BORDER_BUF_28D
            bb[:24] = img[0]
            bb[24:48] = img[23]
            bb[48:72] = img[:, 0]
            bb[72:96] = img[:, 23]
            bb_p = np.partition(bb, (47, 48), axis=0)
            bg_r = np.float32(0.5) * (bb_p[47, 0] + bb_p[48, 0])
            bg_g = np.float32(0.5) * (bb_p[47, 1] + bb_p[48, 1])
            bg_b = np.float32(0.5) * (bb_p[47, 2] + bb_p[48, 2])
            dr = img[:, :, 0] - bg_r
            dg = img[:, :, 1] - bg_g
            db = img[:, :, 2] - bg_b
            fg = (dr * dr + dg * dg + db * db) > np.float32(0.08 * 0.08)
            ys_fg, xs_fg = np.nonzero(fg)
            n_fg = ys_fg.size
            pix = img[fg] if n_fg > 0 else img.reshape(-1, 3)
            n_pix = pix.shape[0]
            if n_pix > 0:
                inv_n = 1.0 / n_pix
                r = pix[:, 0]
                g = pix[:, 1]
                bl = pix[:, 2]
                mx = np.maximum(np.maximum(r, g), bl)
                mn = np.minimum(np.minimum(r, g), bl)
                sat = mx - mn

                def _top_mean(arr: np.ndarray, frac: float = 0.30) -> float:
                    k = max(1, int(n_pix * frac))
                    m_all = float(arr.sum()) * inv_n
                    if k >= n_pix:
                        return m_all
                    part = np.partition(arr, n_pix - k)[n_pix - k:]
                    return 0.40 * m_all + 0.60 * (float(part.sum()) / k)

                # Vivid crimson/red pixels (separates red from dark brown & pink)
                red_arr = np.clip(
                    (r - np.maximum(g, bl)) * np.float32(3.2)
                    * np.clip((r - np.float32(1.22) * g) * np.float32(4.0) + np.float32(0.12), 0.0, 1.0)
                    * np.clip((mx - np.float32(0.24)) * np.float32(2.5), 0.0, 1.0),
                    0.0, 1.0,
                )
                red_s = _top_mean(red_arr, 0.25)

                # Yellow pixels (high R & G, low B, R ~ G)
                yel_arr = np.clip(
                    (np.minimum(r, g) - bl) * np.float32(3.4)
                    * np.clip(mx * np.float32(1.8), 0.0, 1.0)
                    * np.clip(np.float32(1.0) - np.abs(r - g) * np.float32(2.6), 0.0, 1.0),
                    0.0, 1.0,
                )
                yel_s = _top_mean(yel_arr, 0.30)

                # Green pixels (suppress tiny <15% leafy crown accents vs main body green)
                grn_arr = np.clip((g - np.maximum(r, bl)) * np.float32(3.8), 0.0, 1.0)
                grn_s = 0.65 * (float(grn_arr.sum()) * inv_n) + 0.35 * _top_mean(grn_arr, 0.28)

                # Blue pixels (require genuine chromatic saturation so white highlights stay white)
                blu_arr = np.clip(
                    (bl - np.maximum(r, g)) * np.float32(4.8) * np.clip((sat - np.float32(0.06)) * np.float32(8.0), 0.0, 1.0),
                    0.0, 1.0,
                )
                blu_s = _top_mean(blu_arr, 0.30)

                # Warm medium-dark brown pixels (suppressed when vivid crimson/gold dominates)
                brn_arr = np.clip(
                    (r - bl) * np.float32(3.4)
                    * np.clip(np.float32(1.0) - np.abs(g - np.float32(0.62) * r) * np.float32(2.6), 0.0, 1.0)
                    * np.clip((np.float32(0.64) - mx) * np.float32(3.0), 0.0, 1.0),
                    0.0, 1.0,
                )
                brn_s = 0.65 * (float(brn_arr.sum()) * inv_n) + 0.35 * _top_mean(brn_arr, 0.35)

                # Bright neutral white pixels (gate by luminance mn90>=0.60 & mx90>=0.72 to reject gray rock while preserving white/silver)
                wht_arr = np.clip(
                    (mn - np.float32(0.14)) * np.float32(2.8) * np.clip(np.float32(1.0) - sat * np.float32(4.0), 0.0, 1.0),
                    0.0, 1.0,
                )
                mn90 = float(np.percentile(mn, 90))
                mx90 = float(np.percentile(mx, 90))
                mx95 = float(np.percentile(mx, 95))
                if mn90 >= 0.60 and mx90 >= 0.72:
                    wht_s = _top_mean(wht_arr, 0.30)
                elif mn90 >= 0.48 and mx95 >= 0.68:
                    wht_s = 0.78 * _top_mean(wht_arr, 0.30)
                else:
                    wht_s = 0.0

                p90 = mx90
                if red_s >= 0.50 or yel_s >= 0.55 or p90 >= 0.66:
                    brn_s *= 0.25

                bright_raw = 0.35 * (float(mx.sum()) * inv_n) + 0.65 * p90
                bright_s = _clip01((bright_raw - 0.52) * 1.8)

                round_v = float(vec[7])
                if n_fg > 10:
                    cy_fg = float(ys_fg.sum()) / n_fg
                    cx_fg = float(xs_fg.sum()) / n_fg
                    h_fg = int(ys_fg[-1] - ys_fg[0] + 1)
                    w_fg = int(xs_fg.max() - xs_fg.min() + 1)
                    asp_fg = min(h_fg, w_fg) / max(h_fg, w_fg)
                    er_fg = np.zeros_like(fg)
                    er_fg[1:-1, 1:-1] = fg[1:-1, 1:-1] & fg[:-2, 1:-1] & fg[2:, 1:-1] & fg[1:-1, :-2] & fg[1:-1, 2:]
                    bys, bxs = np.nonzero(fg & (~er_fg))
                    n_bd = bys.size
                    if n_bd > 4:
                        rs_bd = np.sqrt((bys - cy_fg) ** 2 + (bxs - cx_fg) ** 2)
                        rm = float(rs_bd.sum()) / n_bd
                        rd = rs_bd - rm
                        rstd = math.sqrt(float(np.dot(rd, rd)) / n_bd)
                        rcov = rstd / (rm + 1e-6)
                        if rcov > 0.105 or asp_fg < 0.84:
                            round_v *= 0.25

                vis_dec = (red_s, yel_s, grn_s, blu_s, brn_s, wht_s)
                for k in range(6):
                    vd = vis_dec[k]
                    vk = float(vec[k])
                    if vd >= 0.20:
                        m = 0.72 * vd + 0.28 * vk
                        vec[k] = _clip01(vd if vd >= m else m)
                    else:
                        vec[k] = _clip01(0.80 * vd + 0.20 * vk)
                vec[6] = _clip01(0.60 * bright_s + 0.40 * float(vec[6]))
                vec[7] = _clip01(round_v)

        # 3. Direct Somatosensory Cortex decoding (S1_TOUCH -> 9 tactile dims)
        t = trace.imagined_touch
        if t is not None:
            t0 = float(t[0]); t1 = float(t[1]); t2 = float(t[2]); t3 = float(t[3]); t5 = float(t[5])
            vec[8] = _clip01(0.84 * t0 + 0.16 * float(vec[8]))
            vec[9] = _clip01(0.84 * (1.0 - t0) + 0.16 * float(vec[9]))
            vec[10] = _clip01(0.84 * (1.0 - t1) + 0.16 * float(vec[10]))
            vec[11] = _clip01(0.84 * t1 + 0.16 * float(vec[11]))
            vec[12] = _clip01(0.84 * _clip01(0.5 + 2.6 * (0.311 - t2)) + 0.16 * float(vec[12]))
            vec[13] = _clip01(0.84 * _clip01((t2 - 0.14) * 1.15) + 0.16 * float(vec[13]))
            vec[14] = _clip01(0.84 * t5 + 0.16 * float(vec[14]))
            vec[15] = _clip01(0.84 * t3 + 0.16 * float(vec[15]))
            vec[16] = _clip01(0.84 * (1.0 - t3) + 0.16 * float(vec[16]))

        # 4. Direct Gustatory Cortex decoding (GC_TASTE -> 8 taste/valence dims)
        g_t = trace.imagined_taste
        if g_t is not None:
            g0 = float(g_t[0]); g1 = float(g_t[1]); g2 = float(g_t[2]); g3 = float(g_t[3])
            g4 = float(g_t[4]); g5 = float(g_t[5]); g7 = float(g_t[7]); g9 = float(g_t[9])
            sharp_v = float(t[5]) if t is not None else 0.0
            hot_v = float(t[0]) if t is not None else 0.0
            haz_est = _clip01(
                max(
                    (1.0 - g9) if (g9 < 0.28 and g3 >= 0.45) else 0.0,
                    sharp_v if (sharp_v >= 0.55 and g9 < 0.35) else 0.0,
                    hot_v if (hot_v >= 0.74 and g9 < 0.35) else 0.0,
                )
            )
            vec[17] = _clip01(0.82 * g0 + 0.18 * float(vec[17]))
            vec[18] = _clip01(0.82 * g1 + 0.18 * float(vec[18]))
            vec[19] = _clip01(0.82 * g2 + 0.18 * float(vec[19]))
            vec[20] = _clip01(0.82 * g3 + 0.18 * float(vec[20]))
            vec[21] = _clip01(0.82 * g5 + 0.18 * float(vec[21]))
            sav = g4 if g4 >= 0.28 * g7 else 0.28 * g7
            vec[22] = _clip01(0.82 * sav + 0.18 * float(vec[22]))
            vec[23] = _clip01(0.82 * g9 + 0.18 * float(vec[23]))
            v24 = float(vec[24])
            vec[24] = _clip01(max(haz_est, 0.85 * v24) if haz_est > 0.2 else 0.0)

        # 5. Direct Auditory Cortex decoding (A1_SOUND -> 3 acoustic dims)
        a_s = trace.imagined_sound
        if a_s is not None:
            # Center cortical loudness around physical 0.48 threshold to separate splash/liquid from loud crunch/impact
            loud_c = _clip01(0.5 + (float(a_s[0]) - 0.48) * 1.55)
            vec[25] = _clip01(0.84 * loud_c + 0.16 * float(vec[25]))
            vec[26] = _clip01(0.84 * (1.0 - loud_c) + 0.16 * float(vec[26]))
            vec[27] = _clip01(0.84 * float(a_s[2]) + 0.16 * float(vec[27]))

        # 5b. Cortical divisive gain restoration:
        #   - Bipolar opponent axes preserve strict p + (1-p) = 1.0 complementarity around 0.5
        #   - Unipolar sparse channels ONLY amplify genuine above-baseline activations (never resting noise!)
        if baseline_mean is not None and baseline_std is not None:
            for a_i, b_i in ((8, 9), (10, 11), (15, 16), (25, 26)):
                p = _clip01(0.5 + 0.5 * (float(vec[a_i]) - float(vec[b_i])))
                stretched = 0.5 + 0.5 * math.tanh(2.1 * (p - 0.5))
                vec[a_i] = stretched
                vec[b_i] = 1.0 - stretched

            for k in (14, 17, 18, 19, 20, 21, 22, 23, 24, 27):
                raw_v = float(vec[k])
                mu = float(baseline_mean[k])
                sd = float(baseline_std[k])
                if sd < 0.08:
                    sd = 0.08
                z_k = (raw_v - mu) / sd
                min_raw = 0.38 if (17 <= k <= 22) else 0.22
                min_z = 0.55 if (17 <= k <= 22) else 0.30
                if z_k > min_z and raw_v > min_raw:
                    gained = 1.0 / (1.0 + math.exp(-1.15 * z_k))
                    vec[k] = _clip01(0.35 * raw_v + 0.65 * gained)
                elif raw_v <= mu:
                    vec[k] = _clip01(raw_v * 0.78)

    # 6. Explicit adjective cue mentioned right next to entity in prompt + opponent-channel inhibition
    if explicit_attrs:
        opp_map = _OPP_MAP
        for ea in explicit_attrs:
            idx = attr_to_i.get(ea)
            if idx is not None:
                v_cur = float(vec[idx])
                v_new = (v_cur if v_cur > 0.80 else 0.80) + 0.15
                vec[idx] = 1.0 if v_new > 1.0 else v_new
                opp_idx = opp_map.get(idx)
                if opp_idx is not None and vec[opp_idx] > 0.12:
                    vec[opp_idx] = 0.12

    return vec


def _fit_step(strength: float) -> int:
    return min(int(max(strength, 0.0) * _FIT_STEPS), _FIT_STEPS - 1)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (float(np.linalg.norm(v)) + 1e-9)


_VERB_OF: Dict[str, str] = {"visual": "looks", "tactile": "feels", "taste": "tastes", "acoustic": "sounds"}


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
        learned_attention: bool = False,
        notebook: Optional[Notebook] = None,
        learned_operations: bool = False,
    ) -> None:
        """
        `notebook`: where the brain writes down what it is told, and looks things up when it is
        unsure. It is not part of the brain and not saved with it.

        `learned_attention`: start without knowing what any word of a question means, and learn
        it from sentences said while the meant object is pointed at (see `learn_words`).
        When False, a hand-written word list and parser decide it (the original design).

        `learned_operations`: also learn what words such as "not" and "next to" do (see
        `operations.py`), instead of only which of the listed effects each of them has.
        """
        if learned_operations and not learned_attention:
            raise ValueError("learned_operations needs learned_attention")
        self.operations: Optional[Operations] = Operations() if learned_operations else None
        self.learned_attention = learned_attention
        self.notebook = notebook
        self.max_names: Optional[int] = None   # names it gives neurons to; further ones go on paper only
        self.heard_words: Dict[str, int] = {}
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

        # Precomputed recall buffers & efference-gated tx_gain array for fast sensory recall
        self._recall_ext_t = np.array((1.50, 4.95, 8.40, 24.15, 27.60, 31.05), dtype=np.float64)
        self._recall_ext_c = np.full(6, 1.85, dtype=np.float32)
        self._recall_ext_n = np.empty(6, dtype=np.int32)
        self._recall_tx_arr: Optional[np.ndarray] = None
        self._recall_tx_groups: int = -1
        self._recall_cache: Dict[str, Tuple[BrainPerception, np.ndarray]] = {}
        self._recall_cache_version: Tuple[Any, ...] = ()
        self._candidate_cache: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}

        # Persistent multi-turn prefrontal working-memory buffer
        self._wm_slots: List[WorkingMemorySlotState] = []
        self._wm_turn_count: int = 0
        self._wm_last_attended_slot: Optional[int] = None
        self._wm_last_attended_entity: Optional[str] = None
        self._novelty: Optional[Explorer] = None
        self._asked_about: Optional[WorkingMemorySlotState] = None
        self._trust: Dict[str, Deque[float]] = {}  # how likely the latest notes of each teller were true
        self._fit: Optional[Tuple[np.ndarray, np.ndarray]] = None   # see `_learn_what_fits`

        # Sizes that grow with what the brain learns to say and hear (see `grow`)
        self.n_nouns = self.sensory_brain.N_NOUN_SLOTS
        self.n_vocab = N_VOCAB
        self.n_heard = N_HEARD_WORDS
        self.n_plans = N_PLANS
        self.sprouts_speech = True   # False only for brains saved when every new word was linked to every other
        self.growths: List[Dict[str, int]] = [self._sizes()]
        # What happens to things that are heated, dropped ... (learned by `reasoning.play_with_things`)
        self.consequences: Optional[Consequences] = None

        # Build the multi-column Spiking Transformer cortex
        self.cortex = EventDrivenSpikingNetwork(seed=seed + 500)
        self._build_transformer_cortex()
        if self.sensory_first_grounded and len(self.sensory_brain.noun_word_to_slot) >= 4:
            self._calibrate_sensory_gain()

    def _sizes(self) -> Dict[str, int]:
        return {"n_nouns": self.n_nouns, "n_vocab": self.n_vocab, "n_heard": self.n_heard, "n_plans": self.n_plans}

    def grow(self, **sizes: int) -> None:
        """
        Grow the cortex to at least these sizes (`n_nouns`, `n_vocab`, `n_heard`, `n_plans`).
        Everything already learned stays exactly as it was.
        """
        wanted = {k: max(v, sizes.get(k, 0)) for k, v in self._sizes().items()}
        if wanted == self._sizes():
            return
        for k in range(self.n_vocab, wanted["n_vocab"]):
            word = f"<FREE_{k}>"   # takes a word when one is learned (see `add_spoken_word`)
            self.vocab.append(word)
            self.tok2id[word], self.id2tok[k] = k, word
        for name, value in wanted.items():
            setattr(self, name, value)
        old, self.cortex = self.cortex, EventDrivenSpikingNetwork(seed=self.seed + 500)
        self._build_transformer_cortex()
        self.cortex.inherit(old)
        self.growths.append(wanted)

    def add_spoken_word(self, word: str) -> int:
        """The neuron that says `word`; a free one if the word is new to speech."""
        if word not in self.tok2id:
            if not any(t.startswith(_FREE_WORDS) for t in self.vocab):
                self.grow(n_vocab=self.n_vocab + max(24, self.n_vocab // 4))
            tid = next(i for i, t in enumerate(self.vocab) if t.startswith(_FREE_WORDS))
            del self.tok2id[self.vocab[tid]]
            self.vocab[tid], self.tok2id[word], self.id2tok[tid] = word, tid, word
        return self.tok2id[word]

    def _notice_word(self, word: str) -> int:
        """The neuron that hears `word`; a free one if it was never heard before."""
        if word not in self.heard_words:
            if len(self.heard_words) >= self.n_heard:
                self.grow(n_heard=self.n_heard + max(96, self.n_heard // 4))
            self.heard_words[word] = len(self.heard_words)
        return self.heard_words[word]

    # Learning what words mean. Synapses onto a meaning settle where strengthening balances
    # weakening, so a word only gets a meaning that fits nearly every time it is used.
    WORD_LR = 0.10
    WORD_LR_END = 0.02
    WORD_LTD = 3.0
    WORD_THETA = 3.4
    WORD_EXPECTED = 0.5
    WORD_GAP_MS = 130.0  # pause between words, long enough for spike traces to fade
    WORD_BURST = tuple(1.0 + 2.3 * k for k in range(16))
    WORD_EVIDENCE = 0.42  # share of a word's synapses that acts while listening; too little to fire a meaning
    WORD_URGE = 3.1       # then this push to all meanings alike, so that the strongest one fires first
    WORD_URGE_MS = (38.0, 46.0)
    WORD_URGE_STEPS = 100

    def hear(self, words: Sequence[str]) -> List[Tuple[str, str]]:
        """
        Listen to words one after another; returns (word, meaning) for those that evoke one.
        Meanings first only gather evidence. If they could fire at once, a slightly shorter
        axon would beat a stronger synapse.
        """
        net = self.cortex
        known = [w for w in words if w in self.heard_words]
        if not known:
            return []
        start, sl = net.populations["HEARD_WORD"].start_idx, net.populations["MEANING"].slice
        n_meanings = sl.stop - sl.start
        steps = np.linspace(*self.WORD_URGE_MS, self.WORD_URGE_STEPS)
        within = np.arange(n_meanings) * (steps[1] - steps[0]) / (n_meanings + 1)
        push = (steps[:, None] + within).ravel()
        begins = np.arange(len(known))[:, None] * self.WORD_GAP_MS
        n_push = len(known) * len(push)
        times = np.concatenate([(begins + np.array(self.WORD_BURST)).ravel(), (begins + push).ravel()])
        neurons = np.concatenate([
            np.repeat([start + self.heard_words[w] for w in known], len(self.WORD_BURST)),
            np.tile(np.arange(sl.start, sl.stop), len(known) * len(steps)),
        ])
        currents = np.concatenate([
            np.full(len(known) * len(self.WORD_BURST), 1.85), np.full(n_push, self.WORD_URGE / len(steps)),
        ])
        order = np.argsort(times, kind="stable")
        sim = net.run(
            ext_times=times[order],
            ext_neurons=neurons[order].astype(np.int32),
            ext_currents=currents[order].astype(np.float32),
            t_max=len(known) * self.WORD_GAP_MS,
            max_spikes=20000,
            group_tx_gain=self._g_tx_hear_arr,
            backend=self.backend,
        )
        if sim.simultaneous_count:
            raise AssertionError("simultaneous spikes while listening")
        first: Dict[int, int] = {}
        for t, nid in zip(sim.spike_times, sim.spike_neurons):
            if sl.start <= nid < sl.stop:
                first.setdefault(int(t // self.WORD_GAP_MS), int(nid) - sl.start)
        return [(known[i], MEANINGS[m]) for i, m in sorted(first.items())]

    def _understand(self, parsed: ParsedPrompt) -> ParsedPrompt:
        """Replace what the hand-written parser says about which object is meant and what is done to it."""
        nouns = set(self._known_names())
        if self.operations is not None:  # which object is found in `_resolve_operations`, once the scene is in mind
            heard = self.hear([w for w in parsed.query_tokens if w not in nouns])
            act = next((m for _, m in heard if m in ACTION_MODES), "look_see")
            return replace(
                parsed, query_cues=[], negated_cues=[], position_cue=None, relation_cue=None, action_mode=act
            )
        qualities: List[Tuple[str, str]] = []
        negated: List[Tuple[str, str]] = []
        position = relation = act = None
        negate_next = False
        for _, meaning in self.hear([w for w in parsed.query_tokens if w not in nouns]):
            if meaning == NOT:
                negate_next = True
            elif meaning in _ATTR_TO_IDX:
                cues = negated if negate_next else qualities
                if (meaning, _HEAD_OF[meaning]) not in cues:
                    cues.append((meaning, _HEAD_OF[meaning]))
                negate_next = False
            elif meaning in POS_KEYS:
                position = position or meaning
            elif meaning in ACTION_MODES:
                act = act or meaning
            else:
                relation = relation or meaning
        if relation == "rel_other" and negated and not qualities:
            # "not the hot one, the other one" rejects the hot one once, not twice.
            qualities, negated = negated, []
        if not qualities and not negated and position is None:
            named = [w for w in parsed.query_tokens if w in parsed.scene_entities]
            if named:
                position = f"pos_{parsed.scene_entities.index(named[0])}"
            elif parsed.scene_entities:
                position = "pos_last"
        return replace(
            parsed, query_cues=qualities, negated_cues=negated, position_cue=position, relation_cue=relation,
            action_mode=act or "look_see",
        )

    def _described(
        self, words: Sequence[str], slots: Sequence[WorkingMemorySlotState], previous: Optional[int], lesson: bool = False
    ) -> Described:
        """What the words of a question describe, as maps over the objects in mind."""
        n = len(slots)
        keys = np.stack([sl.contrast_keys for sl in slots])
        places = np.eye(n)
        if previous is not None and not lesson and len(words) >= 2 and words[0] == "is":
            # In "is it not hot?", the quality is being asked about. It
            # should not compete with the subject for attention.
            if words[1] == "it" or (words[1] == "that" and "one" not in words
                                     and not any(sl.entity_name in words for sl in slots)):
                return [([], places[previous])]
        maps: Dict[str, Optional[np.ndarray]] = {a: keys[:, i] for a, i in _ATTR_TO_IDX.items()}
        maps.update({POS_KEYS[k]: places[min(k, n - 1)] for k in range(3)}, pos_last=places[-1])
        # Conversation may also have taught a word a grammatical role, e.g.
        # "not" can turn a claim around. Keep its learned effect for raw prompts.
        lit_by = {w: maps.get(meaning) for w, meaning in self.hear(list(dict.fromkeys(words)))
                  if meaning != NOT and meaning not in REL_KEYS}
        lit_by.update({sl.entity_name: places[i] for i, sl in enumerate(slots)})
        if previous is not None and not lesson:
            # A pronoun supplies a reference, so a learned step can still move
            # away from it. Before a name or in "the thing that is cold",
            # "that" is grammatical and must not shift the named object.
            lit_by["it"] = places[previous]
            lit_by["that"] = places[previous] if words and words[-1] == "that" else None
        return described_things(words, lit_by, previous, n, lesson)

    def _resolve_operations(
        self, parsed: ParsedPrompt, slots: Sequence[WorkingMemorySlotState], previous: Optional[int] = None,
    ) -> ParsedPrompt:
        """Resolve raw questions only. Conversation and causal answers supply their own target."""
        if self.operations is None:
            return parsed
        described = self._described(parsed.query_tokens, slots, previous)
        found = int(np.argmax(self.operations.evidence(described)))
        return replace(parsed, query_cues=[], position_cue=POS_KEYS[found], relation_cue=None)

    def learn_operations(self, lesson: WordLesson, lr: float) -> None:
        """Someone says a sentence and points at an object; words that describe nothing learn what they do."""
        slots = self.encode_scene_to_working_memory(lesson.scene)
        words = tokenize_text(lesson.question)
        self.operations.learn(self._described(words, slots, lesson.previous_slot, lesson=True), lesson.target_slot, lr)

    @staticmethod
    def _imagine(meanings: Sequence[str], keys: np.ndarray, previous_slot: Optional[int]) -> List[int]:
        """Objects that a series of meanings leads to; none if nothing was understood."""
        score = np.zeros(len(keys))
        sign, slot, relation = 1.0, previous_slot, None
        for m in meanings:
            if m == NOT:
                sign = -1.0
            elif m in _ATTR_TO_IDX:
                score += sign * keys[:, _ATTR_TO_IDX[m]]
                sign = 1.0
            elif m in POS_KEYS:
                slot = len(keys) - 1 if m == "pos_last" else POS_KEYS.index(m)
            elif m in REL_KEYS:
                relation = relation or m
        if score.any():
            slot = int(np.argmax(score))
        if slot is None:
            return []
        return related_slots(relation, slot, len(keys)) if relation else [slot]

    def learn_words(
        self, lesson: WordLesson, lr: float, settled: FrozenSet[str] = frozenset(), pointing: bool = True
    ) -> int:
        """
        Joint attention: someone says a sentence, points at an object and acts on it. For every word, each
        candidate meaning is tried out on the scene. Meanings that lead to the object pointed
        at fire just after the word (their synapse strengthens); meanings that lead elsewhere
        fire just before it (their synapse weakens). `settled` words keep their meaning.

        With `pointing=False` the brain guesses an object itself and is only told yes or no.
        """
        if not self.learned_attention:
            raise ValueError("this brain's attention is wired by hand; build it with learned_attention=True")
        slots = self.encode_scene_to_working_memory(lesson.scene)
        n = len(slots)
        keys = np.stack([sl.contrast_keys for sl in slots])
        words = tokenize_text(lesson.question)
        learning = [i for i, w in enumerate(words) if w.isalnum() and w not in settled]
        for i in learning:
            self._notice_word(words[i])

        # What the sentence means to the brain so far. Where that already leads to the right
        # object there is little left to learn from it.
        evoked = dict(self.hear(list(dict.fromkeys(words))))
        meanings = [evoked[w] for w in words if w in evoked]
        expected_act = next((m for m in meanings if m in ACTION_MODES), None) == lesson.action
        if expected_act and lesson.target_slot in self._imagine(meanings, keys, lesson.previous_slot):
            lr *= self.WORD_EXPECTED
        qualities = {
            i: _ATTR_TO_IDX[evoked[w]] for i, w in enumerate(words) if w in settled and evoked.get(w) in _ATTR_TO_IDX
        }
        anchor = lesson.previous_slot
        if qualities:
            anchor = int(np.argmax(keys[:, list(qualities.values())].sum(axis=1)))

        target = lesson.target_slot
        if not pointing:
            guess = int(self.rng.integers(n))
            if guess != target:
                others = [s for s in range(n) if s != guess]
                target = int(self.rng.choice(others))  # "no" leaves only the others to consider

        # How often each meaning should be strengthened (good) or weakened (bad) by this scene.
        rivals = [s for s in range(n) if s != target]
        good = np.zeros(len(MEANINGS))
        good[:N_ATTRS] = (keys[target] > keys[rivals]).mean(axis=0) * (keys[target] >= 0.36)
        for k, pos in enumerate(POS_KEYS):
            good[_MEANING_IDX[pos]] = (n - 1 if pos == "pos_last" else k) == target
        good[_MEANING_IDX[lesson.action]] = 1.0  # the act is seen, whatever object is meant
        bad = 1.0 - good
        for rel in REL_KEYS:
            i_rel = _MEANING_IDX[rel]
            led_to = related_slots(rel, anchor, n) if anchor is not None else []
            if target in led_to:
                good[i_rel] = 1.0 / len(led_to)
                bad[i_rel] = 0.5 * (1.0 - good[i_rel])  # vague, but not wrong
            elif anchor is None and settled:
                bad[i_rel] = 0.0  # the rest was not understood, so nothing can be concluded

        net = self.cortex
        word0, meaning0 = net.populations["HEARD_WORD"].start_idx, net.populations["MEANING"].start_idx
        i_not = _MEANING_IDX[NOT]
        ev: List[Tuple[float, int, float]] = []
        for k, i in enumerate(learning):
            t0 = k * self.WORD_GAP_MS
            following = min((j for j in qualities if j > i), default=None)
            if following is not None:
                sign = {j: (-1.0 if j == following else 1.0) for j in qualities}
                score = sum(sign[j] * keys[:, q] for j, q in qualities.items())
                good[i_not] = float(score[target] > score[rivals].max())
            else:
                good[i_not] = 0.0
            bad[i_not] = 0.0 if (settled and anchor is None) else 1.0 - good[i_not]
            if self.operations is not None:  # such words mean nothing by themselves, they do something
                unlisted = [i_not, *(_MEANING_IDX[r] for r in REL_KEYS)]
                good[unlisted], bad[unlisted] = 0.0, 1.0
            draw = self.rng.random(len(MEANINGS))
            ev.append((t0 + 3.0, word0 + self.heard_words[words[i]], 1.85))
            ev += [(t0 + 6.0 + 0.01 * m, meaning0 + int(m), 12.0) for m in np.nonzero(draw < good)[0]]
            ev += [(t0 + 1.0 + 0.01 * m, meaning0 + int(m), 12.0) for m in np.nonzero(draw >= 1.0 - bad)[0]]
        ev.sort()
        if not ev:
            return 0
        sim = net.run(
            ext_times=np.array([e[0] for e in ev]),
            ext_neurons=np.array([e[1] for e in ev], dtype=np.int32),
            ext_currents=np.array([e[2] for e in ev], dtype=np.float32),
            t_max=len(learning) * self.WORD_GAP_MS,
            enable_learning=True,
            group_lr=self._word_lr_arr * np.float32(lr),
            group_tx_gain=self._g_tx_silent_arr,
            a_plus=1.0,
            a_minus=self.WORD_LTD,
            ltd_inactive=0.0,
            backend=self.backend,
        )
        return sim.simultaneous_count

    def _sensory_state_version(self) -> Tuple[Any, ...]:
        br = self.sensory_brain
        return (
            br.total_experiences,
            br.sleep_cycles_completed,
            br.current_stage,
            len(br.episodic_buffer),
            id(br.net),
            int(br.net.is_lesioned.sum()),
            self.sensory_first_grounded,
            self.sensory_baseline_mean is not None,
        )

    def _get_recall_tx_arr(self, word: str) -> np.ndarray:
        br = self.sensory_brain
        if self._recall_tx_arr is None or self._recall_tx_groups != br.net.n_groups:
            tx_gains = br._retrieval_tx_gains(["language"], words=[word])
            for gname in br.net.group_order:
                if gname.startswith("LANG_ATTR->"):
                    tx_gains[gname] = 0.0
                elif gname.endswith("->MAC_HUB") and not gname.startswith("LANG_"):
                    tx_gains[gname] = 0.0
            self._recall_tx_arr = br.net.build_group_array(tx_gains, default=1.0)
            self._recall_tx_groups = br.net.n_groups
        return self._recall_tx_arr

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
            tr = self._recall_concept_imagery(w)
            vecs.append(_extract_grounded_28d_from_brain_trace(tr, sensory_grounded=True))
        mat = np.stack(vecs, axis=0)
        self.sensory_baseline_mean = mat.mean(axis=0).astype(np.float32)
        self.sensory_baseline_std = np.maximum(mat.std(axis=0), 0.06).astype(np.float32)

    def _recall_concept_imagery(self, word: str) -> BrainPerception:
        """
        Top-down noun-to-sensory mental imagery retrieval with Hasselmo / Hickok-Poeppel
        efference gating: suppresses Broca adjective output echo (LANG_ATTR->*) and
        sensory->MAC_HUB cross-talk echo loops so recalled sensory maps stay crisp.
        """
        br = self.sensory_brain
        slot = br.noun_word_to_slot.get(word)
        if slot is not None:
            ext_t = self._recall_ext_t
            ext_n = self._recall_ext_n
            ext_n.fill(br._noun_off + slot)
            ext_c = self._recall_ext_c
            active_mods = ["language"]
            tx_arg: Any = self._get_recall_tx_arr(word)
        else:
            ext_t, ext_n, ext_c, active_mods = br.build_external_spikes(
                words=[word], n_volleys=3, use_jitter=False,
            )
            tx_gains = br._retrieval_tx_gains(active_mods, words=[word])
            for gname in br.net.group_order:
                if gname.startswith("LANG_ATTR->"):
                    tx_gains[gname] = 0.0
                elif gname.endswith("->MAC_HUB") and not gname.startswith("LANG_"):
                    tx_gains[gname] = 0.0
            tx_arg = tx_gains

        stage = br.current_stage
        if stage in (1, 2, 3, 4):
            prev_lesion = br.net.is_lesioned.copy()
            if stage == 1:
                for p in ("S1_TOUCH", "GC_TASTE", "A1_SOUND", "MAC_HUB", "LANG_NOUN", "LANG_ATTR"):
                    br.net.is_lesioned[br.net.populations[p].slice] = 1
            elif stage == 2:
                for p in ("GC_TASTE", "A1_SOUND", "LANG_NOUN", "LANG_ATTR"):
                    br.net.is_lesioned[br.net.populations[p].slice] = 1
            elif stage == 3:
                for p in ("A1_SOUND", "LANG_NOUN", "LANG_ATTR"):
                    br.net.is_lesioned[br.net.populations[p].slice] = 1
            else:
                for p in ("LANG_NOUN", "LANG_ATTR"):
                    br.net.is_lesioned[br.net.populations[p].slice] = 1
            try:
                sim = br.net.run(
                    ext_t, ext_n, ext_c,
                    t_max=48.0,
                    max_spikes=7000,
                    reset_state=True,
                    enable_learning=False,
                    group_tx_gain=tx_arg,
                    backend="cpp" if self.use_cpp else "python",
                )
            finally:
                br.net.is_lesioned[:] = prev_lesion
        else:
            sim = br.net.run(
                ext_t, ext_n, ext_c,
                t_max=48.0,
                max_spikes=7000,
                reset_state=True,
                enable_learning=False,
                group_tx_gain=tx_arg,
                backend="cpp" if self.use_cpp else "python",
            )

        get_act = br.net.get_population_activity
        v_act = get_act(sim, "V_IT", latency_weight=0.40)
        s1_act = get_act(sim, "S1_TOUCH", latency_weight=0.40)
        gc_act = get_act(sim, "GC_TASTE", latency_weight=0.40)
        a1_act = get_act(sim, "A1_SOUND", latency_weight=0.40)
        noun_act = get_act(sim, "LANG_NOUN", latency_weight=0.40)
        attr_act = get_act(sim, "LANG_ATTR", latency_weight=0.40)
        activities = {
            "V_IT": v_act,
            "S1_TOUCH": s1_act,
            "GC_TASTE": gc_act,
            "A1_SOUND": a1_act,
            "MAC_HUB": get_act(sim, "MAC_HUB", latency_weight=0.40),
            "LANG_NOUN": noun_act,
            "LANG_ATTR": attr_act,
        }

        def decode_bank(act: np.ndarray, bank: np.ndarray, counts: np.ndarray) -> Optional[np.ndarray]:
            idx = np.nonzero((act > 0.0) & (counts > 0.0))[0]
            if idx.size == 0:
                return None
            weights = np.power(act[idx], 1.45)
            weights *= np.float32(1.0 / (float(weights.sum()) + 1e-8))
            if bank.ndim == 4:
                flat = bank[idx].reshape(idx.size, 1728)
                return np.clip((weights @ flat).reshape(24, 24, 3), 0.0, 1.0).astype(np.float32)
            return np.clip(weights @ bank[idx], 0.0, 1.0).astype(np.float32)

        imagined_image = decode_bank(v_act, br.gen_vis, br.gen_vis_count)
        imagined_touch = decode_bank(s1_act, br.gen_touch, br.gen_touch_count)
        imagined_taste = decode_bank(gc_act, br.gen_taste, br.gen_taste_count)
        imagined_sound = decode_bank(a1_act, br.gen_sound, br.gen_sound_count)

        noun_scores: List[Tuple[str, float]] = []
        nz_n = np.nonzero(noun_act > 0.0)[0]
        if nz_n.size > 0:
            n_words = br.noun_slot_to_word
            for s in nz_n:
                w = n_words[int(s)]
                if w is not None:
                    noun_scores.append((w, float(noun_act[s])))
            noun_scores.sort(key=lambda x: x[1], reverse=True)
            if noun_scores:
                tot_n = sum(v for _, v in noun_scores) + 1e-8
                noun_scores = [(w, v / tot_n) for w, v in noun_scores[:6]]

        attr_scores: List[Tuple[str, float]] = []
        nz_a = np.nonzero(attr_act > 0.0)[0]
        if nz_a.size > 0:
            a_words = br.attr_slot_to_word
            for s in nz_a:
                attr_scores.append((a_words[int(s)], float(attr_act[s])))
            attr_scores.sort(key=lambda x: x[1], reverse=True)
            if attr_scores:
                max_a = attr_scores[0][1] + 1e-8
                attr_scores = [(w, v / max_a) for w, v in attr_scores[:10]]

        return BrainPerception(
            sim=sim,
            stage_id=stage,
            input_modalities=active_mods,
            imagined_image=imagined_image,
            imagined_touch=imagined_touch,
            imagined_taste=imagined_taste,
            imagined_sound=imagined_sound,
            predicted_nouns=noun_scores,
            predicted_attributes=attr_scores,
            region_spike_counts={},
            region_first_spike_ms={},
            region_active_fractions={},
            activities=activities,
        )

    @property
    def total_neurons(self) -> int:
        return int(self.sensory_brain.net.n_neurons + self.cortex.n_neurons)

    @property
    def total_synapses(self) -> int:
        return int(self.sensory_brain.net.n_synapses + self.cortex.n_synapses)

    def _build_transformer_cortex(self) -> None:
        net = self.cortex
        n_nouns, n_vocab, n_plans = self.n_nouns, self.n_vocab, self.n_plans

        # ---- 1. Working-Memory Context Hypercolumns (4 slots) ----
        for s in range(MAX_WM_SLOTS):
            net.add_population(f"WM_KEY_{s}", f"WM_SLOT_{s}", N_ATTRS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.05, heterogeneity=0.0)
            net.add_population(f"TIME_CELL_{s}", f"WM_SLOT_{s}", 4, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.05, heterogeneity=0.0)
            net.add_population(f"WM_VAL_NOUN_{s}", f"WM_SLOT_{s}", n_nouns, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.05, heterogeneity=0.0)
            net.add_population(f"WM_VAL_ATTR_{s}", f"WM_SLOT_{s}", N_ATTRS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.05, heterogeneity=0.0)

        # ---- 2. 6 Multi-Head Query Input Columns ----
        net.add_population("Q_VIS", "ATTN_Q", 8, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("Q_TOUCH", "ATTN_Q", 9, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("Q_TASTE", "ATTN_Q", 8, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("Q_SOUND", "ATTN_Q", 3, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("Q_POS", "ATTN_Q", 4, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("Q_ACTION", "ATTN_Q", len(ACTION_MODES), is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, tau_trace_pre=7.0, heterogeneity=0.0)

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
                f"VAL_GATE_NOUN_{s}", "VALUE_ROUTER", n_nouns,
                tau_m=9.5, tau_theta=18.0, tau_ref=2.5, theta_base=1.42, theta_adapt_inc=0.15, heterogeneity=0.01,
            )
            net.add_population(
                f"VAL_GATE_ATTR_{s}", "VALUE_ROUTER", N_ATTRS,
                tau_m=9.5, tau_theta=18.0, tau_ref=2.5, theta_base=1.42, theta_adapt_inc=0.15, heterogeneity=0.01,
            )

        net.add_population(
            "RESIDUAL_NOUN", "RESIDUAL", n_nouns,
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
            tau_m=14.0, tau_theta=18.0, tau_ref=2.0, theta_base=1.00, theta_adapt_inc=0.12, heterogeneity=0.008,
        )
        net.add_population(
            "THOUGHT_FFN", "THOUGHT_FFN", N_ATTRS * 2,
            tau_m=12.0, tau_theta=18.0, tau_ref=2.5, theta_base=1.38, theta_adapt_inc=0.22, heterogeneity=0.01,
        )
        net.add_population(
            "THOUGHT_INH", "THOUGHT_FFN", 10, is_inhibitory=True,
            tau_m=12.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.95, theta_adapt_inc=0.02, heterogeneity=0.01,
        )
        net.add_population(
            "THOUGHT_OPP_INH", "THOUGHT_FFN", len(_OPPONENT_PAIRS) * 2, is_inhibitory=True,
            tau_m=8.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.72, theta_adapt_inc=0.02, heterogeneity=0.005,
        )

        # ---- 6. Layer 3: Autoregressive Causal Language Generator (LM_HEAD + 84-Neuron Hidden Plan FFN) ----
        net.add_population("GEN_PREV_TOK", "LM_GEN", n_vocab, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("GEN_STEP_TIME", "LM_GEN", N_GEN_STEPS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("GEN_PLAN_CTX", "LM_GEN", n_plans, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("GEN_ENTITY_BRIDGE", "LM_GEN", n_nouns, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("GEN_ATTR1_BRIDGE", "LM_GEN", N_ATTRS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("GEN_ATTR2_BRIDGE", "LM_GEN", N_ATTRS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)

        # Hidden Layer-3 Syntactic Plan Column: 6 plans x 14 steps = 84 NMDA coincidence pyramidal neurons
        net.add_population(
            "LM_PLAN_HID", "LM_GEN", n_plans * N_GEN_STEPS,
            tau_m=10.0, tau_theta=18.0, tau_ref=2.0, theta_base=1.42, theta_adapt_inc=0.18, heterogeneity=0.005,
        )
        # Biophysical Cortical Slot-Routing Control: [0: SYNTAX_MODE, 1: ENTITY_SLOT, 2: ATTR1_SLOT, 3: ATTR2_SLOT]
        net.add_population(
            "LM_ROUTE_CTRL", "LM_GEN", 4,
            tau_m=10.0, tau_theta=18.0, tau_ref=4.5, theta_base=0.95, theta_adapt_inc=0.80, heterogeneity=0.002,
        )
        net.add_population(
            "LM_ROUTE_INH", "LM_GEN", 4, is_inhibitory=True,
            tau_m=8.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.70, theta_adapt_inc=0.02, heterogeneity=0.002,
        )
        # Dendritic NMDA Content Gate Columns (strictly subthreshold without LM_ROUTE_CTRL coincidence!)
        net.add_population(
            "ENT_GATE", "LM_GEN", n_nouns,
            tau_m=10.0, tau_theta=18.0, tau_ref=3.0, theta_base=1.38, theta_adapt_inc=0.35, heterogeneity=0.003,
        )
        net.add_population(
            "A1_GATE", "LM_GEN", N_ATTRS,
            tau_m=10.0, tau_theta=18.0, tau_ref=3.0, theta_base=1.38, theta_adapt_inc=0.35, heterogeneity=0.003,
        )
        net.add_population(
            "A2_GATE", "LM_GEN", N_ATTRS,
            tau_m=10.0, tau_theta=18.0, tau_ref=3.0, theta_base=1.38, theta_adapt_inc=0.35, heterogeneity=0.003,
        )
        net.add_population(
            "LM_OUT", "LM_GEN", n_vocab,
            tau_m=14.0, tau_theta=18.0, tau_ref=2.5, theta_base=1.38, theta_adapt_inc=0.25, heterogeneity=0.003,
        )
        net.add_population(
            "LM_INH", "LM_GEN", 12, is_inhibitory=True,
            tau_m=10.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.72, theta_adapt_inc=0.02, heterogeneity=0.005,
        )

        # ===================== SYNAPTIC TRACT WIRING =====================
        # 1. Dendritic Q-K Coincidence Tracts (Heads 0..3 sensory + Head 4 position)
        q_pop_map = _Q_POP_MAP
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

        # 2. Topographic TRN Lateral Cross-Slot Inhibition (first winning SLOT_GATE spike immediately clamps losing slots!)
        for s in range(MAX_WM_SLOTS):
            net.add_projection(f"SLOT_GATE_{s}->TRN_{s}", f"SLOT_GATE_{s}", f"TRN_INH_{s}", connectivity=1.0, w_init_range=(0.85, 0.85), w_min=0.0, w_max=1.5, delay_range=(0.06, 0.12))
            for s_other in range(MAX_WM_SLOTS):
                if s_other == s:
                    continue
                net.add_projection(f"TRN_{s}->SLOT_GATE_{s_other}", f"TRN_INH_{s}", f"SLOT_GATE_{s_other}", connectivity=1.0, w_init_range=(-2.50, -2.50), w_min=-4.0, w_max=0.0, delay_range=(0.06, 0.12))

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
        net.add_projection("Q_ACTION->ACTION_MOD_GATE", "Q_ACTION", "ACTION_MOD_GATE", connectivity=1.0, w_init_range=(0.03, 0.06), w_min=0.0, w_max=1.25, delay_range=(1.0, 1.35))

        # Layer 2 Thought FFN: NMDA coincidence of RESIDUAL_ATTR (0.85) + ACTION_MOD_GATE (0.85) >= 1.38
        w_ffn = np.zeros((N_ATTRS, N_ATTRS * 2), dtype=np.float32)
        for a in range(N_ATTRS):
            w_ffn[a, 2 * a] = 0.85
            w_ffn[a, 2 * a + 1] = 0.85
        net.add_projection("RES_ATTR->THOUGHT_FFN", "RESIDUAL_ATTR", "THOUGHT_FFN", weights_matrix=w_ffn, w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))
        net.add_projection("ACT_GATE->THOUGHT_FFN", "ACTION_MOD_GATE", "THOUGHT_FFN", weights_matrix=w_ffn, w_min=0.0, w_max=2.0, delay_range=(1.0, 1.25))

        # Thought FFN k-WTA + GABAergic Reciprocal Opponent Interneurons (prevents opponent contradictions!)
        net.add_projection("THOUGHT->INH", "THOUGHT_FFN", "THOUGHT_INH", connectivity=1.0, w_init_range=(0.55, 0.55), w_min=0.0, w_max=1.0, delay_range=(1.45, 1.75))
        net.add_projection("THOUGHT_INH->THOUGHT", "THOUGHT_INH", "THOUGHT_FFN", connectivity=1.0, w_init_range=(-0.75, -0.75), w_min=-2.0, w_max=0.0, delay_range=(0.08, 0.15))

        w_ffn2opp = np.zeros((N_ATTRS * 2, len(_OPPONENT_PAIRS) * 2), dtype=np.float32)
        w_opp2ffn = np.zeros((len(_OPPONENT_PAIRS) * 2, N_ATTRS * 2), dtype=np.float32)
        for p_i, (a_i, b_i) in enumerate(_OPPONENT_PAIRS):
            inh_ab = 2 * p_i
            inh_ba = 2 * p_i + 1
            w_ffn2opp[2 * a_i, inh_ab] = 0.95
            w_ffn2opp[2 * a_i + 1, inh_ab] = 0.95
            w_opp2ffn[inh_ab, 2 * b_i] = -2.80
            w_opp2ffn[inh_ab, 2 * b_i + 1] = -2.80

            w_ffn2opp[2 * b_i, inh_ba] = 0.95
            w_ffn2opp[2 * b_i + 1, inh_ba] = 0.95
            w_opp2ffn[inh_ba, 2 * a_i] = -2.80
            w_opp2ffn[inh_ba, 2 * a_i + 1] = -2.80
        net.add_projection("THOUGHT->OPP_INH", "THOUGHT_FFN", "THOUGHT_OPP_INH", weights_matrix=w_ffn2opp, w_min=0.0, w_max=2.0, delay_range=(0.06, 0.12))
        net.add_projection("OPP_INH->THOUGHT", "THOUGHT_OPP_INH", "THOUGHT_FFN", weights_matrix=w_opp2ffn, w_min=-4.0, w_max=0.0, delay_range=(0.06, 0.12))

        # 5. Layer 3: Hidden Syntactic Plan FFN + Biophysical Spiking Slot-Routing Circuit
        w_pl = np.zeros((n_plans, n_plans * N_GEN_STEPS), dtype=np.float32)
        w_st = np.zeros((N_GEN_STEPS, n_plans * N_GEN_STEPS), dtype=np.float32)
        for p_i in range(n_plans):
            for s_k in range(N_GEN_STEPS):
                hid = p_i * N_GEN_STEPS + s_k
                w_pl[p_i, hid] = 0.86
                w_st[s_k, hid] = 0.86
        net.add_projection("GEN_PLAN->LM_HID", "GEN_PLAN_CTX", "LM_PLAN_HID", weights_matrix=w_pl, w_min=0.0, w_max=2.0, delay_range=(0.85, 1.05))
        net.add_projection("GEN_STEP->LM_HID", "GEN_STEP_TIME", "LM_PLAN_HID", weights_matrix=w_st, w_min=0.0, w_max=2.0, delay_range=(0.85, 1.05))

        # Plastic Cortical Slot-Routing Tracts (LM_PLAN_HID + GEN_PREV_TOK -> LM_ROUTE_CTRL, learned via local STDP!)
        net.add_projection("LM_HID->ROUTE", "LM_PLAN_HID", "LM_ROUTE_CTRL", connectivity=1.0, w_init_range=(0.005, 0.015), w_min=0.0, w_max=1.15, delay_range=(0.45, 0.58))
        net.add_projection("GEN_PREV->ROUTE", "GEN_PREV_TOK", "LM_ROUTE_CTRL", connectivity=1.0, w_init_range=(0.005, 0.015), w_min=0.0, w_max=0.50, delay_range=(1.35, 1.48))
        net.add_projection("ROUTE->ROUTE_INH", "LM_ROUTE_CTRL", "LM_ROUTE_INH", connectivity=1.0, w_init_range=(0.85, 0.85), w_min=0.0, w_max=1.0, delay_range=(0.06, 0.10))
        net.add_projection("ROUTE_INH->ROUTE", "LM_ROUTE_INH", "LM_ROUTE_CTRL", connectivity=1.0, w_init_range=(-1.80, -1.80), w_min=-2.5, w_max=0.0, delay_range=(0.06, 0.10))

        # SYNTAX_MODE (neuron 0) dendritic facilitation onto LM_OUT (LM_HID + GEN_PREV <= 1.20 < 1.38 alone; +0.78 >= 1.38!)
        w_rsyn = np.zeros((4, n_vocab), dtype=np.float32)
        w_rsyn[0, :N_VOCAB if self.sprouts_speech else n_vocab] = 0.78
        net.add_projection("ROUTE_SYN->LM_OUT", "LM_ROUTE_CTRL", "LM_OUT", weights_matrix=w_rsyn, w_min=0.0, w_max=1.0, delay_range=(0.85, 1.00))

        # Plastic STDP syntax tracts onto LM_OUT (strictly subthreshold without ROUTE_SYN!)
        # The words it was born with are linked to each other from the start. Words learned later sprout
        # a synapse only when it is needed (`_sprout_speech`): with all pairs, synapses would grow with
        # the square of the vocabulary.
        def syntax_weights(n_pre: int) -> Dict[str, Any]:
            if n_vocab == N_VOCAB or not self.sprouts_speech:
                return {"connectivity": 1.0, "w_init_range": (0.005, 0.015)}
            w = np.zeros((n_pre, n_vocab), dtype=np.float32)
            old = min(n_pre, N_VOCAB) if n_pre == n_vocab else n_pre
            w[:old, :N_VOCAB] = net.rng.uniform(0.005, 0.015, size=(old, N_VOCAB))
            return {"weights_matrix": w}

        net.add_projection("LM_HID->LM_OUT", "LM_PLAN_HID", "LM_OUT", **syntax_weights(n_plans * N_GEN_STEPS), w_min=0.0, w_max=0.72, delay_range=(1.80, 2.00))
        net.add_projection("GEN_PREV->LM_OUT", "GEN_PREV_TOK", "LM_OUT", **syntax_weights(n_vocab), w_min=0.0, w_max=0.48, delay_range=(2.75, 2.95))

        # NMDA Dendritic Content Gates: Bridge (0.85) + LM_ROUTE_CTRL[slot] (0.85) >= 1.38
        net.add_projection("GEN_ENT->ENT_GATE", "GEN_ENTITY_BRIDGE", "ENT_GATE", one_to_one=True, w_init_range=(0.85, 0.85), w_min=0.0, w_max=1.2, delay_range=(0.90, 1.05))
        w_rent = np.zeros((4, n_nouns), dtype=np.float32)
        w_rent[1, :] = 0.85
        net.add_projection("ROUTE->ENT_GATE", "LM_ROUTE_CTRL", "ENT_GATE", weights_matrix=w_rent, w_min=0.0, w_max=1.2, delay_range=(0.50, 0.65))

        net.add_projection("GEN_A1->A1_GATE", "GEN_ATTR1_BRIDGE", "A1_GATE", one_to_one=True, w_init_range=(0.85, 0.85), w_min=0.0, w_max=1.2, delay_range=(0.90, 1.05))
        w_ra1 = np.zeros((4, N_ATTRS), dtype=np.float32)
        w_ra1[2, :] = 0.85
        net.add_projection("ROUTE->A1_GATE", "LM_ROUTE_CTRL", "A1_GATE", weights_matrix=w_ra1, w_min=0.0, w_max=1.2, delay_range=(0.50, 0.65))

        net.add_projection("GEN_A2->A2_GATE", "GEN_ATTR2_BRIDGE", "A2_GATE", one_to_one=True, w_init_range=(0.85, 0.85), w_min=0.0, w_max=1.2, delay_range=(0.90, 1.05))
        w_ra2 = np.zeros((4, N_ATTRS), dtype=np.float32)
        w_ra2[3, :] = 0.85
        net.add_projection("ROUTE->A2_GATE", "LM_ROUTE_CTRL", "A2_GATE", weights_matrix=w_ra2, w_min=0.0, w_max=1.2, delay_range=(0.50, 0.65))

        # Gated Entity & Attribute Arcuate-Fasciculus Bridges -> LM_OUT
        w_ent = np.zeros((n_nouns, n_vocab), dtype=np.float32)
        for slot in range(n_nouns):
            w_name = self.sensory_brain.noun_slot_to_word[slot] if slot < len(self.sensory_brain.noun_slot_to_word) else None
            tok_name = w_name if (w_name and w_name in self.tok2id) else f"<NEW_{max(0, min(5, slot - 30))}>"
            # A placeholder may have become a word since; the synapse moves when the slot gets its name
            w_ent[slot, self.tok2id.get(tok_name, TOKEN_TO_ID.get(tok_name, 0))] = 0.15
        net.add_projection("ENT_GATE->LM_OUT", "ENT_GATE", "LM_OUT", weights_matrix=w_ent, w_min=0.0, w_max=1.78, delay_range=(0.85, 1.05))

        w_a = np.zeros((N_ATTRS, n_vocab), dtype=np.float32)
        for i, a_word in enumerate(ATTRIBUTE_WORDS):
            w_a[i, self.tok2id[a_word]] = 0.15
        net.add_projection("A1_GATE->LM_OUT", "A1_GATE", "LM_OUT", weights_matrix=w_a, w_min=0.0, w_max=1.78, delay_range=(0.85, 1.05))
        net.add_projection("A2_GATE->LM_OUT", "A2_GATE", "LM_OUT", weights_matrix=w_a.copy(), w_min=0.0, w_max=1.78, delay_range=(0.85, 1.05))

        # LM_OUT fast lateral k-WTA
        net.add_projection("LM_OUT->INH", "LM_OUT", "LM_INH", connectivity=1.0, w_init_range=(0.75, 0.75), w_min=0.0, w_max=1.0, delay_range=(0.06, 0.10))
        # A new word only needs holding back once it takes part in syntax, so that is when it gets these synapses.
        # (Weights are drawn at random even though they are all equal, so that all later delays stay the same.)
        calm: Dict[str, Any] = {"connectivity": 1.0, "w_init_range": (-1.60, -1.60)}
        if n_vocab > N_VOCAB and self.sprouts_speech:
            w_calm = np.zeros((net.populations["LM_INH"].size, n_vocab), dtype=np.float32)
            w_calm[:, :N_VOCAB] = -1.60
            calm = {"weights_matrix": w_calm}
        net.add_projection("LM_INH->LM_OUT", "LM_INH", "LM_OUT", **calm, w_min=-2.5, w_max=0.0, delay_range=(0.06, 0.10))

        # 6. Biophysical GABAergic Negation Attention Microcircuit ("not hot" -> Q_NEG -> NEG_COINC_s -> NEG_GABA_s -| SLOT_GATE_s)
        # Appended strictly at the end so all existing neuron/synapse indices remain backward-compatible with prior checkpoints!
        net.add_population("Q_NEG", "ATTN_Q", N_ATTRS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        for s in range(MAX_WM_SLOTS):
            net.add_population(
                f"NEG_COINC_{s}", "TRN_GATE", N_ATTRS,
                tau_m=8.0, tau_theta=18.0, tau_ref=2.5, theta_base=1.42, theta_adapt_inc=0.18, heterogeneity=0.01,
            )
            net.add_population(
                f"NEG_GABA_{s}", "TRN_GATE", 4, is_inhibitory=True,
                tau_m=10.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.72, theta_adapt_inc=0.02, heterogeneity=0.01,
            )
            # NMDA coincidence: WM_KEY_s (0.86) + Q_NEG (0.86) >= 1.42 fires ONLY if slot s has the negated attribute!
            net.add_projection(f"K_NEG_{s}->NEG_COINC", f"WM_KEY_{s}", f"NEG_COINC_{s}", one_to_one=True, w_init_range=(0.86, 0.86), w_min=0.0, w_max=2.0, delay_range=(0.85, 1.05))
            net.add_projection(f"Q_NEG->NEG_COINC_{s}", "Q_NEG", f"NEG_COINC_{s}", one_to_one=True, w_init_range=(0.86, 0.86), w_min=0.0, w_max=2.0, delay_range=(0.85, 1.05))
            # Excitatory pyramidal -> GABAergic interneuron -> inhibitory hyperpolarization of SLOT_GATE_s (strict Dale's Law!)
            net.add_projection(f"NEG_COINC_{s}->NEG_GABA", f"NEG_COINC_{s}", f"NEG_GABA_{s}", connectivity=1.0, w_init_range=(0.90, 0.90), w_min=0.0, w_max=2.0, delay_range=(0.08, 0.14))
            net.add_projection(f"NEG_GABA_{s}->SLOT_GATE", f"NEG_GABA_{s}", f"SLOT_GATE_{s}", connectivity=1.0, w_init_range=(-2.80, -2.80), w_min=-4.0, w_max=0.0, delay_range=(0.08, 0.14))

        # ---- 7. Layer-2 Relational Cross-Slot Attention Microcircuit (Biophysical Slot-to-Slot Routing) ----
        # Appended after core cortical populations/synapses so prior checkpoints remain 100% index-compatible.
        # Implements "the other one", "next to / beside the X one", "left/before", "right/after" via:
        #   - NMDA coincidence bridges: SLOT_GATE_{src} + Q_REL[r] -> REL_BRIDGE_{r}[dst]
        #   - GABAergic anchor self-inhibition: SLOT_GATE_{s} -> REL_SELF_INH[s] -| REL_SLOT_GATE_{s}
        #   - PFC occupancy gating: WM_OCCUPANCY[dst] + REL_BRIDGE_{r}[dst] -> REL_SLOT_GATE_{dst}
        #   - Fast lateral k-WTA: REL_SLOT_GATE_{s} <-> REL_TRN_INH_{s} -| REL_SLOT_GATE_{other}
        #   - Value routing: REL_SLOT_GATE_{s} -> VAL_GATE_NOUN_{s} / VAL_GATE_ATTR_{s}
        net.add_population("Q_REL", "REL_ATTN", len(REL_KEYS), is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        net.add_population("WM_OCCUPANCY", "REL_ATTN", MAX_WM_SLOTS, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, heterogeneity=0.0)
        rel_short_names = ("other", "adjacent", "left", "right")
        for r_name in rel_short_names:
            net.add_population(
                f"REL_BRIDGE_{r_name}", "REL_ATTN", MAX_WM_SLOTS,
                tau_m=10.0, tau_theta=18.0, tau_ref=2.5, theta_base=1.42, theta_adapt_inc=0.18, heterogeneity=0.008,
            )
        net.add_population(
            "REL_SELF_INH", "REL_ATTN", MAX_WM_SLOTS, is_inhibitory=True,
            tau_m=10.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.72, theta_adapt_inc=0.02, heterogeneity=0.005,
        )
        for s in range(MAX_WM_SLOTS):
            net.add_population(
                f"REL_SLOT_GATE_{s}", "REL_ATTN", 8,
                tau_m=10.0, tau_theta=14.0, tau_ref=2.2, theta_base=1.42, theta_adapt_inc=0.14, heterogeneity=0.01,
            )
            net.add_population(
                f"REL_TRN_INH_{s}", "REL_ATTN", 4, is_inhibitory=True,
                tau_m=12.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.72, theta_adapt_inc=0.02, heterogeneity=0.01,
            )

        for r_idx, r_name in enumerate(rel_short_names):
            w_qr = np.zeros((len(REL_KEYS), MAX_WM_SLOTS), dtype=np.float32)
            w_qr[r_idx, :] = 0.86
            net.add_projection(f"Q_REL->REL_BR_{r_name}", "Q_REL", f"REL_BRIDGE_{r_name}", weights_matrix=w_qr, w_min=0.0, w_max=2.0, delay_range=(0.75, 0.95))

            for s_src in range(MAX_WM_SLOTS):
                w_sb = np.zeros((8, MAX_WM_SLOTS), dtype=np.float32)
                for s_dst in range(MAX_WM_SLOTS):
                    if r_name == "other" and s_dst != s_src:
                        w_sb[:, s_dst] = 0.11
                    elif r_name == "adjacent" and abs(s_dst - s_src) == 1:
                        w_sb[:, s_dst] = 0.11
                    elif r_name == "left" and s_dst == s_src - 1:
                        w_sb[:, s_dst] = 0.11
                    elif r_name == "right" and s_dst == s_src + 1:
                        w_sb[:, s_dst] = 0.11
                if np.any(w_sb > 0.0):
                    net.add_projection(
                        f"SG_{s_src}->REL_BR_{r_name}", f"SLOT_GATE_{s_src}", f"REL_BRIDGE_{r_name}",
                        weights_matrix=w_sb, w_min=0.0, w_max=1.5, delay_range=(0.80, 1.05),
                    )

            for s_dst in range(MAX_WM_SLOTS):
                w_br2rsg = np.zeros((MAX_WM_SLOTS, 8), dtype=np.float32)
                w_br2rsg[s_dst, :] = 0.90
                net.add_projection(
                    f"REL_BR_{r_name}->RSG_{s_dst}", f"REL_BRIDGE_{r_name}", f"REL_SLOT_GATE_{s_dst}",
                    weights_matrix=w_br2rsg, w_min=0.0, w_max=2.0, delay_range=(0.85, 1.10),
                )

        for s in range(MAX_WM_SLOTS):
            w_occ = np.zeros((MAX_WM_SLOTS, 8), dtype=np.float32)
            w_occ[s, :] = 0.85
            net.add_projection(f"WM_OCC->RSG_{s}", "WM_OCCUPANCY", f"REL_SLOT_GATE_{s}", weights_matrix=w_occ, w_min=0.0, w_max=2.0, delay_range=(0.80, 1.00))

            w_self = np.zeros((8, MAX_WM_SLOTS), dtype=np.float32)
            w_self[:, s] = 0.25
            net.add_projection(f"SG_{s}->REL_SELF_INH", f"SLOT_GATE_{s}", "REL_SELF_INH", weights_matrix=w_self, w_min=0.0, w_max=1.5, delay_range=(0.08, 0.14))

            w_sinh = np.zeros((MAX_WM_SLOTS, 8), dtype=np.float32)
            w_sinh[s, :] = -2.80
            net.add_projection(f"REL_SELF_INH->RSG_{s}", "REL_SELF_INH", f"REL_SLOT_GATE_{s}", weights_matrix=w_sinh, w_min=-4.0, w_max=0.0, delay_range=(0.08, 0.14))

            net.add_projection(f"RSG_{s}->REL_TRN_{s}", f"REL_SLOT_GATE_{s}", f"REL_TRN_INH_{s}", connectivity=1.0, w_init_range=(0.85, 0.85), w_min=0.0, w_max=1.5, delay_range=(0.06, 0.12))
            for s_other in range(MAX_WM_SLOTS):
                if s_other == s:
                    continue
                net.add_projection(
                    f"REL_TRN_{s}->RSG_{s_other}", f"REL_TRN_INH_{s}", f"REL_SLOT_GATE_{s_other}",
                    connectivity=1.0, w_init_range=(-2.50, -2.50), w_min=-4.0, w_max=0.0, delay_range=(0.06, 0.12),
                )

            net.add_projection(f"RSG_{s}->VG_N", f"REL_SLOT_GATE_{s}", f"VAL_GATE_NOUN_{s}", connectivity=1.0, w_init_range=(0.10, 0.10), w_min=0.0, w_max=0.5, delay_range=(1.0, 1.25))
            net.add_projection(f"RSG_{s}->VG_A", f"REL_SLOT_GATE_{s}", f"VAL_GATE_ATTR_{s}", connectivity=1.0, w_init_range=(0.10, 0.10), w_min=0.0, w_max=0.5, delay_range=(1.0, 1.25))

        # ---- 8. Learned word meanings: any heard word can come to evoke any meaning ----
        if self.learned_attention:
            net.add_population("HEARD_WORD", "WORD_MEANING", self.n_heard, is_input=True, tau_m=12.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.05, heterogeneity=0.0)
            net.add_population("MEANING", "WORD_MEANING", len(MEANINGS), tau_m=20.0, tau_theta=20.0, tau_ref=3.0, theta_base=self.WORD_THETA, theta_adapt_inc=0.2, heterogeneity=0.005)
            net.add_population("MEANING_INH", "WORD_MEANING", 4, is_inhibitory=True, tau_m=10.0, tau_theta=10.0, tau_ref=1.0, theta_base=0.72, theta_adapt_inc=0.02, heterogeneity=0.005)
            net.add_projection("HEARD_WORD->MEANING", "HEARD_WORD", "MEANING", connectivity=1.0, w_init_range=(0.10, 0.20), w_min=0.0, w_max=1.0, delay_range=(1.0, 1.25))
            net.add_projection("MEANING->INH", "MEANING", "MEANING_INH", connectivity=1.0, w_init_range=(0.90, 0.90), w_min=0.0, w_max=1.0, delay_range=(0.06, 0.10))
            net.add_projection("MEANING_INH->MEANING", "MEANING_INH", "MEANING", connectivity=1.0, w_init_range=(-3.0, -3.0), w_min=-4.0, w_max=0.0, delay_range=(0.06, 0.10))

        # ---- 9. Told-Description Memory (object x action -> the words heard for it) ----
        # A conjunctive cell fires only when the attended object (0.95) and the action (0.55) coincide;
        # repeated action volleys alone stay below 1.30. Its outgoing synapses start near zero, so an
        # object/action pair that was never described stays silent and speech falls back to the senses.
        net.add_population(
            "TOLD_CONJ", "TOLD_MEM", n_nouns * len(ACTION_MODES),
            tau_m=6.0, tau_theta=18.0, tau_ref=3.0, theta_base=1.30, theta_adapt_inc=0.30, heterogeneity=0.005,
        )
        for role in (1, 2):
            net.add_population(
                f"TOLD_ATTR{role}", "TOLD_MEM", N_ATTRS,
                tau_m=10.0, tau_theta=18.0, tau_ref=3.0, theta_base=0.80, theta_adapt_inc=0.30, heterogeneity=0.005,
            )
        w_noun = np.zeros((n_nouns, n_nouns * len(ACTION_MODES)), dtype=np.float32)
        w_act = np.zeros((len(ACTION_MODES), n_nouns * len(ACTION_MODES)), dtype=np.float32)
        for slot in range(n_nouns):
            for a_i in range(len(ACTION_MODES)):
                cell = slot * len(ACTION_MODES) + a_i
                w_noun[slot, cell] = 0.95
                w_act[a_i, cell] = 0.55
        net.add_projection("RES_NOUN->TOLD_CONJ", "RESIDUAL_NOUN", "TOLD_CONJ", weights_matrix=w_noun, w_min=0.0, w_max=2.0, delay_range=(0.85, 1.05))
        net.add_projection("Q_ACTION->TOLD_CONJ", "Q_ACTION", "TOLD_CONJ", weights_matrix=w_act, w_min=0.0, w_max=2.0, delay_range=(0.85, 1.05))
        for role in (1, 2):
            net.add_projection(
                f"TOLD_CONJ->ATTR{role}", "TOLD_CONJ", f"TOLD_ATTR{role}",
                connectivity=1.0, w_init_range=(0.005, 0.015), w_min=0.0, w_max=1.40, delay_range=(0.85, 1.05),
            )

        # Word-order habit: how often each word was heard first (or second) for an action. The three
        # action volleys summate, so a stronger habit fires its neuron earlier and more often.
        for role in (1, 2):
            net.add_population(
                f"ORDER_ATTR{role}", "TOLD_MEM", N_ATTRS,
                tau_m=12.0, tau_theta=18.0, tau_ref=2.0, theta_base=0.40, theta_adapt_inc=0.10, heterogeneity=0.005,
            )
            net.add_projection(
                f"Q_ACTION->ORDER{role}", "Q_ACTION", f"ORDER_ATTR{role}",
                connectivity=1.0, w_init_range=(0.005, 0.015), w_min=0.0, w_max=1.00, delay_range=(0.85, 1.05),
            )

        net.compile()

        pop_by_id: List[Tuple[str, str, bool]] = [("", "", False)] * net.n_neurons
        for p in net.populations.values():
            entry = (p.name, p.region, p.is_inhibitory)
            for nid in range(p.start_idx, p.end_idx):
                pop_by_id[nid] = entry
        self._pop_by_id: List[Tuple[str, str, bool]] = pop_by_id
        lm_keep = {
            gn for gn, grp in net.groups.items()
            if net.populations[grp.pre_pop].region == "LM_GEN"
            or net.populations[grp.post_pop].region == "LM_GEN"
        }
        rel_groups = {
            gn for gn, grp in net.groups.items()
            if net.populations[grp.pre_pop].region == "REL_ATTN"
            or net.populations[grp.post_pop].region == "REL_ATTN"
        }
        l1_val_gates = {f"SG_{s}->VG_N" for s in range(MAX_WM_SLOTS)} | {f"SG_{s}->VG_A" for s in range(MAX_WM_SLOTS)}
        self._g_tx_attn: Dict[str, float] = {gn: 0.0 for gn in (lm_keep | rel_groups)}
        self._g_tx_attn_rel: Dict[str, float] = {gn: 0.0 for gn in (lm_keep | l1_val_gates)}
        if self.learned_attention:
            hearing = {"HEARD_WORD->MEANING", "MEANING->INH", "MEANING_INH->MEANING"}
            heard = {gn: float(gn in hearing) for gn in net.groups}
            heard["HEARD_WORD->MEANING"] = self.WORD_EVIDENCE
            self._g_tx_hear_arr = net.build_group_array(heard, default=0.0).copy()
            self._g_tx_silent_arr = np.zeros_like(self._g_tx_hear_arr)
            self._word_lr_arr = net.build_group_array({"HEARD_WORD->MEANING": 1.0}, default=0.0).copy()
        self._g_tx_gen: Dict[str, float] = {gn: (1.0 if gn in lm_keep else 0.0) for gn in net.groups}
        self._g_tx_attn_arr: np.ndarray = net.build_group_array(self._g_tx_attn, default=1.0)
        self._g_tx_attn_rel_arr: np.ndarray = net.build_group_array(self._g_tx_attn_rel, default=1.0)
        self._g_tx_gen_arr: np.ndarray = net.build_group_array(self._g_tx_gen, default=1.0)
        self._gen_ext_t = np.array((1.00, 1.08, 1.05, 2.40, 2.43, 2.46), dtype=np.float64)
        self._gen_ext_c = np.full(6, 1.85, dtype=np.float32)
        self._gen_ext_n = np.empty(6, dtype=np.int32)
        self._slot_gate_attn_groups: Tuple[str, ...] = tuple(
            f"ATTN_{h_name}_{s}->SLOT_GATE_{s}"
            for h_name in HEAD_ATTR_SLICES
            for s in range(MAX_WM_SLOTS)
        )
        self._slot_gate_attn_group_ids: np.ndarray = np.array(
            [net.groups[gn].group_id for gn in self._slot_gate_attn_groups if gn in net.groups],
            dtype=np.int32,
        )

    # -----------------------------------------------------------------------
    # Working-Memory Grounded Sensory Simulation + Contrast Normalization
    # -----------------------------------------------------------------------
    def _remember(self, word: str) -> Tuple[BrainPerception, np.ndarray]:
        """What the brain imagines when it thinks of a known word, and the 28D profile of that image."""
        ver = self._sensory_state_version()
        if ver != self._recall_cache_version:
            self._recall_cache.clear()
            self._candidate_cache.clear()
            self._recall_cache_version = ver
        cached = self._recall_cache.get(word)
        if cached is not None:
            return cached
        trace = self._recall_concept_imagery(word)
        if not self.sensory_brain.in_cortex(word):
            # Words that grew later do not reach the senses' cortex: their own synapses tell what the thing is like
            for sense, usual in self.sensory_brain.recall(word).items():
                setattr(trace, f"imagined_{sense}", usual)
        # Complementary Learning Systems (CLS): if this concept has a fresh hippocampal
        # episodic trace in sensory_brain.episodic_buffer (e.g. from Stage-8 online teaching),
        # hippocampal pattern completion sharpens neocortical top-down sensory recall!
        lived = [
            m for m in self.sensory_brain.episodic_buffer
            if m.get("concept") == word or (m.get("words") and m["words"][0] == word)
        ]
        if lived and self.sensory_first_grounded:
            memories = self._most_typical_first(word, lived)
            for sense in _SENSES:
                imagined = getattr(trace, f"imagined_{sense}")
                memory = next((m for m in memories if m.get(sense) is not None), None)
                if memory is not None and imagined is not None:
                    felt = np.asarray(memory[sense], dtype=np.float32)
                    setattr(trace, f"imagined_{sense}", (0.35 * imagined + 0.65 * felt).astype(np.float32))
        prof = self._profile(trace)
        self._recall_cache[word] = (trace, prof)
        return trace, prof

    def _most_typical_first(self, word: str, lived: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Only the latest memory of `word`, or, in a brain that keeps an average picture with each
        word, all of them, starting with the one that looks most like that picture: things met in
        busy rooms were often half hidden.
        """
        br = self.sensory_brain
        slot = br.noun_word_to_slot.get(word)
        seen = [m for m in lived if m.get("image") is not None]
        if not br.eye_to_words or slot is None or not br.times_pictured[slot] or not seen:
            return [lived[-1]]
        looks = [m["image"] for m in seen]
        alike = (br.likeness(looks) if br.eye_is_tuned else br.match_pictures(looks))[:, slot]
        return [seen[i] for i in np.argsort(-alike, kind="stable")]

    def _profile(self, trace: BrainPerception, explicit_attrs: Sequence[str] = ()) -> np.ndarray:
        return _extract_grounded_28d_from_brain_trace(
            trace,
            explicit_attrs=explicit_attrs,
            sensory_grounded=self.sensory_first_grounded,
            baseline_mean=self.sensory_baseline_mean,
            baseline_std=self.sensory_baseline_std,
        )

    def _imagined_candidate(self, word: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Unit-length receptor and cortical patterns that imagining `word` would produce, per sense."""
        trace, _ = self._remember(word)
        cached = self._candidate_cache.get(word)
        if cached is None:
            cached = {}
            for sense, pop in _SENSE_CORTEX.items():
                imagined = getattr(trace, f"imagined_{sense}")
                if imagined is not None:
                    cached[sense] = (
                        _unit(self._sense_encoder(sense).encode(imagined)),
                        _unit(trace.activities[pop]),
                    )
            self._candidate_cache[word] = cached
        return cached

    def _sense_encoder(self, sense: str) -> Any:
        br = self.sensory_brain
        return {
            "image": br.vis_encoder, "touch": br.touch_encoder,
            "taste": br.taste_encoder, "sound": br.sound_encoder,
        }[sense]

    def _explorer(self) -> Optional[Explorer]:
        """The brain's sense of what is new, or None if it has no memories to compare with."""
        if not self.sensory_brain.episodic_buffer:
            return None
        if self._novelty is None or self._novelty.brain is not self.sensory_brain:
            try:
                self._novelty = Explorer(self.sensory_brain)
            except ValueError:
                return None
        return self._novelty

    def _recognise(self, felt: Dict[str, np.ndarray], trace: BrainPerception) -> str:
        """
        Recognition by imagination: picture every known object in turn and keep the one
        whose imagined sensations best match what is being sensed. Uses only what the
        brain has learned; senses that are missing are left out of the comparison. Only for
        brains without memories of every object they can name: looking through those (`Explorer.closest`) copes far better
        with a grainy view, as imagined pictures are blurry.
        """
        sensed = {
            sense: (_unit(self._sense_encoder(sense).encode(v)), _unit(trace.activities[_SENSE_CORTEX[sense]]))
            for sense, v in felt.items()
        }
        best_word, best_score = "", -1.0
        for word in self.sensory_brain.noun_word_to_slot:
            imagined = self._imagined_candidate(word)
            score = 0.0
            for sense, (receptors, cortex) in sensed.items():
                if sense not in imagined:
                    continue
                match = float(receptors @ imagined[sense][0])
                if sense == "image":
                    # An imagined picture is blurry, so the cortical pattern has a say as well
                    match = 0.5 * match + 0.175 * float(cortex @ imagined[sense][1])
                score += match
            if score > best_score:
                best_word, best_score = word, score
        return best_word

    def _perceive_with_memory(
        self, felt: Dict[str, np.ndarray], word: str, measured: Optional[Dict[str, Sequence[int]]] = None
    ) -> Tuple[BrainPerception, bool, Tuple[int, ...]]:
        """
        Predictive perception of an unnamed object. Memory of the recognised object
        cleans up noise and fills in missing senses, except where a sensation differs
        from memory by far more than the others do (a hot apple): there the sensation wins.
        Returns the percept, whether anything felt surprising, and the qualities that are
        far stronger than remembered, most telling first. Qualities that a tool `measured`
        are not doubted because the senses are noisy.
        """
        memory, usual = self._remember(word)
        errors = {
            sense: np.abs(felt[sense] - getattr(memory, f"imagined_{sense}"))
            for sense in ("touch", "taste", "sound")
            if sense in felt and getattr(memory, f"imagined_{sense}") is not None
        }
        if not errors:
            return memory, False, ()
        typical = float(np.median(np.concatenate(list(errors.values()))))
        surprise = max(_SURPRISE_MIN, _SURPRISE_RATIO * typical)
        limit = {sense: np.full(err.shape, surprise) for sense, err in errors.items()}
        for sense, which in (measured or {}).items():
            if sense in limit:
                limit[sense][list(which)] = _SURPRISE_MIN
        surprised = any(bool((err > limit[sense]).any()) for sense, err in errors.items())
        updates = {
            f"imagined_{sense}": np.where(
                err > limit[sense], felt[sense], getattr(memory, f"imagined_{sense}")
            ).astype(np.float32)
            for sense, err in errors.items()
        }
        percept = replace(memory, **updates)
        if not surprised:
            return percept, False, ()
        rise = self._profile(percept) - usual
        least = np.full(rise.shape, max(_TELLING_MIN, _TELLING_RATIO * typical))
        if measured:
            known = {}
            for sense in measured.keys() & errors.keys():
                known[f"imagined_{sense}"] = getattr(memory, f"imagined_{sense}").copy()
                which = list(measured[sense])
                known[f"imagined_{sense}"][which] = updates[f"imagined_{sense}"][which]
            least[self._profile(replace(memory, **known)) - usual >= _TELLING_MIN] = _TELLING_MIN
        # What is felt comes before what is concluded from it
        telling = sorted(
            (int(i) for i in np.flatnonzero(rise >= least)),
            key=lambda i: (i in _JUDGEMENTS, -rise[i]),
        )
        return percept, True, tuple(telling)

    # -----------------------------------------------------------------------
    # The notebook: looked in when unsure, and not believed blindly
    # -----------------------------------------------------------------------
    LOOKS_UP_WHEN_SURE = False  # True: the notebook always goes before its own memory
    CHECKS_NOTES = True         # False: believes whatever it reads
    PAGE_MARGIN = 0.1           # by how much less strange a page must make a thing than any memory does

    def _known_names(self) -> List[str]:
        """Names it has a word neuron for, then names it can look up."""
        names = list(self.sensory_brain.noun_word_to_slot)
        if self.notebook is not None:
            names += [p.name for p in self.notebook.pages.values() if p.name not in names and p.sketches]
        return names

    def _find_page(
        self, explorer: Explorer, takes: Sequence[Dict[str, np.ndarray]], strangeness: float
    ) -> Tuple[Optional[Page], Optional[str]]:
        """
        The page about the thing that is sensed, if there is one that fits it better than any
        memory does, and else the name on a page that fits but cannot be right: the brain knows
        what that word stands for, and this is not it.
        """
        # One sense alone is too little to be sure by
        sure = strangeness <= explorer.CURIOUS_ABOVE and len(takes[0]) > 1
        if self.notebook is None or (sure and not self.LOOKS_UP_WHEN_SURE):
            return None, None
        name, unlike = explorer.closest(takes, among={p.name: p.sketches for p in self.notebook.pages.values()})
        if not name or unlike > explorer.NEW_ABOVE or (
            unlike + self.PAGE_MARGIN >= strangeness and not self.LOOKS_UP_WHEN_SURE
        ):
            return None, None
        if self.CHECKS_NOTES and name in self.sensory_brain.noun_word_to_slot:
            own = [e for e in self.sensory_brain.episodic_buffer if e["concept"] == name]
            if own and explorer.closest(takes, among={name: own})[1] > explorer.NEW_ABOVE:
                return None, name
        return self.notebook.page(name), None

    def _read_note(self, slot: WorkingMemorySlotState, name: str, action: str) -> Tuple[List[int], bool]:
        """
        Attribute indices that the page of this name gives for an action, and whether there were
        only notes that are not believed. When tellers disagree, it weighs how well each saying
        fits what is sensed and how reliable each teller has been; tellers who agree count more.
        What goes against the senses is only considered when at least two tellers say it.
        What feels surprising right now is not in any book.
        """
        page = self.notebook.page(name) if self.notebook is not None and not slot.unfamiliar else None
        if page is None or action not in page.said or slot.surprises:
            return [], False
        stated = {_ATTR_TO_IDX[a] for a in slot.stated_attrs if a in _ATTR_TO_IDX}
        tellers: Dict[Tuple[int, ...], List[str]] = {}
        for by, said in page.said[action].items():
            words = tuple(_ATTR_TO_IDX[w] for w in said if w in _ATTR_TO_IDX)
            if words and not any(_OPP_MAP.get(w) in stated for w in words):
                tellers.setdefault(words, []).append(by)
        if not tellers:
            return [], False
        if not self.CHECKS_NOTES:
            return list(next(iter(tellers))), False
        # For each saying, how much likelier it is to be the true one than that none of them is
        odds = {}
        for words, those in tellers.items():
            trust = [self._trust_in(by) for by in those]
            if len(those) == 1 and self._goes_against(slot.sensory_profile, words):
                odds[words] = 0.0
                continue
            odds[words] = self._fits(slot.sensory_profile, words) / _OTHER_SAYINGS * math.prod(
                _OTHER_SAYINGS * t / (1.0 - t) for t in trust
            )
        total = 1.0 + sum(odds.values())
        for words, those in tellers.items():
            for by in those:
                self._trust.setdefault(by, deque(maxlen=_NOTES_REMEMBERED)).append(odds[words] / total)
        best = max(odds, key=odds.get)
        return (list(best), False) if odds[best] / total >= _BELIEVED_FROM else ([], True)

    def _trust_in(self, teller: str) -> float:
        """How often what this teller says is true, judged by their latest notes."""
        latest = self._trust.get(teller, ())
        trust = (_FIRST_TRUST * _FIRST_NOTES + sum(latest)) / (_FIRST_NOTES + len(latest))
        return min(max(trust, 0.02), 0.98)

    def _fits(self, profile: np.ndarray, words: Sequence[int]) -> float:
        """How much likelier these strengths are for words that are true of a thing than for words that are not."""
        if self._fit is None:
            self._fit = self._learn_what_fits()
        strengths, clashes = self._fit
        steps, clash = [_fit_step(profile[w]) for w in words], int(self._goes_against(profile, words))
        evidence = np.log(strengths[0, steps] / strengths[1, steps]).sum() + np.log(clashes[0, clash] / clashes[1, clash])
        return float(np.exp(_FIT_WEIGHT * evidence))

    @staticmethod
    def _goes_against(profile: np.ndarray, words: Sequence[int]) -> bool:
        """Whether the senses say the opposite of a word, or nothing at all of a quality that has no opposite."""
        return any(
            profile[_OPP_MAP[w]] - profile[w] > _OPPOSED if w in _OPP_MAP else profile[w] < _UNFELT for w in words
        )

    def _learn_what_fits(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        How strongly a quality is sensed when it is used to describe a thing, and how often a description
        goes against the senses, learned by counting over what the brain was told itself. What it was told of other things serves as false descriptions.
        """
        strengths, clashes, rng = np.ones((2, _FIT_STEPS)), np.ones((2, 2)), np.random.default_rng(self.seed)
        names = self.sensory_brain.noun_word_to_slot
        for action in range(len(ACTION_MODES)):
            told = {name: words for name in names if (words := self._told_about(name, action))}
            for episode in self.sensory_brain.episodic_buffer:
                true = told.get(episode["concept"])
                if not true or any(episode[s] is None for s in _SENSES):
                    continue
                trace = self.sensory_brain.perceive(**{s: episode[s] for s in _SENSES})
                profile = self._profile(replace(trace, **{f"imagined_{s}": episode[s] for s in _SENSES}))
                false = [words for words in told.values() if not set(words) & set(true)]
                for i, words in enumerate((true, false[int(rng.integers(len(false)))] if false else ())):
                    for w in words:
                        strengths[i, _fit_step(profile[w])] += 1
                    if words:
                        clashes[i, int(self._goes_against(profile, words))] += 1
        return strengths / strengths.sum(axis=1, keepdims=True), clashes / clashes.sum(axis=1, keepdims=True)

    def _told_about(self, name: str, action: int) -> List[int]:
        """The words it was told itself about a known object and action, or [] if none."""
        net = self.cortex
        sim = net.run(
            ext_times=np.array([2.0, 2.05]),
            ext_neurons=np.array([
                net.populations["Q_ACTION"].start_idx + action,
                net.populations["RESIDUAL_NOUN"].start_idx + self.sensory_brain.noun_word_to_slot[name],
            ], dtype=np.int32),
            ext_currents=np.full(2, 1.85, dtype=np.float32), t_max=12.0, enable_learning=False, backend=self.backend,
        )
        return self._told_words(sim)

    def _told_words(self, sim: SimulationResult) -> List[int]:
        words: List[int] = []
        for role in (1, 2):
            pop = self.cortex.populations[f"TOLD_ATTR{role}"]
            fired = np.nonzero(sim.spike_counts[pop.slice] > 0)[0]
            if fired.size:
                words.append(int(fired[np.argmin(sim.first_spike_times[pop.slice][fired])]))
            elif role == 1:
                return []
        return words

    def _look_at(self, stim: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Turn the eyes to the object once, so that everything after works on the same look."""
        if stim is None:
            return None
        out = dict(stim)
        if out.get("image") is not None:
            out["image"] = self.sensory_brain.look(out["image"], also=self._sketched_looks())
        if out.get("again"):
            out["again"] = self._look_at(out["again"])
        return out

    def _sketched_looks(self) -> Optional[np.ndarray]:
        """How the things look that it knows only from paper, one per column, for the eyes to turn to."""
        known = self.sensory_brain.noun_word_to_slot
        pages = [] if self.notebook is None else [p for p in self.notebook.pages.values() if p.name not in known]
        explorer = self._explorer() if pages else None
        looks = explorer.average_looks({p.name: p.sketches for p in pages}) if explorer is not None else {}
        return np.stack(list(looks.values()), axis=1) if looks else None

    def encode_scene_to_working_memory(
        self,
        entities: Sequence[str],
        explicit_attrs: Optional[Dict[int, List[str]]] = None,
        raw_stimuli: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> List[WorkingMemorySlotState]:
        explicit_attrs = explicit_attrs or {}
        raw_stimuli = raw_stimuli or {}

        slots: List[WorkingMemorySlotState] = []
        noun_map = self.sensory_brain.noun_word_to_slot
        attr_to_i = _ATTR_TO_IDX
        opp_map = _OPP_MAP

        for s_idx, ent in enumerate(entities[:MAX_WM_SLOTS]):
            ent_key = ent.strip().lower()
            stim = self._look_at(raw_stimuli.get(s_idx))
            ea_list = explicit_attrs.get(s_idx, ())
            noun_slot = noun_map.get(ent_key, -1)
            felt_now = stim is not None
            surprises: Tuple[int, ...] = ()
            takes: Tuple[Dict[str, np.ndarray], ...] = ()
            page: Optional[Page] = None
            doubted_page: Optional[str] = None
            if stim is None and ent_key not in noun_map and self.notebook is not None:
                # Only named, and the name is only in the notebook: go by the sketches there
                page = self.notebook.page(ent_key)
                if page is not None and page.sketches:
                    stim = {**page.sketches[-1], "again": page.sketches[0]}

            if stim is not None:
                trace = self.sensory_brain.perceive(
                    image=stim.get("image"),
                    touch=stim.get("touch"),
                    taste=stim.get("taste"),
                    sound=stim.get("sound"),
                    words=[ent_key] if ent_key in noun_map else None,
                )
                felt = {
                    k: np.asarray(stim[k], dtype=np.float32) for k in _SENSES if stim.get(k) is not None
                }
                explorer = self._explorer() if felt and ent_key not in noun_map else None
                again = {
                    k: np.asarray(v, dtype=np.float32) for k, v in (stim.get("again") or {}).items() if k in felt
                }
                new = False
                if page is None and again and explorer is not None:
                    strangeness = explorer.recognise([felt, again])[1]
                    page, doubted_page = self._find_page(explorer, [felt, again], strangeness)
                    new = page is None and strangeness > explorer.NEW_ABOVE
                only_on_paper = page is not None and page.name not in noun_map
                if only_on_paper:
                    ent_key = page.name
                if new:
                    takes = (felt, again)
                if only_on_paper:
                    # What it does not sense now, it takes from the sketches
                    for k in (k for k in _SENSES if k not in felt):
                        noted = [s[k] for s in page.sketches if s[k] is not None]
                        if noted:
                            felt[k] = np.mean(noted, axis=0)
                if new or only_on_paper:
                    # Nothing remembered fits, so perceive it as it is
                    trace = replace(trace, **{
                        f"imagined_{k}": np.mean([v, again[k]], axis=0) if k in again else v for k, v in felt.items()
                    })
                elif felt and self.sensory_first_grounded and ent_key not in noun_map:
                    remembered = {e["concept"] for e in self.sensory_brain.episodic_buffer}
                    if page is not None:
                        recognised = page.name
                    elif explorer is not None and remembered == set(noun_map):
                        recognised = explorer.closest([felt, again] if again else [felt])[0]
                    else:
                        recognised = self._recognise(felt, trace)
                    felt = {k: np.mean([v, again[k]], axis=0) if k in again else v for k, v in felt.items()}
                    percept, felt_now, surprises = self._perceive_with_memory(
                        felt, recognised, stim.get("measured"))
                    noun_slot = noun_map[recognised]
                    trace = replace(percept, sim=trace.sim)
                prof = self._profile(trace, ea_list)
            elif ent_key in noun_map:
                trace, base_prof = self._remember(ent_key)
                prof = base_prof.copy()
                if ea_list:
                    for ea in ea_list:
                        idx = attr_to_i.get(ea)
                        if idx is not None:
                            v_cur = float(prof[idx])
                            v_new = (v_cur if v_cur > 0.80 else 0.80) + 0.15
                            prof[idx] = 1.0 if v_new > 1.0 else v_new
                            opp_idx = opp_map.get(idx)
                            if opp_idx is not None and prof[opp_idx] > 0.12:
                                prof[opp_idx] = 0.12
            else:
                trace = self.sensory_brain.perceive(words=ea_list)
                prof = _extract_grounded_28d_from_brain_trace(
                    trace,
                    explicit_attrs=ea_list,
                    sensory_grounded=self.sensory_first_grounded,
                    baseline_mean=self.sensory_baseline_mean,
                    baseline_std=self.sensory_baseline_std,
                )

            if noun_slot < 0 and trace.predicted_nouns:
                noun_slot = noun_map.get(trace.predicted_nouns[0][0], 0)
            if noun_slot < 0:
                noun_slot = 0
            if noun_slot >= self.n_nouns:       # the senses have learned more words than speech has met
                self.grow(n_nouns=self.sensory_brain.N_NOUN_SLOTS)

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
                    felt_now=felt_now,
                    stated_attrs=tuple(ea_list),
                    surprises=surprises,
                    unfamiliar=bool(takes),
                    takes=takes,
                    only_on_paper=page is not None and page.name not in noun_map,
                    doubted_page=doubted_page,
                )
            )

        self._compare_slots(slots)
        return slots

    @staticmethod
    def _compare_slots(slots: Sequence[WorkingMemorySlotState]) -> None:
        """Lateral cross-slot sensory contrast normalization (biological PFC scene comparison!)"""
        if len(slots) < 2:
            return
        mat = np.stack([slot.sensory_profile for slot in slots], axis=0)
        diff = mat - mat.mean(axis=0, keepdims=True)
        rel = 1.0 / (1.0 + np.exp(-diff / 0.14))
        contrasted = np.empty_like(mat)
        contrasted[:, :8] = np.clip(0.75 * mat[:, :8] + 0.25 * rel[:, :8], 0.0, 1.0)
        contrasted[:, 8:] = np.clip(0.42 * mat[:, 8:] + 0.58 * rel[:, 8:], 0.0, 1.0)
        for slot, keys in zip(slots, contrasted):
            slot.contrast_keys = keys.astype(np.float32)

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

        # Primary native cortical channels per action vs secondary oral/surface channels vs tertiary fallbacks
        native_map = {
            "taste_bite": set(range(17, 23)) | {24},   # primary gustatory tastes (sweet..savory) + hazard
            "touch_feel": set(range(8, 17)) | {24},
            "look_see": set(range(0, 8)),              # colors + bright + round
            "listen_hear": set(range(25, 28)),         # loud, quiet, crunchy
            "safety_check": {23, 24},                  # edible, hazard
        }
        secondary_map = {
            "taste_bite": {27, 8, 9},                  # oral texture/thermal (crunchy, hot, cold) -> Volley 2 (edible/wet -> Volley 3)
            "touch_feel": set(),
            "look_see": {11, 12, 13, 15, 16},          # visual surface/form cues (hard, smooth, rough, wet, dry) -> Volley 2
            "listen_hear": {10, 11, 8, 15},            # impact/material cues (soft, hard, hot, wet) -> Volley 2 (smooth is Volley 3)
            "safety_check": {8, 9, 10, 11, 12, 14, 15, 16, 17, 20},
        }
        nociceptive_idxs = {8, 14, 24}  # hot, sharp, hazard (A-delta fast pain/danger salience)
        native_set = native_map.get(episode.action_mode, set())
        secondary_set = secondary_map.get(episode.action_mode, set())
        has_nociceptive = False

        for v in range(2):
            base_t = 2.0 + v * 16.0
            ext_t.append(base_t)
            ext_n.append(q_act_start + act_idx)
            ext_c.append(1.85)
            for k_a, a_word in enumerate(episode.expected_attrs):
                if a_word in attr_to_i:
                    a_idx = attr_to_i[a_word]
                    if (a_idx in nociceptive_idxs and episode.action_mode == "touch_feel") or (
                        a_idx == 24 and episode.action_mode == "safety_check"
                    ):
                        dt_delay = 1.6 + 0.15 * k_a
                        has_nociceptive = True
                    elif a_idx in native_set:
                        # Primary native sense: fires on both volleys -> converges to Volley-1 tier (w > 1.00)
                        if (episode.action_mode == "look_see" and a_idx in (6, 7)) or (
                            episode.action_mode == "listen_hear" and a_idx == 27
                        ):
                            dt_delay = 1.3 + 0.15 * k_a
                            has_nociceptive = True
                        else:
                            dt_delay = (2.2 + 0.65 * k_a) if episode.action_mode == "touch_feel" else (1.8 + 0.22 * k_a)
                    elif a_idx in secondary_set:
                        # Secondary cross-modal / mouthfeel -> Volley-2 tier (0.62 < w < 0.90)
                        if v > 0 and not (episode.action_mode == "look_see" and a_idx in (11, 15)):
                            continue
                        if episode.action_mode == "look_see" and a_idx == 15:
                            dt_delay = 2.4 + 0.20 * k_a
                            has_nociceptive = True
                        else:
                            dt_delay = (6.4 if episode.action_mode in ("look_see", "listen_hear") else 7.4) + 0.20 * k_a
                    else:
                        # Tertiary fallback (e.g. generic 'edible'/'wet' in taste_bite, 'smooth' in listen_hear) -> Volley-3 tier (0.44 < w < 0.54)
                        if v > 0:
                            continue
                        dt_delay = (9.6 if (episode.action_mode == "taste_bite" and a_idx == 15) else 12.8) + 0.25 * k_a
                    ext_t.append(base_t + dt_delay)
                    ext_n.append(mod_start + a_idx)
                    ext_c.append(1.85)

        act_mod = 1.35 if has_nociceptive else 1.0
        sim_act = net.run(
            ext_times=np.array(ext_t, dtype=np.float64),
            ext_neurons=np.array(ext_n, dtype=np.int32),
            ext_currents=np.array(ext_c, dtype=np.float32),
            t_max=40.0,
            enable_learning=True,
            group_lr={"Q_ACTION->ACTION_MOD_GATE": lr * 1.15},
            group_mod={"Q_ACTION->ACTION_MOD_GATE": act_mod},
            group_tx_gain={"Q_ACTION->ACTION_MOD_GATE": 0.0},
            a_plus=1.0,
            a_minus=0.22,
            ltd_inactive=0.0,
            backend=self.backend,
        )
        net.apply_calcium_covariance_ltd({"Q_ACTION->ACTION_MOD_GATE": lr * 0.014})

        told = self._remember_told_words(episode.target_noun, act_idx, episode.expected_attrs, lr)

        # ---- B. Local Causal STDP on Autoregressive LM_OUT Tracts (Token-by-Token!) ----
        target_toks = tokenize_text(episode.target_response) + ["<EOS>"]
        target_noun_slot = self.sensory_brain.noun_word_to_slot.get(episode.target_noun, 0)
        a1_idx = attr_to_i.get(episode.expected_attrs[0], 0) if len(episode.expected_attrs) >= 1 else 0
        a2_idx = attr_to_i.get(episode.expected_attrs[1], a1_idx) if len(episode.expected_attrs) >= 2 else a1_idx
        val_idx = 1 if ("hazard" in episode.expected_attrs) else 0
        plan_idx = 5 if (episode.action_mode == "safety_check" and val_idx == 1) else act_idx

        single_attr_train = (len(episode.expected_attrs) == 1) and not (
            episode.action_mode == "safety_check" and val_idx == 1
        )
        spoken = [w for w in episode.expected_attrs[:2] if not (w == "hazard" and episode.action_mode == "safety_check")]
        lm_spikes, lm_ties = self._learn_sentence(
            target_toks, plan_idx, episode.target_noun, target_noun_slot, (a1_idx, a2_idx),
            routes={w: 2 + episode.expected_attrs.index(w) for w in spoken}, lr=lr,
            skip_after=episode.expected_attrs[0] if single_attr_train else None,
        )
        total_lm_spikes = sim_act.total_spikes + told.total_spikes + lm_spikes
        total_sim_ties = sim_act.simultaneous_count + told.simultaneous_count + lm_ties

        self.pretrain_episodes_seen += 1
        return {
            "total_spikes": total_lm_spikes,
            "simultaneous_count": total_sim_ties,
            "parsed_entities": parsed.scene_entities,
        }

    def _sprout_speech(self, tract: str, pre: int, post: int) -> None:
        """Link two neurons of the speech circuit that are active together, unless they already are."""
        net = self.cortex
        link = net.groups[tract].slice
        if np.any((net.syn_pre[link] == pre) & (net.syn_post[link] == post)):
            return
        earliest, latest = {"LM_HID->LM_OUT": (1.80, 2.00), "GEN_PREV->LM_OUT": (2.75, 2.95)}[tract]
        net.sprout(tract, np.array([pre]), np.array([post]), 0.01, self.rng.uniform(earliest, latest, 1))
        syntax = net.groups["ROUTE_SYN->LM_OUT"].slice
        if not np.any(net.syn_post[syntax] == post):   # its first use in a sentence
            net.sprout("ROUTE_SYN->LM_OUT", np.array([net.populations["LM_ROUTE_CTRL"].start_idx]), np.array([post]), 0.78, self.rng.uniform(0.85, 1.00, 1))
            calming = np.arange(*net.populations["LM_INH"].slice.indices(net.n_neurons))
            net.sprout("LM_INH->LM_OUT", calming, np.full(len(calming), post), -1.60, self.rng.uniform(0.15, 0.25, len(calming)))

    def _previous_token_id(self, token: str) -> int:
        """Use the same syntactic classes when hearing and producing a sentence.

        A token in the fixed vocabulary becomes a known noun only when the
        sensory brain has a slot for it. The simulated world is not consulted.
        """
        if token in self.sensory_brain.noun_word_to_slot:
            return self.tok2id["<UNK>"]
        if token in _ATTR_SET:
            return self.tok2id["<PAD>"]
        return self.tok2id.get(token, self.tok2id["<UNK>"])

    def _learn_sentence(
        self, target_toks: Sequence[str], plan_idx: int, noun: str, noun_slot: int, qualities: Tuple[int, int],
        routes: Dict[str, int], lr: float, skip_after: Optional[str] = None, own_plan_only: bool = False,
    ) -> Tuple[int, int]:
        """
        Hear a sentence while meaning the same thing, word by word (local causal STDP). `routes` says
        which spoken words come from the first (2) or second (3) quality in mind. With `own_plan_only`,
        only the synapses of this kind of sentence change, so no other kind can be disturbed.
        """
        net = self.cortex
        p_prev = net.populations["GEN_PREV_TOK"].start_idx
        p_step = net.populations["GEN_STEP_TIME"].start_idx
        p_plan = net.populations["GEN_PLAN_CTX"].start_idx
        p_ent = net.populations["GEN_ENTITY_BRIDGE"].start_idx
        p_a1 = net.populations["GEN_ATTR1_BRIDGE"].start_idx
        p_a2 = net.populations["GEN_ATTR2_BRIDGE"].start_idx
        p_route = net.populations["LM_ROUTE_CTRL"].start_idx
        p_lm = net.populations["LM_OUT"].start_idx

        prev_tok_str = "<BOS>"
        spikes = ties = 0
        train_step_offset = 0

        for step_k, tok in enumerate(target_toks[:N_GEN_STEPS]):
            if tok not in self.tok2id:
                continue
            if skip_after is not None and train_step_offset == 0 and prev_tok_str == skip_after:
                train_step_offset = 2
            eff_step = min(N_GEN_STEPS - 1, step_k + train_step_offset)
            tok_id = self.tok2id[tok]
            prev_id = self._previous_token_id(prev_tok_str)
            route_idx = 1 if tok == noun else routes.get(tok, 0)

            g_lr_step: Dict[str, float] = {
                "LM_HID->ROUTE": lr * 1.25,
                "GEN_PREV->ROUTE": lr * 0.55,
            }
            if route_idx == 1:
                g_lr_step["ENT_GATE->LM_OUT"] = lr * 1.4
            elif route_idx == 2:
                g_lr_step["A1_GATE->LM_OUT"] = lr * 1.4
            elif route_idx == 3:
                g_lr_step["A2_GATE->LM_OUT"] = lr * 1.4
            else:
                g_lr_step["LM_HID->LM_OUT"] = lr * 1.15
                g_lr_step["GEN_PREV->LM_OUT"] = lr * 0.65

            if own_plan_only:
                g_lr_step = {k: v for k, v in g_lr_step.items() if k.startswith("LM_HID")}

            if route_idx == 0 and max(tok_id, prev_id) >= N_VOCAB:
                hidden = net.populations["LM_PLAN_HID"].start_idx + plan_idx * N_GEN_STEPS + eff_step
                self._sprout_speech("LM_HID->LM_OUT", hidden, p_lm + tok_id)
                if not own_plan_only:
                    self._sprout_speech("GEN_PREV->LM_OUT", p_prev + prev_id, p_lm + tok_id)

            # Feed ALL context + bridge inputs continuously (identical to inference!) + teacher spikes
            st: List[float] = [1.00, 1.08, 1.05, 2.40, 2.43, 2.46, 3.00, 5.20]
            sn: List[int] = [
                p_plan + plan_idx,
                p_step + eff_step,
                p_prev + prev_id,
                p_ent + noun_slot,
                p_a1 + qualities[0],
                p_a2 + qualities[1],
                p_route + route_idx,
                p_lm + tok_id,
            ]
            sc: List[float] = [1.85, 1.85, 1.85, 1.85, 1.85, 1.85, 2.00, 2.40]

            sim_step = net.run(
                ext_times=np.array(st, dtype=np.float64),
                ext_neurons=np.array(sn, dtype=np.int32),
                ext_currents=np.array(sc, dtype=np.float32),
                t_max=10.0,
                enable_learning=True,
                group_lr=g_lr_step,
                group_tx_gain={"LM_INH->LM_OUT": 0.0, "ROUTE_INH->ROUTE": 0.0},
                a_plus=1.0,
                a_minus=0.20,
                ltd_inactive=0.0,
                backend=self.backend,
            )
            cov_ltd: Dict[str, float] = {
                "LM_HID->ROUTE": lr * 0.04,
                "GEN_PREV->ROUTE": lr * 0.025,
            }
            if route_idx == 0:
                cov_ltd["LM_HID->LM_OUT"] = lr * 0.025
                cov_ltd["GEN_PREV->LM_OUT"] = lr * 0.008
            if not own_plan_only:
                net.apply_calcium_covariance_ltd(cov_ltd)
            spikes += sim_step.total_spikes
            ties += sim_step.simultaneous_count
            prev_tok_str = tok

        return spikes, ties

    def hear_description(self, word: str, sentence: str, lr: float = 0.18, by: str = "") -> Dict[str, Any]:
        """
        Hear one sentence about a known object, such as "it feels cold and hard", and remember
        it for the matching action. One hearing is enough; a later sentence replaces it.
        """
        key = word.strip().lower()
        if key not in self._known_names():
            raise ValueError(f"{key!r} has not been met yet; teach it first")
        action, attrs = self._parse_description(sentence)
        ties = 0
        if key in self.sensory_brain.noun_word_to_slot:
            ties = self._remember_told_words(key, ACTION_MODES.index(action), attrs, lr).simultaneous_count
        if self.notebook is not None:
            self.notebook.write(key, said={action: attrs}, by=by)
        return {"action_mode": action, "attributes": attrs, "simultaneous_count": ties}

    @staticmethod
    def _parse_description(sentence: str) -> Tuple[str, List[str]]:
        tokens = tokenize_text(sentence)
        action = next((_DESCRIBING_WORDS[t] for t in tokens if t in _DESCRIBING_WORDS), None)
        attrs = list(dict.fromkeys(t for t in tokens if t in _ATTR_SET))[:2]
        if action is None or not attrs:
            raise ValueError(f"no describing verb or no known describing word in {sentence!r}")
        return action, attrs

    def _remember_told_words(
        self, noun: str, act_idx: int, words: Sequence[str], lr: float
    ) -> SimulationResult:
        """
        Fast Hebbian memory of the words heard for this object and action. The heard words fire
        just after the object/action cell, so causal STDP binds them; synapses from that cell to
        words that were not heard are depressed, so a later, different description replaces the old one.
        """
        net = self.cortex
        noun_slot = self.sensory_brain.noun_word_to_slot.get(noun)
        ext_n = [net.populations["Q_ACTION"].start_idx + act_idx]
        ext_t = [2.0]
        if noun_slot is not None:
            ext_n.append(net.populations["RESIDUAL_NOUN"].start_idx + noun_slot)
            ext_t.append(2.05)
            for role, word in enumerate(words[:2], start=1):
                ext_n.append(net.populations[f"TOLD_ATTR{role}"].start_idx + _ATTR_TO_IDX[word])
                ext_t.append(5.0 + 0.1 * role)
                ext_n.append(net.populations[f"ORDER_ATTR{role}"].start_idx + _ATTR_TO_IDX[word])
                ext_t.append(5.3 + 0.1 * role)
        tracts = ("TOLD_CONJ->ATTR1", "TOLD_CONJ->ATTR2")
        habits = ("Q_ACTION->ORDER1", "Q_ACTION->ORDER2")
        sim = net.run(
            ext_times=np.array(ext_t, dtype=np.float64),
            ext_neurons=np.array(ext_n, dtype=np.int32),
            ext_currents=np.full(len(ext_n), 1.85, dtype=np.float32),
            t_max=12.0,
            enable_learning=True,
            group_lr={**{g: lr * 5.0 for g in tracts}, **{g: lr * 1.6 for g in habits}},
            group_tx_gain={g: 0.0 for g in tracts + habits},
            a_plus=1.0,
            a_minus=0.20,
            ltd_inactive=0.0,
            backend=self.backend,
        )
        net.apply_calcium_covariance_ltd(
            {**{g: lr * 2.0 for g in tracts}, **{g: lr * 0.4 for g in habits}}
        )
        return sim

    def _habitual_order(self, sim: SimulationResult, words: List[int]) -> List[int]:
        """Swap two chosen words when the second is more habitually said first for this action."""
        if len(words) != 2:
            return words
        lead = []
        for w in words:
            drive = []
            for role in (1, 2):
                n = self.cortex.populations[f"ORDER_ATTR{role}"].start_idx + w
                cnt = int(sim.spike_counts[n])
                drive.append(cnt * (1.0 + math.exp(-float(sim.first_spike_times[n]) / 12.0)) if cnt else 0.0)
            lead.append(drive[0] - drive[1])
        return words[::-1] if lead[1] > lead[0] else words

    def _recall_told_words(self, sim: SimulationResult, slot: WorkingMemorySlotState) -> List[int]:
        """
        Attribute indices recalled from memory, in spoken order, or [] if nothing was ever told.
        An object recognised by sensing it recalls them too, unless something about it feels
        surprising. Surprises, a named object that is also sensed, and words stated in the
        prompt overrule memory. What is only on paper has no memory of its own.
        """
        if slot.felt_now or slot.only_on_paper:
            return []
        words = self._told_words(sim)
        stated = {_ATTR_TO_IDX[a] for a in slot.stated_attrs if a in _ATTR_TO_IDX}
        if any(_OPP_MAP.get(w) in stated for w in words):
            return []
        return words

    def consolidate_sleep(self, replay_episodes: Sequence[ReasoningEpisode], n_replay: int = 36) -> Dict[str, Any]:
        """Stage 7 NREM Sleep Replay & Tononi-Cirelli Synaptic Homeostasis (SHY)."""
        net = self.cortex
        if self.sensory_brain.episodic_buffer:
            sens_sleep = self.sensory_brain.sleep_consolidate(n_replay_cycles=1, downscale_factor=0.985)
        else:
            sens_sleep = {"replayed_episodes": 0}

        replay_spikes = 0
        replayed_cnt = 0
        if replay_episodes:
            # Plan-balanced NREM replay across all 6 syntactic plans (protects rare safety_check plans!)
            by_plan: Dict[int, List[int]] = {p: [] for p in range(6)}
            for i, ep in enumerate(replay_episodes):
                act_i = ACTION_MODES.index(ep.action_mode)
                p_i = 5 if (ep.action_mode == "safety_check" and "hazard" in ep.expected_attrs) else act_i
                by_plan[p_i].append(i)
            chosen_idxs: List[int] = []
            per_plan = max(1, n_replay // 6)
            for p_i in range(6):
                pool = by_plan[p_i]
                if pool:
                    k = min(per_plan, len(pool))
                    picks = self.rng.choice(pool, size=k, replace=False)
                    chosen_idxs.extend(int(x) for x in picks)
            if len(chosen_idxs) < min(n_replay, len(replay_episodes)):
                rem = [i for i in range(len(replay_episodes)) if i not in set(chosen_idxs)]
                need = min(n_replay, len(replay_episodes)) - len(chosen_idxs)
                if rem and need > 0:
                    chosen_idxs.extend(int(x) for x in self.rng.choice(rem, size=min(need, len(rem)), replace=False))
            self.rng.shuffle(chosen_idxs)
            for idx in chosen_idxs:
                r = self.pretrain_episode(replay_episodes[idx], lr=0.06)
                replay_spikes += r["total_spikes"]
            replayed_cnt = len(chosen_idxs)

        plastic_names = [
            "Q_ACTION->ACTION_MOD_GATE",
            "LM_HID->ROUTE",
            "GEN_PREV->ROUTE",
            "LM_HID->LM_OUT",
            "GEN_PREV->LM_OUT",
            "TOLD_CONJ->ATTR1",
            "TOLD_CONJ->ATTR2",
            "Q_ACTION->ORDER1",
            "Q_ACTION->ORDER2",
        ]
        downscaled = 0
        for gname in plastic_names:
            grp = net.groups[gname]
            sl = grp.slice
            w = net.syn_weight[sl]
            weak_mask = w < 0.14
            strong_mask = w >= 0.20
            w[weak_mask] *= 0.72
            w[(~weak_mask) & (~strong_mask)] *= 0.96
            w[strong_mask] *= 0.996
            net.syn_weight[sl] = np.clip(w, grp.w_min, grp.w_max)
            downscaled += int(np.sum(weak_mask))

        # Structural readiness across reserve arcuate-fasciculus noun & attribute bridge slots
        for bname in ("ENT_GATE->LM_OUT", "A1_GATE->LM_OUT", "A2_GATE->LM_OUT"):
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
            "reasoning_replayed": replayed_cnt,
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
        several_views: bool = False,
        descriptions: Sequence[str] = (),
        views: Optional[Sequence[SensorySample]] = None,
    ) -> Dict[str, Any]:
        """
        Meet a new object. With `several_views`, a known object of the world is shown from
        `n_exposures` different angles instead of the same perfect look every time.
        `descriptions` are sentences said about it meanwhile, such as "it feels cold and hard";
        whatever is left unsaid is described from the senses. `views` are sensations to learn
        from instead of the world's own, such as those of the object it just asked about.
        """
        key = word.strip().lower()
        if views is not None:
            pass
        elif several_views:
            if key not in CONCEPT_SPECS:
                raise ValueError(f"the world has no object called {key!r} to look at")
            views = [self.world.sample(key, variation=0.85, sensory_noise=0.035) for _ in range(n_exposures)]
            attributes = attributes or CONCEPT_SPECS[key].attributes
        elif image is None and key in CONCEPT_SPECS:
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
            views=views,
            n_exposures=n_exposures,
            sleep_after=run_sleep,
        )
        self._learn_to_say(key)

        for sentence in descriptions:
            self.hear_description(key, sentence)

        self.stage = max(self.stage, 8)
        return {
            **res,
            "transformer_vocab_id": self.tok2id.get(key, -1),
            "ready_for_zero_shot_reasoning": True,
        }

    def learn_from_description(self, word: str, qualities: Sequence[str]) -> Dict[str, Any]:
        """
        Learn about a thing that was only talked about, such as "a blick is cold and hard". The
        described qualities bring sensations to mind, and the word is linked to those. Imagined
        sensations are blurry, so the words themselves are remembered too, up to two for each sense.
        """
        known = [q for q in qualities if q in _ATTR_SET]
        if not known:
            raise ValueError(f"no known quality in {list(qualities)}")
        imagined = self.sensory_brain.perceive(words=known)
        return self.teach_concept_online(
            word, attributes=known, n_exposures=6,
            image=imagined.imagined_image, touch=imagined.imagined_touch, taste=imagined.imagined_taste, sound=imagined.imagined_sound,
            descriptions=[f"it {verb} {' and '.join(qs[:2])}" for sense, verb in _VERB_OF.items() if (qs := [q for q in known if _HEAD_OF[q] == sense])],
        )

    def _can_say(self, key: str, slot: int) -> bool:
        """Whether the neuron that names this object leads to its word, and not to a placeholder."""
        link = self.cortex.groups["ENT_GATE->LM_OUT"].slice
        from_slot = self.cortex.syn_pre[link] == self.cortex.populations["ENT_GATE"].start_idx + slot
        said = self.cortex.syn_post[link][from_slot] - self.cortex.populations["LM_OUT"].start_idx
        return key in self.tok2id and self.tok2id[key] in said

    def _learn_to_say(self, key: str) -> None:
        """Link a named object to a spoken word, taking a spare one if the name is new to speech."""
        slot = int(self.sensory_brain.noun_word_to_slot[key])
        self.grow(n_nouns=self.sensory_brain.N_NOUN_SLOTS)
        tid = self.add_spoken_word(key)
        ent_grp = self.cortex.groups["ENT_GATE->LM_OUT"]
        sl = ent_grp.slice
        pre_pop = self.cortex.populations["ENT_GATE"]
        post_pop = self.cortex.populations["LM_OUT"]
        target_pre = pre_pop.start_idx + slot
        target_post = post_pop.start_idx + tid
        syn_pre = self.cortex.syn_pre[sl]
        ent_w = self.cortex.syn_weight[sl]
        mean_w = float(np.mean(ent_w[ent_w > 0.4])) if np.any(ent_w > 0.4) else 1.55
        idx_match = np.where(syn_pre == target_pre)[0]
        if len(idx_match) > 0:
            global_syn = ent_grp.start_syn + int(idx_match[0])
            self.cortex.syn_post[global_syn] = target_post
            self.cortex.syn_weight[global_syn] = min(ent_grp.w_max, max(1.55, mean_w))
            self._rebuild_cortex_csr()

    def hear_answer(self, answer: str, n_exposures: int = 6, by: str = "") -> Dict[str, Any]:
        """
        Learn what the object it just asked about is, from an answer such as
        "it is a soup . it feels hot and wet ." and from what it sensed. The name is the first
        word after "is" or "called". It can be a known word: then this is another example of it.
        With a notebook it also writes this down, and once it has no neurons left to learn
        another name with, it only does that.
        """
        slot = self._asked_about
        if slot is None:
            raise ValueError("the brain has not asked about anything")
        sentences = [s.split() for s in re.split(r"[.!?;]", answer.lower()) if s.strip()]
        first = sentences[0] if sentences else []
        start = next((i for i, w in enumerate(first) if w in ("is", "called")), len(first))
        name = next((w for w in first[start:] if w not in _NAMING_WORDS), None)
        if name is None or name in _ATTR_SET or name == "not":
            raise ValueError(f"no name in {answer!r}; say for example 'it is a soup .'")
        # Without a limit new neurons grow for every name (see `grow`)
        brain = self.sensory_brain
        room = (
            self.max_names is None or name in brain.noun_word_to_slot or len(brain.noun_word_to_slot) < self.max_names
        )
        if not room and self.notebook is None:
            raise ValueError(f"no room left to learn to say {name!r}")
        described = [" ".join(s) for s in sentences if any(w in _DESCRIBING_WORDS for w in s)]
        if self.notebook is not None:
            said = dict(self._parse_description(s) for s in described)
            if slot.doubted_page is not None:
                self.notebook.tear_out(slot.doubted_page)
            self.notebook.write(name, slot.takes, said, by=by)
        if not room:
            slot.entity_name, slot.only_on_paper = name, True
            slot.unfamiliar, slot.takes, slot.doubted_page = False, (), None
            self._asked_about = None
            return {"word": name, "only_on_paper": True}
        views = [
            SensorySample(concept=name, words=(name,), **{s: t.get(s) for s in _SENSES}) for t in slot.takes
        ]
        out = self.teach_concept_online(name, views=views, n_exposures=n_exposures)
        for sentence in described:
            self.hear_description(name, sentence, by=by)
        # The object still in mind now has a name, so "is it safe ?" can follow
        slot.entity_name, slot.noun_slot = name, self.sensory_brain.noun_word_to_slot[name]
        slot.unfamiliar, slot.felt_now, slot.takes, slot.doubted_page = False, False, (), None
        self._asked_about = None
        return out

    # -----------------------------------------------------------------------
    # Multi-Turn Persistent Prefrontal Working Memory API
    # -----------------------------------------------------------------------
    @property
    def working_memory_slots(self) -> List[WorkingMemorySlotState]:
        """Read-only snapshot of currently held working-memory entity slots."""
        return list(self._wm_slots)

    def reset_working_memory(self) -> None:
        """Clear persistent prefrontal working-memory slots and multi-turn state."""
        self._wm_slots = []
        self._wm_turn_count = 0
        self._wm_last_attended_slot = None
        self._wm_last_attended_entity = None

    def think_turn(
        self,
        prompt: str,
        raw_stimuli: Optional[Dict[int, Dict[str, Any]]] = None,
        max_gen_tokens: int = 13,
        reset: bool = False,
    ) -> ThoughtGenerationResult:
        """
        Multi-turn conversational reasoning with persistent prefrontal working memory.

        - Turn 1 (or any turn introducing a new scene or `raw_stimuli` or `reset=True`):
          encodes the scene's entities into `self._wm_slots` via full 4-sense mental imagery.
        - Follow-up turns (e.g. "Now I touch the hot one.", "Is it safe?", "Now I bite the other one."):
          REUSE the already-encoded working-memory slots with ZERO sensory re-encoding spikes!
          Anaphoric references ("it", "that") and cue-less relational queries ("the other one")
          anchor on `self._wm_last_attended_slot`.
        """
        if reset:
            self.reset_working_memory()

        known = self._known_names()
        parsed = parse_prompt(prompt, known_nouns=known)
        if self.learned_attention:
            parsed = self._understand(parsed)

        existing_names = [s.entity_name for s in self._wm_slots]
        existing_set = set(existing_names)
        tok_set = set(parsed.tokens)
        has_scene_intro = bool(tok_set & _SCENE_INTRO_WORDS)
        has_clause_split = any(t in (".", "?", ";", "->") for t in parsed.tokens[:-1])

        can_reuse = (
            len(self._wm_slots) > 0
            and raw_stimuli is None
            and (
                not parsed.scene_entities
                or (
                    set(parsed.scene_entities).issubset(existing_set)
                    and not has_scene_intro
                    and not has_clause_split
                )
            )
        )

        if can_reuse:
            wm_slots = self._wm_slots
            wm_reused = True
            # Remap named entity references in follow-up query to their persistent WM slot index
            if (
                not parsed.query_cues
                and parsed.scene_entities
                and not (tok_set & _EXPLICIT_POS_WORDS)
                and not (tok_set & {"it", "that"})
            ):
                ref_ent = parsed.scene_entities[0]
                if ref_ent in existing_names:
                    slot_i = existing_names.index(ref_ent)
                    parsed.position_cue = POS_KEYS[min(slot_i, 3)]
            # Anaphoric "it" / "that" or cue-less relational follow-up anchors on last attended slot
            elif (
                not parsed.query_cues
                and self._wm_last_attended_slot is not None
                and not (tok_set & _EXPLICIT_POS_WORDS)
            ):
                if (tok_set & {"it", "that"}) or parsed.relation_cue is not None or parsed.position_cue is None:
                    parsed.position_cue = POS_KEYS[min(self._wm_last_attended_slot, 3)]
        else:
            if parsed.scene_entities:
                entities = parsed.scene_entities
            elif raw_stimuli:
                entities = [f"object_{i}" for i in range(min(MAX_WM_SLOTS, len(raw_stimuli)))]
            else:
                entities = ["apple"]
            wm_slots = self.encode_scene_to_working_memory(
                entities=entities,
                explicit_attrs=parsed.entity_explicit_attrs,
                raw_stimuli=raw_stimuli,
            )
            self._wm_slots = wm_slots
            self._wm_turn_count = 0
            self._wm_last_attended_slot = None
            self._wm_last_attended_entity = None
            wm_reused = False

        self._wm_turn_count += 1
        parsed = self._resolve_operations(parsed, wm_slots, self._wm_last_attended_slot if wm_reused else None)
        res = self._think_and_generate_with_slots(
            prompt=prompt,
            parsed=parsed,
            wm_slots=wm_slots,
            wm_reused=wm_reused,
            turn_index=self._wm_turn_count,
            max_gen_tokens=max_gen_tokens,
        )
        self._wm_last_attended_slot = res.attended_slot
        self._wm_last_attended_entity = res.attended_entity
        return res

    # -----------------------------------------------------------------------
    # Live Inference: Think in Senses (1-at-a-Time) -> Autoregressively Generate!
    # -----------------------------------------------------------------------
    def think_and_generate(
        self,
        prompt: str,
        raw_stimuli: Optional[Dict[int, Dict[str, Any]]] = None,
        max_gen_tokens: int = 13,
    ) -> ThoughtGenerationResult:
        """
        Think about one prompt. `raw_stimuli` maps an object's place in the scene to what is
        sensed (`image`, `touch`, `taste`, `sound`). With a second take of the same object under
        `again`, the brain can tell that it is unfamiliar, and then asks what it is.

        A brain that has watched what happens to things also answers "i cool the water . is it
        hard ?", "how do i make the pillow hard ?" and "the water is hard now . why ?".
        """
        if self.consequences is not None:
            reasoned = reasoning.think_through(self, prompt, raw_stimuli, max_gen_tokens)
            if reasoned is not None:
                return reasoned
        known = self._known_names()
        parsed = parse_prompt(prompt, known_nouns=known)
        if self.learned_attention:
            parsed = self._understand(parsed)
        if parsed.scene_entities:
            entities = parsed.scene_entities
        elif raw_stimuli:
            entities = [f"object_{i}" for i in range(min(MAX_WM_SLOTS, len(raw_stimuli)))]
        else:
            entities = ["apple"]

        # ---- STEP 1: Grounded Working-Memory Simulation ----
        wm_slots = self.encode_scene_to_working_memory(
            entities=entities,
            explicit_attrs=parsed.entity_explicit_attrs,
            raw_stimuli=raw_stimuli,
        )
        parsed = self._resolve_operations(parsed, wm_slots)
        return self._think_and_generate_with_slots(
            prompt=prompt,
            parsed=parsed,
            wm_slots=wm_slots,
            wm_reused=False,
            turn_index=1,
            max_gen_tokens=max_gen_tokens,
        )

    def _speak(
        self, plan_idx: int, noun_slot: int, a1_i: int, a2_i: int, max_gen_tokens: int = 13, skip_after: Optional[str] = None,
    ) -> Tuple[List[str], List[Dict[str, Any]], Tuple[int, int, int], np.ndarray]:
        """
        Say a kind of sentence about an object and up to two qualities, one word at a time. Returns the
        words, a log of each step, (spikes, synaptic operations, ties) and which neurons fired.
        """
        net = self.cortex
        p_prev = net.populations["GEN_PREV_TOK"].start_idx
        p_step = net.populations["GEN_STEP_TIME"].start_idx
        p_plan = net.populations["GEN_PLAN_CTX"].start_idx
        p_ent = net.populations["GEN_ENTITY_BRIDGE"].start_idx
        p_a1 = net.populations["GEN_ATTR1_BRIDGE"].start_idx
        p_a2 = net.populations["GEN_ATTR2_BRIDGE"].start_idx
        lm_pop = net.populations["LM_OUT"]

        g_tx_gen_arr = self._g_tx_gen_arr
        route_pop = net.populations["LM_ROUTE_CTRL"]
        route_names = ("SYNTAX_MODE", "ENTITY_SLOT", "ATTR1_SLOT", "ATTR2_SLOT")

        eos_id = self.tok2id["<EOS>"]
        gt_arr = self._gen_ext_t
        gc_arr = self._gen_ext_c
        gn_arr = self._gen_ext_n
        gn_arr[0] = p_plan + plan_idx
        gn_arr[3] = p_ent + noun_slot
        gn_arr[4] = p_a1 + a1_i
        gn_arr[5] = p_a2 + a2_i

        prev_tok_str = "<BOS>"
        gen_toks: List[str] = []
        gen_step_logs: List[Dict[str, Any]] = []
        spikes = sops = ties = 0
        active = np.zeros(net.n_neurons, dtype=bool)
        step_offset = 0

        for step_k in range(min(max_gen_tokens, N_GEN_STEPS)):
            if skip_after is not None and step_offset == 0 and prev_tok_str == skip_after:
                step_offset = 2
            eff_step = min(N_GEN_STEPS - 1, step_k + step_offset)
            prev_id = self._previous_token_id(prev_tok_str)

            # Feed ALL context & content-bridge signals continuously every step;
            # the learned spiking LM_ROUTE_CTRL + ENT/A1/A2_GATE NMDA circuit decides!
            gn_arr[1] = p_step + eff_step
            gn_arr[2] = p_prev + prev_id

            sim_g = net.run(
                ext_times=gt_arr,
                ext_neurons=gn_arr,
                ext_currents=gc_arr,
                t_max=10.0,
                enable_learning=False,
                group_tx_gain=g_tx_gen_arr,
                backend=self.backend,
                reuse_edge_cache=(step_k > 0),
            )
            spikes += sim_g.total_spikes
            sops += sim_g.synaptic_ops
            ties += sim_g.simultaneous_count
            active |= (sim_g.spike_counts > 0)

            r_cnt = sim_g.spike_counts[route_pop.slice]
            route_mode = route_names[int(np.argmax(r_cnt))] if int(r_cnt.sum()) > 0 else "NONE"

            lm_cnt = sim_g.spike_counts[lm_pop.slice]
            lm_fst = sim_g.first_spike_times[lm_pop.slice]
            nz_lm = np.nonzero(lm_cnt > 0)[0]
            if nz_lm.size > 0:
                if nz_lm.size == 1:
                    next_id = int(nz_lm[0])
                else:
                    c_nz = lm_cnt[nz_lm]
                    f_nz = lm_fst[nz_lm]
                    sc_nz = c_nz * (1.0 + 0.8 * np.exp(-np.maximum(0.0, f_nz) / 8.0))
                    next_id = int(nz_lm[int(np.argmax(sc_nz))])
                win_t = float(lm_fst[next_id])
            else:
                next_id = eos_id
                win_t = -1.0

            next_tok = self.id2tok.get(next_id, "<EOS>")
            gen_step_logs.append(
                {
                    "step": step_k,
                    "token": next_tok,
                    "route_mode": route_mode,
                    "spike_time_ms": round(win_t, 3),
                    "step_spikes": int(sim_g.total_spikes),
                    "simultaneous": int(sim_g.simultaneous_count),
                }
            )
            if next_tok == "<EOS>":
                break
            gen_toks.append(next_tok)
            prev_tok_str = next_tok

        return gen_toks, gen_step_logs, (spikes, sops, ties), active

    # -----------------------------------------------------------------------
    # Learning further kinds of sentence and the meaning of single words
    # -----------------------------------------------------------------------
    def learn_reply(self, sentence: str, plan_idx: int, exposures: int = 16, lr: float = 0.18) -> None:
        """
        Learn to say another kind of sentence, such as "yes , the {n} is {q} .", from hearing it
        about different objects. Only synapses of this kind of sentence change.
        """
        words = sentence.split()
        self.grow(n_plans=plan_idx + 1)
        for w in words:
            if w not in ("{n}", "{q}"):
                self.add_spoken_word(w)
        nouns = list(self.sensory_brain.noun_word_to_slot.items())
        for i in range(exposures):
            noun, slot = nouns[i % len(nouns)]
            a = i % N_ATTRS
            tokens = [{"{n}": noun, "{q}": ATTRIBUTE_WORDS[a]}.get(w, w) for w in words] + ["<EOS>"]
            _, ties = self._learn_sentence(
                tokens, plan_idx, noun, slot, (a, a), {ATTRIBUTE_WORDS[a]: 2}, lr, own_plan_only=True
            )
            if ties:
                raise AssertionError("simultaneous spikes while learning to reply")

    def learn_meaning(self, word: str, meaning: str) -> None:
        """
        Being told what a word means. The meaning fires just after the word and all others just
        before it, until the word alone evokes it. It replaces what the word meant before.
        """
        if not self.learned_attention:
            raise ValueError("this brain's attention is wired by hand; build it with learned_attention=True")
        cell = self._notice_word(word)
        net = self.cortex
        word0, meaning0 = net.populations["HEARD_WORD"].start_idx, net.populations["MEANING"].start_idx
        target = _MEANING_IDX[meaning]
        others = [m for m in range(len(MEANINGS)) if m != target]
        for _ in range(12):
            if self.hear([word]) == [(word, meaning)]:
                return
            sim = net.run(
                ext_times=np.array([1.0 + 0.01 * m for m in others] + [3.0, 6.0]),
                ext_neurons=np.array([meaning0 + m for m in others] + [word0 + cell, meaning0 + target], dtype=np.int32),
                ext_currents=np.array([12.0] * len(others) + [1.85, 12.0], dtype=np.float32),
                t_max=self.WORD_GAP_MS, enable_learning=True, group_lr=self._word_lr_arr * np.float32(0.4),
                group_tx_gain=self._g_tx_silent_arr, a_plus=1.0, a_minus=1.0, ltd_inactive=0.0, backend=self.backend,
            )
            if sim.simultaneous_count:
                raise AssertionError("simultaneous spikes while learning a word")
        raise RuntimeError(f"{word!r} could not be linked to {meaning!r}")

    def _think_and_generate_with_slots(
        self,
        prompt: str,
        parsed: ParsedPrompt,
        wm_slots: List[WorkingMemorySlotState],
        wm_reused: bool = False,
        turn_index: int = 1,
        max_gen_tokens: int = 13,
    ) -> ThoughtGenerationResult:
        # Names picked up by the senses alone, such as while exploring, have no spoken word yet
        for word, noun_slot in self.sensory_brain.noun_word_to_slot.items():
            if not self._can_say(word, noun_slot):
                self._learn_to_say(word)

        n_slots = len(wm_slots)
        use_relational = (parsed.relation_cue in REL_KEYS) and (n_slots >= 2)

        # ---- STEP 2: 6-Head Dendritic Spiking Attention + Optional Layer-2 Relational Routing + Thought FFN ----
        net = self.cortex
        ext_t: List[float] = []
        ext_n: List[int] = []
        ext_c: List[float] = []

        attr_to_i = _ATTR_TO_IDX
        q_pop_map = _Q_POP_MAP
        valid_pos_cues = [
            (a, h) for a, h in parsed.query_cues if h in HEAD_ATTR_SLICES and a in attr_to_i
        ]
        valid_neg_cues = [
            (a, h) for a, h in getattr(parsed, "negated_cues", ()) if a in attr_to_i
        ]
        n_pos_cues = len(valid_pos_cues)
        has_neg = len(valid_neg_cues) > 0

        # Every query below is a single volley. Two volleys closer than about 4 ms add up in a
        # coincidence neuron and fire it although memory holds nothing that matches.
        # Synchronized Working-Memory Value volley timing (after the slowest possible choice)
        pure_negation = has_neg and n_pos_cues == 0
        volley_t = 8.2 if use_relational else 6.7 if pure_negation else 5.5 if (n_pos_cues >= 2 or has_neg) else 4.6
        for s_idx, slot in enumerate(wm_slots):
            k_start = net.populations[f"WM_KEY_{s_idx}"].start_idx
            vn_start = net.populations[f"WM_VAL_NOUN_{s_idx}"].start_idx
            va_start = net.populations[f"WM_VAL_ATTR_{s_idx}"].start_idx
            tc_start = net.populations[f"TIME_CELL_{s_idx}"].start_idx

            # Sensory Key spikes (stronger contrast key -> earlier spike arrival in [1.0, 5.2] ms!)
            for a_i in range(N_ATTRS):
                val = float(slot.contrast_keys[a_i])
                if val >= 0.36:
                    lat = 1.0 + (1.0 - val) * 6.5 + s_idx * 0.017 + a_i * 0.007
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
            # ONLY the winning TRN SLOT_GATE or Layer-2 REL_SLOT_GATE adds +0.80 to push values past threshold!)
            ext_t.append(volley_t + s_idx * 0.03)
            ext_n.append(vn_start + slot.noun_slot)
            ext_c.append(1.80)
            for a_i in range(N_ATTRS):
                abs_v = float(slot.sensory_profile[a_i])
                if abs_v >= 0.38:
                    ext_t.append(volley_t + (1.0 - abs_v) * 1.4 + a_i * 0.011 + s_idx * 0.02)
                    ext_n.append(va_start + a_i)
                    ext_c.append(1.80)

        # Biophysical GABAergic Negation Query (Q_NEG -> NEG_COINC_s -> NEG_GABA_s -| SLOT_GATE_s)
        if has_neg:
            q_neg_start = net.populations["Q_NEG"].start_idx
            for attr_name, _ in valid_neg_cues:
                a_i = attr_to_i[attr_name]
                ext_t.append(2.0 + a_i * 0.013)
                ext_n.append(q_neg_start + a_i)
                ext_c.append(1.80)

        active_entity_cues = False
        q_time = 2.8 if has_neg else 2.0
        for attr_name, head_name in valid_pos_cues:
            a0, _ = HEAD_ATTR_SLICES[head_name]
            local_a = attr_to_i[attr_name] - a0
            q_start = net.populations[q_pop_map[head_name]].start_idx
            ext_t.append(q_time + local_a * 0.019)
            ext_n.append(q_start + local_a)
            ext_c.append(1.80)
            active_entity_cues = True

        # Pure negation (no positive cue): tonic selection drive to all present SLOT_GATEs, late enough
        # for NEG_GABA to have clamped slots that hold the negated quality only weakly
        if pure_negation:
            for s_idx in range(n_slots):
                sg_pop = net.populations[f"SLOT_GATE_{s_idx}"]
                for k_sg in range(sg_pop.size):
                    ext_t.append(5.8 + s_idx * 0.037 + k_sg * 0.004)
                    ext_n.append(sg_pop.start_idx + k_sg)
                    ext_c.append(1.18)

        if parsed.position_cue is not None and not active_entity_cues and not has_neg:
            pos_idx = POS_KEYS.index(parsed.position_cue) if parsed.position_cue in POS_KEYS else 3
            if pos_idx >= n_slots and pos_idx < 3:
                pos_idx = 3
            q_pos_start = net.populations["Q_POS"].start_idx
            ext_t.append(2.0)
            ext_n.append(q_pos_start + pos_idx)
            ext_c.append(1.80)

        if use_relational:
            rel_idx = REL_KEYS.index(str(parsed.relation_cue))
            q_rel_start = net.populations["Q_REL"].start_idx
            ext_t.append(5.0)
            ext_n.append(q_rel_start + rel_idx)
            ext_c.append(1.80)
            occ_start = net.populations["WM_OCCUPANCY"].start_idx
            for s_idx in range(n_slots):
                ext_t.append(6.5 + s_idx * 0.037)
                ext_n.append(occ_start + s_idx)
                ext_c.append(1.80)

        act_idx = ACTION_MODES.index(parsed.action_mode)
        q_act_start = net.populations["Q_ACTION"].start_idx
        act_times = (10.2, 13.2, 16.2) if use_relational else (6.5, 9.5, 12.5)
        for qt in act_times:
            ext_t.append(qt)
            ext_n.append(q_act_start + act_idx)
            ext_c.append(2.35)

        # Query-driven divisive shunting for multi-cue conjunction:
        # When K >= 2 cues are queried simultaneously, scale ATTN_*->SLOT_GATE_* gain by 1/(0.80*K)
        # so a single-cue distractor remains strictly subthreshold (<1.00) while a conjunctive target fires!
        base_tx_arr = self._g_tx_attn_rel_arr if use_relational else self._g_tx_attn_arr
        if n_pos_cues >= 2:
            shunt_gain = 1.0 / (0.80 * float(n_pos_cues))
            attn_tx_gain = base_tx_arr.copy()
            attn_tx_gain[self._slot_gate_attn_group_ids] = shunt_gain
        else:
            attn_tx_gain = base_tx_arr

        t_max_attn = 38.0 if use_relational else 34.0
        sim_attn = net.run(
            ext_times=np.array(ext_t, dtype=np.float64),
            ext_neurons=np.array(ext_n, dtype=np.int32),
            ext_currents=np.array(ext_c, dtype=np.float32),
            t_max=t_max_attn,
            enable_learning=False,
            group_tx_gain=attn_tx_gain,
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

        l1_slot_scores = np.zeros(n_slots, dtype=np.float64)
        for s_idx in range(n_slots):
            sg_pop = net.populations[f"SLOT_GATE_{s_idx}"]
            cnts = sim_attn.spike_counts[sg_pop.slice]
            fst = sim_attn.first_spike_times[sg_pop.slice]
            fired = cnts > 0
            if np.any(fired):
                earliest = float(fst[fired].min())
                l1_slot_scores[s_idx] = float(cnts.sum()) * (1.0 + 0.8 * math.exp(-earliest / 12.0))

        anchor_slot = int(np.argmax(l1_slot_scores)) if float(l1_slot_scores.sum()) > 1e-8 else (n_slots - 1)

        if use_relational:
            slot_scores = np.zeros(n_slots, dtype=np.float64)
            for s_idx in range(n_slots):
                rsg_pop = net.populations[f"REL_SLOT_GATE_{s_idx}"]
                cnts = sim_attn.spike_counts[rsg_pop.slice]
                fst = sim_attn.first_spike_times[rsg_pop.slice]
                fired = cnts > 0
                if np.any(fired):
                    earliest = float(fst[fired].min())
                    slot_scores[s_idx] = float(cnts.sum()) * (1.0 + 0.8 * np.exp(-earliest / 12.0))
            if float(slot_scores.sum()) > 1e-8:
                slot_probs = (slot_scores / slot_scores.sum()).tolist()
                attended_slot = int(np.argmax(slot_scores))
            else:
                slot_probs = [1.0 if i == anchor_slot else 0.0 for i in range(n_slots)]
                attended_slot = anchor_slot
        else:
            slot_scores = l1_slot_scores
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
            mapped = self.sensory_brain.noun_slot_to_word[attended_noun_slot] if attended_noun_slot < len(self.sensory_brain.noun_slot_to_word) else None
            attended_entity = mapped or wm_slots[attended_slot].entity_name

        # Decode Layer-2 Thought FFN attributes (top-2 non-opponent winners!)
        opp_map = _OPP_MAP

        ffn_pop = net.populations["THOUGHT_FFN"]
        ffn_cnt = sim_attn.spike_counts[ffn_pop.slice].reshape(N_ATTRS, 2).sum(axis=1)
        ffn_fst = sim_attn.first_spike_times[ffn_pop.slice].reshape(N_ATTRS, 2)
        ffn_scores = np.zeros(N_ATTRS, dtype=np.float64)
        att_prof = wm_slots[attended_slot].sensory_profile
        for a_i in np.nonzero(ffn_cnt > 0)[0]:
            ai = int(a_i)
            t0a = float(ffn_fst[ai, 0])
            t0b = float(ffn_fst[ai, 1])
            if t0a >= 0.0 and t0b >= 0.0:
                t0 = t0a if t0a < t0b else t0b
            elif t0a >= 0.0:
                t0 = t0a
            elif t0b >= 0.0:
                t0 = t0b
            else:
                t0 = 30.0
            ffn_scores[ai] = float(ffn_cnt[ai]) * (1.0 + 0.65 * math.exp(-t0 / 16.0)) * (
                0.45 + 0.55 * float(att_prof[ai])
            )

        top_a_idxs: List[int] = []
        if float(ffn_scores.sum()) > 1e-8:
            for idx_cand in np.argsort(ffn_scores)[::-1]:
                ii = int(idx_cand)
                if ffn_scores[ii] <= 0.0:
                    break
                if any(opp_map.get(prev_i) == ii for prev_i in top_a_idxs):
                    continue
                top_a_idxs.append(ii)
                if len(top_a_idxs) >= 2:
                    break

        # If Volley-1 THOUGHT_INH k-WTA clamped Volley-2/Volley-3 secondary channels in THOUGHT_FFN,
        # read out the 2nd attribute from spike-coincident (RESIDUAL_ATTR > 0) & (ACTION_MOD_GATE > 0)!
        if len(top_a_idxs) < 2:
            res_a_pop = net.populations["RESIDUAL_ATTR"]
            mod_pop = net.populations["ACTION_MOD_GATE"]
            res_a_cnt = sim_attn.spike_counts[res_a_pop.slice]
            mod_cnt = sim_attn.spike_counts[mod_pop.slice]
            mod_fst = sim_attn.first_spike_times[mod_pop.slice]
            prof_att = wm_slots[attended_slot].sensory_profile
            sec_scores = np.zeros(N_ATTRS, dtype=np.float64)
            is_haz_safety = (parsed.action_mode == "safety_check") and (attr_to_i["hazard"] in top_a_idxs)
            for a_i in range(N_ATTRS):
                if a_i in top_a_idxs:
                    continue
                if any(opp_map.get(prev_i) == a_i for prev_i in top_a_idxs):
                    continue
                if res_a_cnt[a_i] > 0 and mod_cnt[a_i] > 0:
                    val_i = float(prof_att[a_i])
                    # Secondary cross-modal spillover requires genuine sensory salience (never room-temp/mild noise)
                    if a_i == 23 or (parsed.action_mode == "look_see" and a_i == 12):  # edible fallback / visual smoothness
                        min_sal = 0.45
                    elif parsed.action_mode == "taste_bite" and a_i == 15:  # wet mouthfeel requires juicy/liquid
                        min_sal = 0.68
                    else:
                        min_sal = 0.54
                    if val_i < min_sal:
                        continue
                    t_m = float(mod_fst[a_i]) if mod_fst[a_i] >= 0 else 25.0
                    # Earlier ACTION_MOD_GATE volley (Tier 2 at ~10.7ms vs Tier 3 at ~13.7ms) naturally ranks higher
                    cause_boost = 2.0 if (is_haz_safety and a_i in (8, 14, 20)) else (0.75 if a_i == 23 else 1.0)
                    sec_scores[a_i] = cause_boost * float(mod_cnt[a_i]) * (1.0 + 0.85 * np.exp(-t_m / 12.0)) * (
                        0.30 + 0.70 * val_i
                    )
            for idx_cand in np.argsort(sec_scores)[::-1]:
                ii = int(idx_cand)
                if sec_scores[ii] <= 0.0:
                    break
                if any(opp_map.get(prev_i) == ii for prev_i in top_a_idxs):
                    continue
                top_a_idxs.append(ii)
                if len(top_a_idxs) >= 2:
                    break

        if not top_a_idxs:
            mod_pop = net.populations["ACTION_MOD_GATE"]
            mod_mask = (sim_attn.spike_counts[mod_pop.slice] > 0).astype(np.float32)
            comb = att_prof * (0.25 + 0.75 * mod_mask)
            for idx_cand in np.argsort(comb)[::-1]:
                ii = int(idx_cand)
                if any(opp_map.get(prev_i) == ii for prev_i in top_a_idxs):
                    continue
                if len(top_a_idxs) == 0 or comb[ii] >= 0.38:
                    top_a_idxs.append(ii)
                if len(top_a_idxs) >= 2:
                    break

        # What is unlike the memory of the object is worth saying before what is usual for it
        gate_cnt = sim_attn.spike_counts[net.populations["ACTION_MOD_GATE"].slice]
        surprises = [i for i in wm_slots[attended_slot].surprises if gate_cnt[i] > 0]
        if surprises:
            usual, top_a_idxs = top_a_idxs, []
            for i in (*surprises, *usual):
                if len(top_a_idxs) < 2 and i not in top_a_idxs and opp_map.get(i) not in top_a_idxs:
                    top_a_idxs.append(i)

        spoken_slot = wm_slots[attended_slot]
        name_spoken = spoken_slot.entity_name if spoken_slot.only_on_paper else attended_entity
        told_words = self._recall_told_words(sim_attn, spoken_slot)
        note, doubted_note = [], False
        if not told_words or self.LOOKS_UP_WHEN_SURE:
            note, doubted_note = self._read_note(spoken_slot, name_spoken, parsed.action_mode)
        if note:
            told_words = []
        top_a_idxs = note or told_words or self._habitual_order(sim_attn, top_a_idxs)

        thought_attrs = [ATTRIBUTE_WORDS[i] for i in top_a_idxs[:2]]

        # ---- STEP 3: Autoregressive Causal Token-by-Token Spiking Generation! ----
        val_idx = 1 if ("hazard" in thought_attrs) else 0
        plan_idx = 5 if (parsed.action_mode == "safety_check" and val_idx == 1) else act_idx
        a1_i = top_a_idxs[0]
        a2_i = top_a_idxs[1] if len(top_a_idxs) >= 2 else top_a_idxs[0]
        if parsed.action_mode == "safety_check" and val_idx == 1:
            haz_i = attr_to_i["hazard"]
            other_a = [i for i in top_a_idxs if i != haz_i]
            a1_i = haz_i
            if other_a:
                a2_i = other_a[0]
            else:
                prof_att = att_prof.copy()
                prof_att[haz_i] = -1.0
                if opp_map.get(haz_i) is not None:
                    prof_att[opp_map[haz_i]] = -1.0
                a2_i = int(np.argmax(prof_att))

        single_attr_mode = (len(top_a_idxs) == 1) and not (parsed.action_mode == "safety_check" and val_idx == 1)
        gen_toks, gen_step_logs, totals, spoke = self._speak(
            plan_idx, attended_noun_slot, a1_i, a2_i, max_gen_tokens,
            skip_after=thought_attrs[0] if single_attr_mode else None,
        )
        total_gen_spikes, total_gen_sops, total_gen_ties = totals
        active_cortex_mask = (sim_attn.spike_counts > 0) | spoke

        if spoken_slot.only_on_paper:
            # There is no neuron for this name: read it aloud where a name belongs
            gen_toks = [name_spoken if t == attended_entity else t for t in gen_toks]
            attended_entity = name_spoken
        gen_text = join_tokens(gen_toks)
        asked = wm_slots[attended_slot].unfamiliar
        self._asked_about = wm_slots[attended_slot] if asked else None
        if asked:
            # A set phrase in place of the sentence, which would have named the closest known object
            gen_toks, gen_text = QUESTION.split(), QUESTION
            attended_entity = wm_slots[attended_slot].entity_name

        enc_spikes = 0 if wm_reused else sum(s.encoding_spikes for s in wm_slots)
        enc_sops = 0 if wm_reused else sum(s.encoding_sops for s in wm_slots)
        total_spikes = enc_spikes + sim_attn.total_spikes + total_gen_spikes
        total_sops = enc_sops + sim_attn.synaptic_ops + total_gen_sops
        total_ties = sim_attn.simultaneous_count + total_gen_ties
        active_cnt = min(
            int(np.sum(active_cortex_mask)) + (0 if wm_reused else int(round(0.19 * self.sensory_brain.net.n_neurons))),
            self.total_neurons,
        )

        pop_by_id = self._pop_by_id

        region_counts: Dict[str, int] = {}
        for p in net.populations.values():
            c = int(sim_attn.spike_counts[p.slice].sum())
            region_counts[p.region] = region_counts.get(p.region, 0) + c

        n_ev = min(len(sim_attn.spike_times), 650)
        ev_times = np.round(sim_attn.spike_times[:n_ev], 4).tolist()
        ev_neurons = sim_attn.spike_neurons[:n_ev].tolist()
        ev_sources = sim_attn.spike_sources[:n_ev].tolist()
        ev_v = np.round(sim_attn.spike_v[:n_ev].astype(np.float64), 3).tolist()
        ev_theta = np.round(sim_attn.spike_theta[:n_ev].astype(np.float64), 3).tolist()
        events = [
            {
                "idx": k,
                "t": ev_times[k],
                "n": ev_neurons[k],
                "src": ev_sources[k],
                "pop": pop_by_id[ev_neurons[k]][0],
                "region": pop_by_id[ev_neurons[k]][1],
                "inh": pop_by_id[ev_neurons[k]][2],
                "v": ev_v[k],
                "th": ev_theta[k],
            }
            for k in range(n_ev)
        ]

        attn_trace: Dict[str, Any] = {
            "t_max": t_max_attn,
            "cascade_spikes": int(sim_attn.total_spikes),
            "simultaneous_count": int(sim_attn.simultaneous_count),
            "region_counts": region_counts,
            "working_memory_reused": bool(wm_reused),
            "turn_index": int(turn_index),
            "wm_encoding_spikes": int(enc_spikes),
            "events": events,
        }
        if use_relational:
            attn_trace["relational_routing"] = {
                "relation_cue": parsed.relation_cue,
                "anchor_slot": int(anchor_slot),
                "anchor_entity": wm_slots[anchor_slot].entity_name,
                "target_slot": int(attended_slot),
                "target_entity": attended_entity,
                "rel_attn_spikes": int(region_counts.get("REL_ATTN", 0)),
            }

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
            attention_trace=attn_trace,
            generation_steps=gen_step_logs,
            description_recalled=bool(told_words) and not asked,
            asked=asked,
            looked_up=(bool(note) or spoken_slot.only_on_paper) and not asked,
            doubted_note=(doubted_note or spoken_slot.doubted_page is not None),
        )

    def _rebuild_cortex_csr(self) -> None:
        self.cortex.rebuild_csr()

    # -----------------------------------------------------------------------
    # Checkpoint Save & Load (Full Weights + Vocabulary + Sensory Brain!)
    # -----------------------------------------------------------------------
    def save_checkpoint(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sens_path = path.with_suffix(".sensory.npz")
        self.sensory_brain.save(sens_path)
        calibration = None
        if self.sensory_baseline_mean is not None:
            calibration = np.stack((self.sensory_baseline_mean, self.sensory_baseline_std)).tolist()
        # Sprouted synapses can't be built again from the seed, so a grown brain saves them all
        grown = len(self.growths) > 1 and self.sprouts_speech
        synapses = {f"cortex_all_{k}": v for k, v in self.cortex.synapse_state().items()} if grown else {}
        if self.consequences is not None:
            self.consequences.save(path.with_suffix(".consequences.npz"))
        np.savez_compressed(
            path,
            **synapses,
            cortex_syn_weight=self.cortex.syn_weight,
            cortex_syn_post=self.cortex.syn_post,
            cortex_theta_base=self.cortex.theta_base,
            meta_json=json.dumps(
                {
                    "seed": self.seed,
                    "rng_state": self.rng.bit_generator.state,
                    # The built-in sampler makes new views during online teaching.
                    # Custom training worlds are supplied separately from the brain.
                    "world_rng_state": self.world.rng.bit_generator.state if type(self.world) is EmbodiedWorld else None,
                    "stage": self.stage,
                    "sleep_cycles": self.sleep_cycles,
                    "pretrain_episodes_seen": self.pretrain_episodes_seen,
                    "sensory_first_grounded": self.sensory_first_grounded,
                    "sensory_calibration": calibration,
                    "learned_attention": self.learned_attention,
                    "operations": None if self.operations is None else {
                        w: [float(x) for x in v] for w, v in self.operations.weights.items()},
                    "heard_words": self.heard_words,
                    "vocab": self.vocab,
                    "growths": self.growths,
                    "sprouts_speech": self.sprouts_speech,
                    "sensory_path": sens_path.name,
                    "knows_consequences": self.consequences is not None,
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
            learned_attention=bool(meta.get("learned_attention", False)),
            learned_operations=meta.get("operations") is not None,
        )
        # Sleep and new lessons can change the sensory weights without
        # recalibrating speech. Older files use the constructor's estimate.
        if "sensory_calibration" in meta:
            calibration = meta["sensory_calibration"]
            if calibration is None:
                model.sensory_baseline_mean = model.sensory_baseline_std = None
            else:
                values = np.asarray(calibration, dtype=np.float32)
                if values.shape != (2, N_ATTRS) or not np.isfinite(values).all():
                    raise ValueError("invalid sensory calibration in checkpoint")
                model.sensory_baseline_mean, model.sensory_baseline_std = values
        # Grow in the same steps as the saved brain did, so that it gets the same synapses
        first, *later = meta.get("growths") or [model._sizes()]
        model.sprouts_speech = bool(meta.get("sprouts_speech", False))
        if first != model._sizes():
            for k, v in first.items():
                setattr(model, k, v)
            model.cortex = EventDrivenSpikingNetwork(seed=model.seed + 500)
            model._build_transformer_cortex()
            model.growths = [first]
        for sizes in later:
            model.grow(**sizes)
        if "cortex_all_syn_pre" in data:
            model.cortex.restore_synapses({k: data[f"cortex_all_{k}"] for k in model.cortex.synapse_state()})
        if model.operations is not None:
            model.operations.weights = {w: np.array(v) for w, v in meta["operations"].items()}
        saved_w = data["cortex_syn_weight"].astype(np.float32)
        saved_post = data["cortex_syn_post"].astype(np.int32)
        saved_th = data["cortex_theta_base"].astype(np.float32)
        n_saved_syn = len(saved_w)
        n_cur_syn = len(model.cortex.syn_weight)
        if n_saved_syn == n_cur_syn:
            model.cortex.syn_weight[:] = saved_w
            model.cortex.syn_post[:] = saved_post
        elif n_saved_syn < n_cur_syn:
            # Backward-compatible load of pre-negation/pre-relational checkpoints
            model.cortex.syn_weight[:n_saved_syn] = saved_w
            model.cortex.syn_post[:n_saved_syn] = saved_post
        else:
            raise ValueError(f"Checkpoint has more synapses ({n_saved_syn}) than cortex ({n_cur_syn})")

        n_saved_neu = len(saved_th)
        n_cur_neu = len(model.cortex.theta_base)
        if n_saved_neu == n_cur_neu:
            model.cortex.theta_base[:] = saved_th
        elif n_saved_neu < n_cur_neu:
            model.cortex.theta_base[:n_saved_neu] = saved_th
        else:
            raise ValueError(f"Checkpoint has more neurons ({n_saved_neu}) than cortex ({n_cur_neu})")
        model.heard_words = dict(meta.get("heard_words", {}))
        if meta.get("knows_consequences"):
            model.consequences = Consequences.load(path.with_suffix(".consequences.npz"), backend=model.backend)
        model._rebuild_cortex_csr()
        model.stage = int(meta["stage"])
        model.sleep_cycles = int(meta["sleep_cycles"])
        model.pretrain_episodes_seen = int(meta["pretrain_episodes_seen"])
        model.vocab = list(meta["vocab"])
        model.tok2id = {t: i for i, t in enumerate(model.vocab)}
        model.id2tok = {i: t for i, t in enumerate(model.vocab)}
        # Continue random draws for word lessons, sprouting and replay after
        # rebuilding the network. Legacy files keep their seeded streams.
        if "rng_state" in meta:
            model.rng.bit_generator.state = meta["rng_state"]
        if meta.get("world_rng_state") is not None:
            model.world.rng.bit_generator.state = meta["world_rng_state"]
        if len(model.growths) == 1:
            model.sprouts_speech = True   # nothing has grown yet, so new words can sprout
        return model
