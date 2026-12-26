"""
NeuroGenesis 6-Region Developmental Spiking Brain Connectome.

Anatomically inspired multi-region cortical architecture built exclusively on our
strictly asynchronous, one-neuron-at-a-time continuous-time event-driven engine:

  Sensory Input Receptors (304 neurons):
    - vis_in   (96) : Retina + LGN Color-Opponent + V1 Gabor Oriented Edges
    - touch_in (48) : Somatosensory Mechanoreceptors & Thermoreceptors (8D x 6)
    - taste_in (60) : Gustatory Chemoreceptors + Olfactory Bulb + Valence (10D x 6)
    - sound_in (36) : Cochlear Acoustic Receptors (6D x 6)
    - noun_in  (36) : Spoken Object Noun Input (24 core nouns + 12 neurogenesis slots, more when needed)
    - attr_in  (28) : Spoken Sensory Attribute Input (28 grounded adjectives)

  Cortical Processing Regions (628 neurons: 568 Excitatory Pyramidal + 60 GABAergic Interneurons):
    1. Visual Cortex (V_IT: 120 E + 12 graded fast-spiking I)
    2. Somatosensory Cortex (S1_TOUCH: 80 E + 8 graded fast-spiking I)
    3. Gustatory & Olfactory Cortex (GC_TASTE: 80 E + 8 graded fast-spiking I)
    4. Auditory Cortex (A1_SOUND: 64 E + 6 graded fast-spiking I)
    5. Multimodal Association Hub / ATL-Hippocampus (MAC_HUB: 160 E + 16 graded fast-spiking I)
    6. Dual-Stream Language Cortex (Wernicke/Broca):
         - LANG_NOUN (36 E + 6 strict WTA I) : Object naming & hub comprehension
         - LANG_ATTR (28 E + 4 multi-label I): Sensory adjectives & compositional grounding

  Biological Mechanisms Implemented (Zero Global Backpropagation):
    - Strictly sequential continuous-time event-driven ALIF spiking (1 event popped at a time)
    - Strict Dale's Law E/I separation + 3-tier graded PV/chandelier lateral inhibition (k-WTA)
    - Neonatal silent-synapse initialization (Kerchner & Nicoll 2008)
    - Coincidence-gated multimodal assembly recruitment in MAC_HUB
    - Developmental critical periods (Sight -> Touch -> Taste -> Sound -> Words -> Sleep)
    - Hasselmo (1999) cholinergic encoding-vs-retrieval presynaptic gating
    - Hickok & Poeppel (2007) Dual-Stream speech production vs comprehension gating
    - Local causal STDP & hippocampal symmetric coincidence STDP (Mishra et al. 2016)
    - Turrigiano homeostatic synaptic scaling & critical-period intrinsic plasticity
    - Tononi & Cirelli (SHY) NREM hippocampal sleep replay & synaptic downscaling
    - Online few-shot adult hippocampal neurogenesis for learning brand-new concepts live
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.brain import gaze
from neurogenesis.engine.encoders import (
    SOUND_DIMS,
    TASTE_DIMS,
    TOUCH_DIMS,
    PopulationEncoder,
    VisualRetinaEncoder,
    encode_to_asynchronous_spikes,
)
from neurogenesis.engine.network import EventDrivenSpikingNetwork, SimulationResult
from neurogenesis.world.sensory_world import (
    ATTRIBUTE_WORDS,
    CORE_CONCEPTS,
    SensorySample,
)


# For each sense, its receptors and the interneurons of the direct path from them to the words
_DIRECT_PATHS: Dict[str, Tuple[str, str]] = {
    "vision": ("vis_in", "EYE_inh"),
    "touch": ("touch_in", "SKIN_inh"),
    "taste": ("taste_in", "TONGUE_inh"),
    "sound": ("sound_in", "EAR_inh"),
}
_MEMORY_SENSES: Tuple[str, ...] = ("image", "touch", "taste", "sound")


@dataclass(frozen=True)
class DevelopmentalStage:
    stage_id: int
    name: str
    age_label: str
    description: str
    active_modalities: Tuple[str, ...]
    plastic_tracts: Dict[str, float]


# The senses' own input maps (*_in->*) learn slowly on purpose. Learning them faster pulls
# similar objects onto the same neurons, and what is merged there cannot be told apart later.
DEVELOPMENTAL_STAGES: Tuple[DevelopmentalStage, ...] = (
    DevelopmentalStage(
        stage_id=1,
        name="Sight Awakening",
        age_label="0-3 Months (Visual Critical Period)",
        description="Retinal & V1->IT visual cortex self-organizes object shapes, colors, and textures purely from sight without touch, taste, sound, or words.",
        active_modalities=("vision",),
        plastic_tracts={"vis_in->V_IT": 0.0285},
    ),
    DevelopmentalStage(
        stage_id=2,
        name="Touch & Visuo-Tactile Binding",
        age_label="3-6 Months (Somatosensory Integration)",
        description="Somatosensory cortex S1 matures as the infant grasps objects; coincidence detection in MAC_HUB binds sight and touch into grounded multimodal concepts.",
        active_modalities=("vision", "touch"),
        plastic_tracts={
            "vis_in->V_IT": 0.0015,
            "touch_in->S1_TOUCH": 0.003,
            "V_IT->MAC_HUB": 0.16,
            "S1_TOUCH->MAC_HUB": 0.16,
            "MAC_HUB->V_IT": 0.18,
            "MAC_HUB->S1_TOUCH": 0.18,
            "MAC_HUB->MAC_HUB": 0.08,
            "V_IT->S1_TOUCH": 0.14,
            "S1_TOUCH->V_IT": 0.14,
        },
    ),
    DevelopmentalStage(
        stage_id=3,
        name="Taste, Smell & Oral Grounding",
        age_label="6-10 Months (Gustatory-Olfactory Grounding)",
        description="Gustatory & olfactory cortex GC develops during oral exploration, binding sweet/sour/salty/bitter/spicy flavor and edibility/hazard valence onto visuo-tactile objects.",
        active_modalities=("vision", "touch", "taste"),
        plastic_tracts={
            "taste_in->GC_TASTE": 0.003,
            "GC_TASTE->MAC_HUB": 0.18,
            "MAC_HUB->GC_TASTE": 0.20,
            "MAC_HUB->MAC_HUB": 0.03,
            "V_IT->GC_TASTE": 0.15,
            "GC_TASTE->V_IT": 0.15,
            "S1_TOUCH->GC_TASTE": 0.15,
            "GC_TASTE->S1_TOUCH": 0.15,
        },
    ),
    DevelopmentalStage(
        stage_id=4,
        name="Auditory & Acoustic Grounding",
        age_label="10-14 Months (Acoustic World Integration)",
        description="Auditory cortex A1 binds environmental acoustics (crunch, splash, crackle, harmonic ring, silence) onto mature multimodal sensorimotor concepts.",
        active_modalities=("vision", "touch", "taste", "sound"),
        plastic_tracts={
            "sound_in->A1_SOUND": 0.003,
            "A1_SOUND->MAC_HUB": 0.18,
            "MAC_HUB->A1_SOUND": 0.20,
            "V_IT->A1_SOUND": 0.14,
            "A1_SOUND->V_IT": 0.14,
            "S1_TOUCH->A1_SOUND": 0.14,
            "A1_SOUND->S1_TOUCH": 0.14,
            "MAC_HUB->MAC_HUB": 0.02,
        },
    ),
    DevelopmentalStage(
        stage_id=5,
        name="Language & Grounded Words",
        age_label="14-24+ Months (Lexical-Semantic Explosion)",
        description="Spoken object nouns bind to MAC_HUB engrams while sensory adjectives bind to primary sensory cortices, enabling naming, word-to-imagery simulation, and novel phrase composition.",
        active_modalities=("vision", "touch", "taste", "sound", "language"),
        plastic_tracts={
            "MAC_HUB->LANG_NOUN": 0.22,
            "LANG_NOUN->MAC_HUB": 0.26,
            "V_IT->LANG_NOUN": 0.18,
            "S1_TOUCH->LANG_NOUN": 0.16,
            "GC_TASTE->LANG_NOUN": 0.16,
            "A1_SOUND->LANG_NOUN": 0.14,
            "LANG_NOUN->V_IT": 0.16,
            "LANG_NOUN->S1_TOUCH": 0.16,
            "LANG_NOUN->GC_TASTE": 0.16,
            "LANG_NOUN->A1_SOUND": 0.16,
            "MAC_HUB->LANG_ATTR": 0.16,
            "LANG_ATTR->MAC_HUB": 0.16,
            "V_IT->LANG_ATTR": 0.18,
            "LANG_ATTR->V_IT": 0.20,
            "S1_TOUCH->LANG_ATTR": 0.18,
            "LANG_ATTR->S1_TOUCH": 0.20,
            "GC_TASTE->LANG_ATTR": 0.18,
            "LANG_ATTR->GC_TASTE": 0.20,
            "A1_SOUND->LANG_ATTR": 0.18,
            "LANG_ATTR->A1_SOUND": 0.20,
        },
    ),
    DevelopmentalStage(
        stage_id=6,
        name="Sleep Replay & Consolidation",
        age_label="NREM Slow-Wave Consolidation",
        description="Offline hippocampal replay reactivates stored multimodal episodes while Tononi-Cirelli synaptic downscaling (SHY) prunes cross-talk noise and stabilizes long-term engrams.",
        active_modalities=(),
        plastic_tracts={
            "MAC_HUB->MAC_HUB": 0.03,
            "MAC_HUB->V_IT": 0.03,
            "MAC_HUB->S1_TOUCH": 0.03,
            "MAC_HUB->GC_TASTE": 0.03,
            "MAC_HUB->A1_SOUND": 0.03,
            "MAC_HUB->LANG_NOUN": 0.04,
            "LANG_NOUN->MAC_HUB": 0.04,
            "V_IT->LANG_NOUN": 0.03,
            "GC_TASTE->MAC_HUB": 0.025,
            "A1_SOUND->MAC_HUB": 0.025,
        },
    ),
)


@dataclass
class BrainPerception:
    """Decoded multimodal perception and top-down mental imagery from a single spike cascade."""
    sim: SimulationResult
    stage_id: int
    input_modalities: List[str]
    imagined_image: Optional[np.ndarray]        # (24, 24, 3) float32 in [0, 1]
    imagined_touch: Optional[np.ndarray]        # (8,) float32 in [0, 1]
    imagined_taste: Optional[np.ndarray]        # (10,) float32 in [0, 1]
    imagined_sound: Optional[np.ndarray]        # (6,) float32 in [0, 1]
    predicted_nouns: List[Tuple[str, float]]
    predicted_attributes: List[Tuple[str, float]]
    region_spike_counts: Dict[str, int]
    region_first_spike_ms: Dict[str, Optional[float]]
    region_active_fractions: Dict[str, float]
    activities: Dict[str, np.ndarray]


class NeuroGenesisBrain:
    """Full 6-region human-inspired developmental spiking brain model."""

    N_VIS_IN = 96
    N_TOUCH_IN = 48
    N_TASTE_IN = 60
    N_SOUND_IN = 36
    N_NOUN_SLOTS = 36   # 24 core nouns + 12 spare neurogenesis slots [24..35]
    N_ATTR_SLOTS = 28   # 28 grounded sensory attributes

    N_V_IT = 120
    N_S1 = 80
    N_GC = 80
    N_A1 = 64
    N_MAC = 160

    NOVEL_NOUN_OFFSET = 24
    SPARE_WORDS = 12     # word neurons kept free for new words, and grown at a time when they run out
    BALANCE_ON_TEACH = True

    # How far sight's own input map may drift, relative to the stage rates. Shared by all
    # known objects, so a richer world changes the map less per look.
    SIGHT_PLASTICITY = 4.8

    # Naming an object from the senses (see `_naming_gains`)
    NAMING_TAU_M = 80.0      # ms over which a word neuron adds up evidence before it speaks
    NAMING_DRIVE = 2.7       # total evidence the active senses may send to one word neuron
    NAMING_HUB_SHARE = 0.3   # strength of the hub's vote relative to a sense that is really active

    REPLAYED_PER_WORD = 3    # memories of each object that sleep goes through
    # The direct paths from the eye and the other senses to the word neurons (only with
    # `eye_to_words` and `senses_to_words`)
    EYE_TO_WORD_RATE = 0.02   # least that a look moves a word's picture; the first looks move it more
    EYE_TO_WORD_NORM = 0.5    # total strength (root of summed squares) of a word's picture
    EYE_TO_WORD_DRIVE = 0.6
    # Evidence a word gets from a sense never met with it, against what words usually get. A little
    # more than usual, so that half-known things are not mistaken for well-known look-alikes.
    UNMET_SHARE = 1.2
    NAMED_TO_SENSES = 2.0     # gain from a word that sight has found onto the senses it is imagined with
    URGE = 1.6                # total push given to every word neuron at the end of a look
    URGE_MS = (74.0, 90.0)
    URGE_STEPS = 80
    EYE_INHIBITION = 0.8      # share of what all words' pictures have in common that is cancelled
    # Telling look-alikes apart by what does not vary between looks of the same thing (`_tune_eye`)
    LOOKS_TO_TUNE = 200       # looks to have seen before relying on how looks vary
    LEAST_SPREAD = 0.0005     # variation expected of every receptor even if none was seen
    TUNED_NORM = 0.7          # strength (root mean square over words) of the tuned synapses

    # Choosing where to look, in units of familiarity (0-1)
    MOVEMENT_TRUST = 0.1      # how much the best-moving candidate gains
    OBJECT_TRUST = 0.005      # what one unit of log-odds of being an object is worth
    WORTH_A_LOOK = 30         # candidates that are compared with known objects; the best was among the first 20 in 1,200 films
    LIKENESS_TRUST = 0.0006   # what one unit of log-likelihood of being a known object is worth

    def __init__(self, seed: int = 42, size: int = 1, nouns: Sequence[str] = CORE_CONCEPTS,
                 *, eye_to_words: bool = True, seeks_objects: bool = True,
                 senses_to_words: bool = True):
        """
        `size` multiplies every sensory cortex and the hub. Each memory is then carried by
        `size` times more neurons with proportionally weaker synapses, so the total drive
        onto any neuron stays the same. (Adding neurons without that keeps memories as
        coarse as before and makes naming from sight worse.)

        `nouns` are the words the brain grows up with. There is room for 12 more, and when that
        is used up the brain grows new word neurons, 12 at a time. Those connect only to the
        receptors (see `senses_to_words`), not to the cortex and the hub, which are full by then:
        more objects there would only wear out the memories of earlier ones.

        `eye_to_words` adds a direct path from the eye to the word neurons. The visual cortex
        answers with about five neurons per picture, too few to tell apart objects that look
        different every time; this path keeps all that the eye reports.

        `senses_to_words` adds the same path for touch, taste and sound. Each word then holds
        the average of what it felt, tasted and sounded like, which learning other words does
        not touch, so many more objects can be told apart.

        `seeks_objects` makes the brain look for the object in pictures larger than its centre
        of gaze, and in films (see `look`). Otherwise it takes in the whole picture at once.
        """
        if size < 1:
            raise ValueError("size must be at least 1")
        self.size = int(size)
        self.eye_to_words = bool(eye_to_words)
        self.senses_to_words = bool(senses_to_words)
        self.seeks_objects = bool(seeks_objects)
        self._direct = {
            sense: path for sense, path in _DIRECT_PATHS.items()
            if (self.eye_to_words if sense == "vision" else self.senses_to_words)
        }
        self.NOVEL_NOUN_OFFSET = len(nouns)
        self.N_NOUN_SLOTS = len(nouns) + self.SPARE_WORDS
        for name in ("N_V_IT", "N_S1", "N_GC", "N_A1", "N_MAC"):
            setattr(self, name, getattr(type(self), name) * self.size)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Sensory encoders
        self.vis_encoder = VisualRetinaEncoder()
        self.touch_encoder = PopulationEncoder(len(TOUCH_DIMS), bins_per_dim=6, sigma=0.21)
        self.taste_encoder = PopulationEncoder(len(TASTE_DIMS), bins_per_dim=6, sigma=0.21)
        self.sound_encoder = PopulationEncoder(len(SOUND_DIMS), bins_per_dim=6, sigma=0.21)

        # Dual-stream lexical vocabulary tables
        self.noun_slot_to_word: List[Optional[str]] = [None] * self.N_NOUN_SLOTS
        self.noun_word_to_slot: Dict[str, int] = {}
        for idx, word in enumerate(nouns):
            self.noun_slot_to_word[idx] = word
            self.noun_word_to_slot[word] = idx

        self.attr_slot_to_word: List[str] = list(ATTRIBUTE_WORDS)
        self.attr_word_to_slot: Dict[str, int] = {w: i for i, w in enumerate(ATTRIBUTE_WORDS)}

        # Developmental state tracking
        self.current_stage: int = 0
        self.total_experiences: int = 0
        self.sleep_cycles_completed: int = 0
        self.stage_history: List[Dict[str, Any]] = []

        # Local Hebbian top-down generative fields (predictive-coding imagery feedback, zero backprop)
        self.gen_vis = np.full((self.N_V_IT, 24, 24, 3), 0.10, dtype=np.float32)
        self.gen_vis_count = np.zeros(self.N_V_IT, dtype=np.float32)

        self.gen_touch = np.full((self.N_S1, len(TOUCH_DIMS)), 0.5, dtype=np.float32)
        self.gen_touch_count = np.zeros(self.N_S1, dtype=np.float32)

        self.gen_taste = np.full((self.N_GC, len(TASTE_DIMS)), 0.2, dtype=np.float32)
        self.gen_taste_count = np.zeros(self.N_GC, dtype=np.float32)

        self.gen_sound = np.full((self.N_A1, len(SOUND_DIMS)), 0.3, dtype=np.float32)
        self.gen_sound_count = np.zeros(self.N_A1, dtype=np.float32)

        # How many looks, touches ... each word's picture, feel ... (vis_in->LANG_NOUN ...) is the average of
        self.times_averaged = {sense: np.zeros(self.N_NOUN_SLOTS, dtype=np.int32) for sense in _DIRECT_PATHS}

        # Each word's average picture [receptor, word], and how looks vary around the average of
        # their own word: the covariance between receptors, over all words together
        self.looks_like = np.zeros((self.N_VIS_IN, self.N_NOUN_SLOTS), dtype=np.float32)
        self.look_spread = np.zeros((self.N_VIS_IN, self.N_VIS_IN))
        self.looks_compared = 0

        # How often each range of each cue (see `gaze.CUES`) was seen on things that stood still
        # and on the thing that moved, in films
        self.object_cues = np.zeros((2, len(gaze.CUES), 10))

        # Hippocampal episodic replay buffer
        self.episodic_buffer: List[Dict[str, Any]] = []
        # Things that look different each time take more than a few memories to know again
        self.memories_per_word: int = 12 if self.eye_to_words else self.REPLAYED_PER_WORD
        self.max_episodic_buffer: int = (
            max(96, self.memories_per_word * self.N_NOUN_SLOTS) if self.eye_to_words else 96
        )

        # Build connectome
        self.growths: List[int] = []   # how many noun slots were added each time room ran out
        self._adopt(self._build_connectome(seed))
        self._solo_lang_bursts = np.array((1.5, 4.9, 8.3, 24.0, 27.4, 30.8), dtype=np.float64)
        self._multi_lang_bursts = np.array((10.0, 14.0, 38.0, 42.0), dtype=np.float64)

    def _adopt(self, net: EventDrivenSpikingNetwork) -> None:
        self.net = net
        self._vis_off = self.net.populations["vis_in"].start_idx
        self._touch_off = self.net.populations["touch_in"].start_idx
        self._taste_off = self.net.populations["taste_in"].start_idx
        self._sound_off = self.net.populations["sound_in"].start_idx
        self._noun_off = self.net.populations["noun_in"].start_idx
        self._attr_off = self.net.populations["attr_in"].start_idx
        self._encoding_tx_arr = self.net.build_group_array(self._encoding_tx_gains(()), default=1.0)

    @property
    def times_pictured(self) -> np.ndarray:
        return self.times_averaged["vision"]

    @property
    def all_known_words(self) -> Dict[str, Tuple[str, int]]:
        out: Dict[str, Tuple[str, int]] = {}
        for w, s in self.noun_word_to_slot.items():
            out[w] = ("noun", s)
        for w, s in self.attr_word_to_slot.items():
            out[w] = ("attr", s)
        return out

    def _build_connectome(self, seed: int) -> EventDrivenSpikingNetwork:
        net = EventDrivenSpikingNetwork(seed=seed)
        init_rng = np.random.default_rng(seed + 777)

        def silent_synapse_matrix(
            n_pre: int,
            n_post: int,
            active_frac: float,
            active_range: Tuple[float, float],
            silent_val: float = 0.001,
        ) -> np.ndarray:
            """Biological neonatal silent-synapse initialization (Kerchner & Nicoll 2008)."""
            mat = np.full((n_pre, n_post), silent_val, dtype=np.float32)
            k_active = max(2, int(round(n_pre * active_frac)))
            for j in range(n_post):
                chosen = init_rng.choice(n_pre, size=min(k_active, n_pre), replace=False)
                mat[chosen, j] = init_rng.uniform(active_range[0], active_range[1], size=len(chosen)).astype(np.float32)
            return mat

        grown = {"V_IT", "S1_TOUCH", "GC_TASTE", "A1_SOUND", "MAC_HUB"}

        def add_projection(name: str, pre: str, post: str, **kw: Any) -> None:
            """Project from a grown population with synapses weakened in proportion to `size`."""
            if self.size > 1 and pre in grown:
                if kw.get("weights_matrix") is not None:
                    kw["weights_matrix"] = kw["weights_matrix"] / self.size
                if "w_init_range" in kw:
                    kw["w_init_range"] = tuple(w / self.size for w in kw["w_init_range"])
                kw["w_max"] = kw["w_max"] / self.size
            net.add_projection(name, pre, post, **kw)

        # --- 1. Sensory Input Populations (304 neurons) ---
        net.add_population("vis_in", "retina", self.N_VIS_IN, is_input=True, tau_m=10.0, theta_base=1.0, tau_ref=3.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("touch_in", "touch_in", self.N_TOUCH_IN, is_input=True, tau_m=10.0, theta_base=1.0, tau_ref=3.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("taste_in", "taste_in", self.N_TASTE_IN, is_input=True, tau_m=10.0, theta_base=1.0, tau_ref=3.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("sound_in", "sound_in", self.N_SOUND_IN, is_input=True, tau_m=10.0, theta_base=1.0, tau_ref=3.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("noun_in", "language_in", self.N_NOUN_SLOTS, is_input=True, tau_m=10.0, theta_base=1.0, tau_ref=2.2, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("attr_in", "language_in", self.N_ATTR_SLOTS, is_input=True, tau_m=10.0, theta_base=1.0, tau_ref=2.2, theta_adapt_inc=0.0, heterogeneity=0.0)

        # --- 2. Cortical Excitatory Pyramidal + Fast-Spiking Graded Inhibitory Microcircuits ---
        # Fast-AHP gamma recovery (tau_theta ~ 9.5ms << 28ms volley period) lets the exact same
        # selective ~5-neuron SDR assembly phase-lock cleanly across gamma cycles without bystander turnover!
        net.add_population("V_IT", "visual", self.N_V_IT, tau_m=15.0, tau_theta=9.5, tau_ref=7.0, theta_base=1.00, theta_adapt_inc=0.95, target_rate=0.095, heterogeneity=0.04)
        net.add_population("V_IT_inh", "visual", 12, is_inhibitory=True, tau_m=14.0, tau_theta=10.0, tau_ref=6.0, theta_base=0.90, theta_adapt_inc=0.10, heterogeneity=0.0)

        net.add_population("S1_TOUCH", "touch", self.N_S1, tau_m=15.0, tau_theta=9.5, tau_ref=7.0, theta_base=1.00, theta_adapt_inc=0.95, target_rate=0.135, heterogeneity=0.04)
        net.add_population("S1_inh", "touch", 8, is_inhibitory=True, tau_m=14.0, tau_theta=10.0, tau_ref=6.0, theta_base=0.90, theta_adapt_inc=0.10, heterogeneity=0.0)

        net.add_population("GC_TASTE", "taste", self.N_GC, tau_m=15.0, tau_theta=9.5, tau_ref=7.0, theta_base=1.00, theta_adapt_inc=0.95, target_rate=0.135, heterogeneity=0.04)
        net.add_population("GC_inh", "taste", 8, is_inhibitory=True, tau_m=14.0, tau_theta=10.0, tau_ref=6.0, theta_base=0.90, theta_adapt_inc=0.10, heterogeneity=0.0)

        net.add_population("A1_SOUND", "sound", self.N_A1, tau_m=15.0, tau_theta=9.5, tau_ref=7.0, theta_base=1.00, theta_adapt_inc=0.95, target_rate=0.165, heterogeneity=0.04)
        net.add_population("A1_inh", "sound", 6, is_inhibitory=True, tau_m=14.0, tau_theta=10.0, tau_ref=6.0, theta_base=0.90, theta_adapt_inc=0.10, heterogeneity=0.0)

        # Multimodal Association Hub (MAC_HUB: 160 E + 16 I -> 24*5 = 120 + 40 neurogenesis reserve!)
        net.add_population("MAC_HUB", "association", self.N_MAC, tau_m=16.0, tau_theta=9.5, tau_ref=7.0, theta_base=1.00, theta_adapt_inc=0.95, target_rate=0.080, heterogeneity=0.04)
        net.add_population("MAC_inh", "association", 16, is_inhibitory=True, tau_m=14.0, tau_theta=10.0, tau_ref=6.0, theta_base=0.90, theta_adapt_inc=0.10, heterogeneity=0.0)

        # Dual-Stream Language Cortex (LANG_NOUN + LANG_ATTR)
        net.add_population("LANG_NOUN", "language", self.N_NOUN_SLOTS, tau_m=self.NAMING_TAU_M, tau_theta=10.0, tau_ref=2.8, theta_base=1.55, theta_adapt_inc=0.45, target_rate=0.0, heterogeneity=0.004)
        net.add_population("LANG_noun_inh", "language", 6, is_inhibitory=True, tau_m=5.5, tau_theta=8.0, tau_ref=2.2, theta_base=0.52, theta_adapt_inc=0.08, heterogeneity=0.0)

        net.add_population("LANG_ATTR", "language", self.N_ATTR_SLOTS, tau_m=14.0, tau_theta=10.0, tau_ref=3.0, theta_base=1.22, theta_adapt_inc=0.45, target_rate=0.0, heterogeneity=0.004)
        net.add_population("LANG_attr_inh", "language", 4, is_inhibitory=True, tau_m=6.0, tau_theta=8.0, tau_ref=2.2, theta_base=1.45, theta_adapt_inc=0.12, heterogeneity=0.0)

        # --- 3. Graded 3-Tier Fast-Spiking Inhibitory Microcircuits (Exact k~5 SDR k-WTA!) ---
        def add_graded_ei(exc_name: str, inh_name: str, n_exc: int, n_inh: int, e_gain: float = 0.28) -> None:
            e2i = np.full((n_exc, n_inh), e_gain, dtype=np.float32)
            i2e = np.zeros((n_inh, n_exc), dtype=np.float32)
            t1 = max(1, n_inh // 3)
            t2 = max(t1 + 1, (2 * n_inh) // 3)
            n1 = max(1, t1)
            n2 = max(1, t2 - t1)
            n3 = max(1, n_inh - t2)
            i2e[:t1, :] = -0.35 / n1
            i2e[t1:t2, :] = -1.00 / n2
            i2e[t2:, :] = -3.20 / n3
            add_projection(f"{exc_name}->{inh_name}", exc_name, inh_name, weights_matrix=e2i, w_min=0.0, w_max=1.0, delay_range=(0.06, 0.13))
            add_projection(f"{inh_name}->{exc_name}", inh_name, exc_name, weights_matrix=i2e, w_min=-4.0, w_max=0.0, delay_range=(0.06, 0.13))

        add_graded_ei("V_IT", "V_IT_inh", self.N_V_IT, 12, e_gain=0.28)
        add_graded_ei("S1_TOUCH", "S1_inh", self.N_S1, 8, e_gain=0.28)
        add_graded_ei("GC_TASTE", "GC_inh", self.N_GC, 8, e_gain=0.28)
        add_graded_ei("A1_SOUND", "A1_inh", self.N_A1, 6, e_gain=0.29)
        add_graded_ei("MAC_HUB", "MAC_inh", self.N_MAC, 16, e_gain=0.28)

        # Crisp 1-winner WTA among object nouns & gentle multi-label competition among attributes
        add_projection("LANG_NOUN->LANG_noun_inh", "LANG_NOUN", "LANG_noun_inh", connectivity=1.0, w_init_range=(0.76, 0.80), w_min=0.0, w_max=1.0, delay_range=(0.05, 0.11))
        add_projection("LANG_noun_inh->LANG_NOUN", "LANG_noun_inh", "LANG_NOUN", connectivity=1.0, w_init_range=(-0.62, -0.58), w_min=-1.2, w_max=0.0, delay_range=(0.05, 0.11))

        add_projection("LANG_ATTR->LANG_attr_inh", "LANG_ATTR", "LANG_attr_inh", connectivity=1.0, w_init_range=(0.24, 0.28), w_min=0.0, w_max=1.0, delay_range=(0.12, 0.22))
        add_projection("LANG_attr_inh->LANG_ATTR", "LANG_attr_inh", "LANG_ATTR", connectivity=1.0, w_init_range=(-0.18, -0.15), w_min=-1.0, w_max=0.0, delay_range=(0.12, 0.22))

        # --- 4. Feedforward Sensory Input -> Primary Cortical Maps (Calibrated Full-Feature Integration) ---
        add_projection(
            "vis_in->V_IT", "vis_in", "V_IT",
            weights_matrix=silent_synapse_matrix(self.N_VIS_IN, self.N_V_IT, 0.35, (0.04, 0.12)),
            w_min=0.0, w_max=0.35, delay_range=(1.0, 2.2), symmetric_stdp=False, target_weight_sum=3.20,
        )
        add_projection(
            "touch_in->S1_TOUCH", "touch_in", "S1_TOUCH",
            weights_matrix=silent_synapse_matrix(self.N_TOUCH_IN, self.N_S1, 0.35, (0.06, 0.18)),
            w_min=0.0, w_max=0.42, delay_range=(1.0, 2.2), symmetric_stdp=False, target_weight_sum=3.05,
        )
        add_projection(
            "taste_in->GC_TASTE", "taste_in", "GC_TASTE",
            weights_matrix=silent_synapse_matrix(self.N_TASTE_IN, self.N_GC, 0.35, (0.06, 0.16)),
            w_min=0.0, w_max=0.40, delay_range=(1.0, 2.2), symmetric_stdp=False, target_weight_sum=3.15,
        )
        add_projection(
            "sound_in->A1_SOUND", "sound_in", "A1_SOUND",
            weights_matrix=silent_synapse_matrix(self.N_SOUND_IN, self.N_A1, 0.40, (0.08, 0.22)),
            w_min=0.0, w_max=0.48, delay_range=(1.0, 2.2), symmetric_stdp=False, target_weight_sum=2.95,
        )
        add_projection("noun_in->LANG_NOUN", "noun_in", "LANG_NOUN", one_to_one=True, w_init_range=(3.80, 3.85), w_min=0.0, w_max=4.0, delay_range=(0.7, 1.1), symmetric_stdp=False, target_weight_sum=0.0)
        add_projection("attr_in->LANG_ATTR", "attr_in", "LANG_ATTR", one_to_one=True, w_init_range=(2.60, 2.65), w_min=0.0, w_max=3.0, delay_range=(0.7, 1.1), symmetric_stdp=False, target_weight_sum=0.0)

        # --- 5. Long-Range Myelinated Hub-and-Spoke Tracts (Exact Turrigiano on Vis/Touch->MAC!) ---
        add_projection(
            "V_IT->MAC_HUB", "V_IT", "MAC_HUB",
            weights_matrix=silent_synapse_matrix(self.N_V_IT, self.N_MAC, 0.22, (0.06, 0.14), silent_val=0.001),
            w_min=0.0, w_max=0.90, delay_range=(2.0, 3.4), symmetric_stdp=True, target_weight_sum=5.4,
        )
        add_projection(
            "S1_TOUCH->MAC_HUB", "S1_TOUCH", "MAC_HUB",
            weights_matrix=silent_synapse_matrix(self.N_S1, self.N_MAC, 0.24, (0.07, 0.16), silent_val=0.001),
            w_min=0.0, w_max=0.85, delay_range=(2.0, 3.4), symmetric_stdp=True, target_weight_sum=4.4,
        )
        add_projection("GC_TASTE->MAC_HUB", "GC_TASTE", "MAC_HUB", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.80, delay_range=(2.0, 3.4), symmetric_stdp=True, target_weight_sum=-5.0)
        add_projection("A1_SOUND->MAC_HUB", "A1_SOUND", "MAC_HUB", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.80, delay_range=(2.0, 3.4), symmetric_stdp=True, target_weight_sum=-5.0)

        # MAC_HUB -> Sensory (top-down predictive mental imagery!)
        add_projection("MAC_HUB->V_IT", "MAC_HUB", "V_IT", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.82, delay_range=(2.2, 3.8), symmetric_stdp=True, target_weight_sum=-6.0)
        add_projection("MAC_HUB->S1_TOUCH", "MAC_HUB", "S1_TOUCH", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.82, delay_range=(2.2, 3.8), symmetric_stdp=True, target_weight_sum=-6.0)
        add_projection("MAC_HUB->GC_TASTE", "MAC_HUB", "GC_TASTE", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.82, delay_range=(2.2, 3.8), symmetric_stdp=True, target_weight_sum=-6.0)
        add_projection("MAC_HUB->A1_SOUND", "MAC_HUB", "A1_SOUND", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.84, delay_range=(2.2, 3.8), symmetric_stdp=True, target_weight_sum=-6.0)

        # Intra-MAC Hippocampal CA3 Auto-Associative Pattern Completion
        add_projection("MAC_HUB->MAC_HUB", "MAC_HUB", "MAC_HUB", connectivity=0.45, allow_self=False, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.28, delay_range=(1.8, 3.0), symmetric_stdp=True, target_weight_sum=-2.5)

        # Direct Cortico-Cortical Cross-Modal Shortcuts
        for pre_p, post_p in (
            ("V_IT", "S1_TOUCH"), ("S1_TOUCH", "V_IT"),
            ("V_IT", "GC_TASTE"), ("GC_TASTE", "V_IT"),
            ("S1_TOUCH", "GC_TASTE"), ("GC_TASTE", "S1_TOUCH"),
            ("V_IT", "A1_SOUND"), ("A1_SOUND", "V_IT"),
            ("S1_TOUCH", "A1_SOUND"), ("A1_SOUND", "S1_TOUCH"),
        ):
            add_projection(f"{pre_p}->{post_p}", pre_p, post_p, connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.52, delay_range=(2.4, 4.0), symmetric_stdp=True, target_weight_sum=-4.5)

        # --- 6. Dual-Stream Language Grounding Pathways (Normalized Per-Tract Budgets!) ---
        add_projection("MAC_HUB->LANG_NOUN", "MAC_HUB", "LANG_NOUN", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.62, delay_range=(2.2, 3.6), symmetric_stdp=True, target_weight_sum=-2.65)
        add_projection("LANG_NOUN->MAC_HUB", "LANG_NOUN", "MAC_HUB", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=1.18, delay_range=(2.2, 3.6), symmetric_stdp=True, target_weight_sum=-5.5)

        sens_caps = {"V_IT": -2.85, "S1_TOUCH": -1.70, "GC_TASTE": -1.70, "A1_SOUND": -1.40}
        for sens_p in ("V_IT", "S1_TOUCH", "GC_TASTE", "A1_SOUND"):
            add_projection(f"{sens_p}->LANG_NOUN", sens_p, "LANG_NOUN", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.62, delay_range=(2.4, 3.8), symmetric_stdp=True, target_weight_sum=sens_caps[sens_p])
            add_projection(f"LANG_NOUN->{sens_p}", "LANG_NOUN", sens_p, connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=1.12, delay_range=(2.4, 3.8), symmetric_stdp=True, target_weight_sum=-5.0)

        add_projection("MAC_HUB->LANG_ATTR", "MAC_HUB", "LANG_ATTR", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.42, delay_range=(2.3, 3.8), symmetric_stdp=True, target_weight_sum=-5.0)
        add_projection("LANG_ATTR->MAC_HUB", "LANG_ATTR", "MAC_HUB", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.65, delay_range=(2.3, 3.8), symmetric_stdp=True, target_weight_sum=-5.5)

        for sens_p in ("V_IT", "S1_TOUCH", "GC_TASTE", "A1_SOUND"):
            add_projection(f"{sens_p}->LANG_ATTR", sens_p, "LANG_ATTR", connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.48, delay_range=(2.4, 3.8), symmetric_stdp=True, target_weight_sum=-5.0)
            add_projection(f"LANG_ATTR->{sens_p}", "LANG_ATTR", sens_p, connectivity=1.0, w_init_range=(0.0005, 0.002), w_min=0.0, w_max=0.95, delay_range=(2.4, 3.8), symmetric_stdp=True, target_weight_sum=-5.5)

        for sense, (receptors, inh) in self._direct.items():
            n = net.populations[receptors].size
            region = net.populations[receptors].region
            net.add_population(inh, "visual" if sense == "vision" else region, n, is_inhibitory=True, tau_m=5.0, theta_base=0.90, tau_ref=2.0, theta_adapt_inc=0.0, heterogeneity=0.0)
            add_projection(f"{receptors}->{inh}", receptors, inh, one_to_one=True, w_init_range=(2.0, 2.0), w_min=0.0, w_max=2.0, delay_range=(0.05, 0.11))
            add_projection(f"{receptors}->LANG_NOUN", receptors, "LANG_NOUN", connectivity=1.0, w_init_range=(0.0, 0.0), w_min=0.0, w_max=1.0, delay_range=(1.0, 2.2), symmetric_stdp=True)
            add_projection(f"{inh}->LANG_NOUN", inh, "LANG_NOUN", connectivity=1.0, w_init_range=(0.0, 0.0), w_min=-1.0, w_max=0.0, delay_range=(1.0, 2.2))

        net.compile()

        # Assign 3-tier graded inhibitory interneuron thresholds: Tier-3 locks out on spike #4-5!
        for inh_name in ("V_IT_inh", "S1_inh", "GC_inh", "A1_inh", "MAC_inh"):
            pop = net.populations[inh_name]
            n = pop.size
            t1 = max(1, n // 3)
            t2 = max(t1 + 1, (2 * n) // 3)
            net.theta_base[pop.start_idx:pop.start_idx + t1] = 0.70
            net.theta_base[pop.start_idx + t1:pop.start_idx + t2] = 0.96
            net.theta_base[pop.start_idx + t2:pop.end_idx] = 1.12

        return net

    # ------------------------------------------------------------------
    # Turning the Eyes to an Object
    # ------------------------------------------------------------------

    def look(
        self, view: np.ndarray, *, learning: bool = False, also: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """What the centre of gaze (24x24) sees of `view`; the first of its `glimpses`."""
        return self.glimpses(view, learning=learning, follow=False, also=also)[0]

    def glimpses(
        self, view: np.ndarray, *, learning: bool = False, follow: bool = True, also: Optional[np.ndarray] = None
    ) -> List[np.ndarray]:
        """
        What the centre of gaze (24x24) sees of `view`, which is a picture or a film (frames
        first). In a film the eyes `follow` the thing they have turned to, so there is a glimpse
        for every frame in which it is found, the one of the middle frame first.

        On a plain ground, everything that stands out is the object.

        A brain that `seeks_objects` turns to what moves in a film, to what looks like an object
        of any kind, and to what looks like one it has a word for (see `_familiarity`) or like one
        of the pictures in `also`, such as the sketches in a notebook (see `average_look`). While
        `learning` it leaves the last out, so that it does not see what it expects, and films
        teach it what objects are like: which cues go with moving and which with standing still.
        """
        view = np.asarray(view, dtype=np.float32)
        film = view if view.ndim == 4 else None
        picture = view if film is None else film[len(film) // 2]
        close_up = picture.shape == (gaze.FOVEA, gaze.FOVEA, 3)
        if close_up and (not self.seeks_objects or gaze.looked_at(picture)):
            return [picture]
        if self.seeks_objects:
            standing_out = gaze.on_bare_ground(picture)
            if standing_out is not None:
                return [gaze.look_at(picture, standing_out)]
        if close_up:
            return [picture]
        whole = gaze.shrink(picture)
        by_familiarity = not learning and self.eye_to_words and bool(self.times_pictured.any())
        knows_objects = bool(self.object_cues.any())
        if not self.seeks_objects or (film is None and not by_familiarity and not knows_objects):
            return [whole]
        if film is not None:
            film = gaze.steady(film)
            picture = film[len(film) // 2]
        masks = gaze.candidates(picture)
        if len(masks) == 0:
            return [whole]
        cues = gaze.describe(picture, masks)
        worth = self.OBJECT_TRUST * self._objectness(cues)
        if film is not None:
            evidence, motion = gaze.movement(film)
            together = gaze.moving_together(evidence, masks)
            worth += self.MOVEMENT_TRUST * together / max(float(together.max()), 0.1)
        if learning and film is not None:
            self._learn_object_cues(masks, cues, int(worth.argmax()))
        if by_familiarity:
            promising = np.argsort(-worth, kind="stable")[:self.WORTH_A_LOOK]
            looks = [gaze.look_at(picture, masks[i]) for i in promising]
            best = int((worth[promising] + self._familiarity(looks, also)).argmax())
            chosen, seen = int(promising[best]), [looks[best]]
        else:
            chosen = int(worth.argmax())
            seen = [gaze.look_at(picture, masks[chosen])]
        if film is not None and follow:
            seen += [gaze.look_at(*found) for found in gaze.follow(film, masks[chosen], motion)]
        return seen

    def _objectness(self, cues: np.ndarray) -> np.ndarray:
        """Log-odds that each candidate is an object, adding up what its cues say one by one."""
        seen = self.object_cues + 1.0
        odds = np.log(seen / seen.sum(axis=2, keepdims=True))
        return (odds[1] - odds[0])[np.arange(cues.shape[1]), cues].sum(axis=1)

    def _learn_object_cues(self, masks: np.ndarray, cues: np.ndarray, moved: int) -> None:
        """Hebbian counting: strengthen the cues of what moved, and, against them, of what stood still."""
        which = np.arange(cues.shape[1])
        self.object_cues[1, which, cues[moved]] += 1.0
        apart = (masks & masks[moved]).sum(axis=(1, 2)) < 0.2 * masks.sum(axis=(1, 2))
        for still in cues[apart]:
            self.object_cues[0, which, still] += 1.0 / apart.sum()

    def _familiarity(self, looks: Sequence[np.ndarray], also: Optional[np.ndarray] = None) -> np.ndarray:
        """How much each look is like what it is most like, a word's picture or one in `also`."""
        compare, trust = (self.likeness, self.LIKENESS_TRUST) if self.eye_is_tuned else (self.match_pictures, 1.0)
        best = compare(looks).max(axis=1)
        return trust * (best if also is None else np.maximum(best, compare(looks, also).max(axis=1)))

    @property
    def eye_is_tuned(self) -> bool:
        """Whether it has seen enough to know how looks at the same thing vary."""
        return self.looks_compared >= self.LOOKS_TO_TUNE

    def likeness(self, looks: Sequence[np.ndarray], pictures: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Log-likelihood, up to a constant, of each look for each word (by slot), given how looks
        vary around a word's picture. It is what the tuned synapses convey (see `_tune_eye`).
        `pictures` (one per column) replaces those of the words.
        """
        seen = self._eye_spikes(looks)
        known = self.times_pictured > 0 if pictures is None else np.ones(pictures.shape[1], dtype=bool)
        pictures = self.looks_like.T / self.EYE_TO_WORD_NORM if pictures is None else pictures.T
        precision = np.linalg.inv(self.look_spread + self.LEAST_SPREAD * np.eye(self.N_VIS_IN))
        apart = ((seen @ precision) * seen).sum(axis=1)[:, None] - 2.0 * seen @ precision @ pictures.T
        apart += ((pictures @ precision) * pictures).sum(axis=1)
        return np.where(known, -0.5 * apart, -np.inf)

    def match_pictures(self, looks: Sequence[np.ndarray], pictures: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Cosine between each look and each word's picture, by word slot; 0 for words never pictured.
        `pictures` (one per column) replaces those of the words.
        """
        if pictures is None:
            pictures = self._pictures("vision") * (self.times_pictured > 0)
        return self._eye_spikes(looks) @ (pictures / np.maximum(np.linalg.norm(pictures, axis=0), 1e-9))

    def average_look(self, looks: Sequence[np.ndarray]) -> np.ndarray:
        """The picture that a word would come to hold after hearing it with each of these looks (see `_average_words`)."""
        return self._eye_spikes(looks).mean(axis=0)

    def _receptors(self, looks: Sequence[np.ndarray]) -> np.ndarray:
        """What the eye's receptors report on average over several glimpses of one thing."""
        return np.mean([self.vis_encoder.encode(x) for x in looks], axis=0)

    def _eye_spikes(self, looks: Sequence[np.ndarray]) -> np.ndarray:
        """The number of spikes each receptor would send in a full look, as in `build_external_spikes`, at length 1 for each look."""
        spikes = self._spikes_of(np.array([self.vis_encoder.encode(x) for x in looks]))
        return spikes / (np.linalg.norm(spikes, axis=1, keepdims=True) + 1e-9)

    @staticmethod
    def _spikes_of(receptors: np.ndarray) -> np.ndarray:
        return sum((receptors >= threshold).astype(np.float32) for threshold in (0.14, 0.26, 0.38))

    # ------------------------------------------------------------------
    # Asynchronous Multimodal Spike Encoding
    # ------------------------------------------------------------------

    def build_external_spikes(
        self,
        *,
        image: Optional[np.ndarray] = None,
        glimpses: Sequence[np.ndarray] = (),
        touch: Optional[np.ndarray] = None,
        taste: Optional[np.ndarray] = None,
        sound: Optional[np.ndarray] = None,
        words: Optional[Sequence[str]] = None,
        n_volleys: int = 2,
        use_jitter: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Encode any subset of modalities into one unified chronological asynchronous spike train.
        `glimpses` are more looks at what `image` shows; the receptors then report the average.
        """
        t_parts: List[np.ndarray] = []
        n_parts: List[np.ndarray] = []
        c_parts: List[np.ndarray] = []
        active_mods: List[str] = []
        rng = self.rng if use_jitter else None
        single_pre_sorted = True

        if image is not None:
            active_mods.append("vision")
            vis_act = self._receptors([image, *glimpses])
            t, n, c = encode_to_asynchronous_spikes(
                vis_act, self._vis_off,
                t_start=0.5, latency_span=13.5, n_volleys=n_volleys, volley_period=28.0,
                threshold=0.14, spike_current=1.65, rng=rng,
            )
            t_parts.append(t); n_parts.append(n); c_parts.append(c)

        if touch is not None:
            active_mods.append("touch")
            touch_act = self.touch_encoder.encode(touch)
            t, n, c = encode_to_asynchronous_spikes(
                touch_act, self._touch_off,
                t_start=0.8, latency_span=13.0, n_volleys=n_volleys, volley_period=28.0,
                threshold=0.18, spike_current=1.65, rng=rng,
            )
            t_parts.append(t); n_parts.append(n); c_parts.append(c)

        if taste is not None:
            active_mods.append("taste")
            taste_act = self.taste_encoder.encode(taste)
            t, n, c = encode_to_asynchronous_spikes(
                taste_act, self._taste_off,
                t_start=1.1, latency_span=13.0, n_volleys=n_volleys, volley_period=28.0,
                threshold=0.18, spike_current=1.65, rng=rng,
            )
            t_parts.append(t); n_parts.append(n); c_parts.append(c)

        if sound is not None:
            active_mods.append("sound")
            sound_act = self.sound_encoder.encode(sound)
            t, n, c = encode_to_asynchronous_spikes(
                sound_act, self._sound_off,
                t_start=0.7, latency_span=13.0, n_volleys=n_volleys, volley_period=28.0,
                threshold=0.18, spike_current=1.65, rng=rng,
            )
            t_parts.append(t); n_parts.append(n); c_parts.append(c)

        if words:
            noun_hits: List[int] = []
            attr_hits: List[int] = []
            noun_map = self.noun_word_to_slot
            attr_map = self.attr_word_to_slot
            for w in words:
                key = w.strip().lower()
                s = noun_map.get(key)
                if s is not None:
                    if s not in noun_hits:
                        noun_hits.append(s)
                else:
                    s = attr_map.get(key)
                    if s is not None and s not in attr_hits:
                        attr_hits.append(s)
            if noun_hits or attr_hits:
                active_mods.append("language")
                solo_language = (len(active_mods) == 1)
                bursts = self._solo_lang_bursts if solo_language else self._multi_lang_bursts
                nb = bursts.shape[0]
                bi_arr = np.arange(nb, dtype=np.float64)
                wt_parts: List[np.ndarray] = []
                wn_parts: List[np.ndarray] = []
                if noun_hits:
                    n_arr = np.array(noun_hits, dtype=np.int32)
                    si_arr = np.arange(n_arr.shape[0], dtype=np.float64)
                    t_mat = bursts[:, None] + si_arr[None, :] * 0.37 + bi_arr[:, None] * 0.05
                    t_flat = t_mat.reshape(-1)
                    if rng is not None:
                        t_flat = t_flat + rng.uniform(-0.08, 0.08, size=t_flat.shape[0])
                    wt_parts.append(np.maximum(0.1, t_flat))
                    wn_parts.append(np.tile(self._noun_off + n_arr, nb))
                if attr_hits:
                    a_arr = np.array(attr_hits, dtype=np.int32)
                    si_arr = np.arange(a_arr.shape[0], dtype=np.float64)
                    t_mat = bursts[:, None] + 0.21 + si_arr[None, :] * 0.39 + bi_arr[:, None] * 0.06
                    t_flat = t_mat.reshape(-1)
                    if rng is not None:
                        t_flat = t_flat + rng.uniform(-0.08, 0.08, size=t_flat.shape[0])
                    wt_parts.append(np.maximum(0.1, t_flat))
                    wn_parts.append(np.tile(self._attr_off + a_arr, nb))
                if len(wt_parts) == 1:
                    wt_arr = wt_parts[0]
                    wn_arr = wn_parts[0]
                    single_pre_sorted = (len(noun_hits) + len(attr_hits) == 1)
                else:
                    wt_arr = np.concatenate(wt_parts)
                    wn_arr = np.concatenate(wn_parts)
                    single_pre_sorted = False
                wc_arr = np.full(wt_arr.shape[0], 1.85, dtype=np.float32)
                t_parts.append(wt_arr)
                n_parts.append(wn_arr)
                c_parts.append(wc_arr)

        if not t_parts:
            return (
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
                active_mods,
            )

        if len(t_parts) == 1:
            t_all, n_all, c_all = t_parts[0], n_parts[0], c_parts[0]
            if single_pre_sorted:
                return t_all, n_all, c_all, active_mods
            order = np.argsort(t_all, kind="stable")
            return t_all[order], n_all[order], c_all[order], active_mods

        t_all = np.concatenate(t_parts)
        n_all = np.concatenate(n_parts)
        c_all = np.concatenate(c_parts)
        order = np.argsort(t_all, kind="stable")
        return t_all[order], n_all[order], c_all[order], active_mods

    # ------------------------------------------------------------------
    # Local Hebbian Generative Top-Down Field Updates (Zero Backprop)
    # ------------------------------------------------------------------

    def _update_generative_fields(
        self,
        result: SimulationResult,
        *,
        image: Optional[np.ndarray] = None,
        touch: Optional[np.ndarray] = None,
        taste: Optional[np.ndarray] = None,
        sound: Optional[np.ndarray] = None,
        lr: float = 0.16,
    ) -> None:
        """Update local Hebbian predictive-coding feedback projections for firing cortical neurons."""
        lr_f = np.float32(lr)
        half_f = np.float32(0.5)
        cap_f = np.float32(0.75)

        def update_bank(pop_name: str, target: Optional[np.ndarray], bank: np.ndarray, counts: np.ndarray) -> None:
            if target is None:
                return
            act = self.net.get_population_activity(result, pop_name, latency_weight=0.25)
            nz = np.nonzero(act > 0.0)[0]
            if nz.size == 0:
                return
            w_act = act[nz] * np.float32(1.0 / (float(act[nz].max()) + 1e-6))
            counts[nz] += w_act
            step = np.minimum(np.maximum(lr_f * w_act, w_act / (counts[nz] + half_f)), cap_f)
            if bank.ndim == 4:
                bank[nz] += step[:, None, None, None] * (target[None, :, :, :] - bank[nz])
            else:
                bank[nz] += step[:, None] * (target[None, :] - bank[nz])

        update_bank("V_IT", image, self.gen_vis, self.gen_vis_count)
        update_bank("S1_TOUCH", touch, self.gen_touch, self.gen_touch_count)
        update_bank("GC_TASTE", taste, self.gen_taste, self.gen_taste_count)
        update_bank("A1_SOUND", sound, self.gen_sound, self.gen_sound_count)

    # ------------------------------------------------------------------
    # Cholinergic Presynaptic Gating (Hasselmo 1999 & Hickok-Poeppel 2007)
    # ------------------------------------------------------------------

    def _direct_tracts(self) -> List[str]:
        return [f"{pre}->LANG_NOUN" for path in self._direct.values() for pre in path]

    def _encoding_tx_gains(self, active_modalities: Sequence[str]) -> Dict[str, float]:
        """High-ACh encoding state: suppresses top-down reverberation while STDP writes cleanly."""
        gains: Dict[str, float] = {}
        for gname in self.net.group_order:
            if gname in self._direct_tracts():
                gains[gname] = 0.0
                continue
            if "inh" in gname or "_in->" in gname:
                continue
            if gname in ("V_IT->MAC_HUB", "S1_TOUCH->MAC_HUB", "GC_TASTE->MAC_HUB", "A1_SOUND->MAC_HUB"):
                gains[gname] = 1.0
            elif gname == "MAC_HUB->MAC_HUB":
                gains[gname] = 0.05
            else:
                gains[gname] = 0.02
        return gains

    def _retrieval_tx_gains(self, input_modalities: Sequence[str], words: Optional[Sequence[str]] = None) -> Dict[str, float]:
        """
        Dual-Stream + Predictive-Coding Retrieval State (Hickok & Poeppel 2007; Rao & Ballard 1999):
          - Never gates external sensory/word inputs (*_in->*).
          - Sensory-only perception: Wernicke top-down projections (LANG_*->*) are gated off
            so produced adjectives like 'edible' don't hallucinate unrelated foods back into MAC.
          - Spoken-word comprehension: Wernicke top-down projections open at full gain (1.0)
            to ignite MAC_HUB & all 4 sensory cortices for vivid cross-modal mental imagery.
          - Predictive-coding precision weighting: top-down cross-modal feedback into a primary
            sensory cortex is attenuated (0.15) when that sense is already driven bottom-up,
            and stays fully open (1.0) for unstimulated senses to generate crisp mental imagery.
        """
        gains: Dict[str, float] = {}
        mods = set(input_modalities)
        has_lang = "language" in mods
        has_sensory = any(m != "language" for m in mods)
        has_spoken_noun = bool(words and any(w.strip().lower() in self.noun_word_to_slot for w in words))

        pop_to_mod = {
            "V_IT": "vision",
            "S1_TOUCH": "touch",
            "GC_TASTE": "taste",
            "A1_SOUND": "sound",
        }

        for gname in self.net.group_order:
            if "_in->" in gname or "inh" in gname:
                continue
            pre_pop, post_pop = gname.split("->", 1)

            if gname.startswith(("LANG_NOUN->", "LANG_ATTR->")):
                if not has_lang:
                    gains[gname] = 0.0
                elif has_sensory:
                    gains[gname] = 0.45
                else:
                    gains[gname] = 1.0
            elif has_lang and not has_sensory and gname.endswith(("->LANG_NOUN", "->LANG_ATTR")):
                if gname == "MAC_HUB->LANG_ATTR":
                    gains[gname] = 1.0
                elif pre_pop in pop_to_mod and post_pop == "LANG_ATTR":
                    gains[gname] = 0.28
                elif gname == "MAC_HUB->LANG_NOUN" and not has_spoken_noun:
                    gains[gname] = 1.0
                else:
                    gains[gname] = 0.0
            elif has_lang and not has_sensory:
                if pre_pop in pop_to_mod and post_pop in pop_to_mod and pre_pop != post_pop:
                    gains[gname] = 0.16
                elif pre_pop in pop_to_mod and post_pop == "MAC_HUB":
                    gains[gname] = 0.40
                elif gname == "MAC_HUB->MAC_HUB":
                    gains[gname] = 0.40
            elif post_pop in pop_to_mod and pop_to_mod[post_pop] in mods:
                # Bottom-up primary sensory evidence dominates over top-down cross-modal feedback
                gains[gname] = 0.12
            elif pre_pop in pop_to_mod and pop_to_mod[pre_pop] not in mods and has_sensory:
                if post_pop == "MAC_HUB":
                    # Suppress echo loop from top-down imagined sensory cortices back into MAC_HUB
                    gains[gname] = 0.10
                elif post_pop == "LANG_NOUN":
                    # Bottom-up active senses dominate lexical readout over imagined unstimulated cortices
                    gains[gname] = 0.60
        gains.update(dict.fromkeys(self._direct_tracts(), 0.0))
        if has_sensory and not has_lang:
            gains.update(self._naming_gains(mods))
        return gains

    def _naming_gains(self, active_modalities: Set[str]) -> Dict[str, float]:
        """
        Gains onto the word neurons when naming an object from the senses:
          - Senses that are only imagined do not vote. They echo what the active senses
            already said, and often echo it wrong.
          - Divisive normalisation: the active senses share a fixed amount of drive, so a
            word neuron hears them all out instead of firing on the first few spikes.
        """
        tracts = {
            "vision": "V_IT->LANG_NOUN",
            "touch": "S1_TOUCH->LANG_NOUN",
            "taste": "GC_TASTE->LANG_NOUN",
            "sound": "A1_SOUND->LANG_NOUN",
        }
        capacity = sum(abs(self.net.groups[g].target_weight_sum) for m, g in tracts.items() if m in active_modalities)
        sensed = self.NAMING_DRIVE / capacity
        gains = {g: (sensed if m in active_modalities else 0.0) for m, g in tracts.items()}
        gains["MAC_HUB->LANG_NOUN"] = self.NAMING_HUB_SHARE * sensed
        direct = [m for m in self._direct if m in active_modalities]
        if direct:
            # Each sense has one vote. With a direct path it is cast by the receptors, not by the cortex
            share = 1.0 / len(active_modalities)
            voice = 1.0 - share * len(direct)
            gains = {g: v * voice for g, v in gains.items()}
            for sense in direct:
                for pre in self._direct[sense]:
                    gains[f"{pre}->LANG_NOUN"] = share * self.EYE_TO_WORD_DRIVE
            if "vision" in direct:
                # What the eye has named brings the other senses to mind, as hearing the name would
                for sense, area in (("touch", "S1_TOUCH"), ("taste", "GC_TASTE"), ("sound", "A1_SOUND")):
                    if sense not in active_modalities:
                        gains[f"LANG_NOUN->{area}"] = self.NAMED_TO_SENSES
        return gains

    # ------------------------------------------------------------------
    # Waking Experience Step (Online Developmental Learning)
    # ------------------------------------------------------------------

    def experience(
        self,
        sample: SensorySample,
        *,
        stage_id: int,
        plastic_tracts: Optional[Dict[str, float]] = None,
        neuromod_gain: float = 1.0,
        active_modalities: Optional[Sequence[str]] = None,
        t_max: float = 70.0,
        record_episode: bool = True,
        apply_homeo: bool = True,
        backend: str = "cpp",
    ) -> SimulationResult:
        """Process one embodied multimodal experience with asynchronous STDP learning."""
        stage_spec = DEVELOPMENTAL_STAGES[stage_id - 1]
        mods = set(active_modalities if active_modalities is not None else stage_spec.active_modalities)
        tracts = dict(plastic_tracts if plastic_tracts is not None else stage_spec.plastic_tracts)
        if plastic_tracts is None and "vis_in->V_IT" in tracts:
            tracts["vis_in->V_IT"] *= min(1.0, self.SIGHT_PLASTICITY / self.NOVEL_NOUN_OFFSET)

        if "language" in mods and not all(self.in_cortex(w) for w in sample.words):
            tracts = {}

        img, *more = self.glimpses(sample.image, learning=True) if "vision" in mods else [None]
        tch = sample.touch if "touch" in mods else None
        tst = sample.taste if "taste" in mods else None
        snd = sample.sound if "sound" in mods else None
        wds = sample.words if "language" in mods else None

        # The cortex learns to paint the first glimpse, so that is all it gets; the words average them all
        ext_t, ext_n, ext_c, active_list = self.build_external_spikes(
            image=img, touch=tch, taste=tst, sound=snd, words=wds, n_volleys=2, use_jitter=True
        )

        # Gate inactive sensory cortices during early developmental stages (pre-myelination)
        prev_lesion = self.net.is_lesioned.copy()
        if "touch" not in mods:
            self.net.is_lesioned[self.net.populations["S1_TOUCH"].slice] = 1
        if "taste" not in mods:
            self.net.is_lesioned[self.net.populations["GC_TASTE"].slice] = 1
        if "sound" not in mods:
            self.net.is_lesioned[self.net.populations["A1_SOUND"].slice] = 1
        if "language" not in mods:
            self.net.is_lesioned[self.net.populations["LANG_NOUN"].slice] = 1
            self.net.is_lesioned[self.net.populations["LANG_ATTR"].slice] = 1
        if stage_id == 1 and len(mods) == 1 and "vision" in mods:
            self.net.is_lesioned[self.net.populations["MAC_HUB"].slice] = 1

        group_mod = {k: float(neuromod_gain) for k in tracts}
        tx_gains = self._encoding_tx_arr

        primary_homeo = {1: ("V_IT",), 2: ("S1_TOUCH",), 3: ("GC_TASTE",), 4: ("A1_SOUND",)}.get(stage_id, ())
        ltd_val = 0.42 if stage_id <= 2 else (0.30 if stage_id <= 4 else 0.24)

        try:
            res = self.net.run(
                ext_t, ext_n, ext_c,
                t_max=t_max,
                max_spikes=6000,
                reset_state=True,
                enable_learning=True,
                group_lr=tracts,
                group_mod=group_mod,
                group_tx_gain=tx_gains,
                a_plus=1.30,
                a_minus=0.40,
                ltd_inactive=ltd_val,
                backend=backend,
            )
            # Gentle post-gamma-cycle local Calcium Covariance LTD (Shouval, Bear & Cooper 2002):
            # Scoped ONLY to already-established language readout tracts during Stage 5 training
            # (never during MAC_HUB recruitment in Stage 2 or online few-shot neurogenesis!).
            if stage_id == 5 and neuromod_gain <= 1.05:
                cov_ltd_map: Dict[str, float] = {}
                for gname, glr in tracts.items():
                    if glr <= 0.0 or "_in->" in gname:
                        continue
                    if gname.endswith("->LANG_NOUN"):
                        cov_ltd_map[gname] = 0.09 * glr
                    elif gname.endswith("->LANG_ATTR"):
                        cov_ltd_map[gname] = 0.04 * glr
                if cov_ltd_map:
                    self.net.apply_calcium_covariance_ltd(cov_ltd_map)

            if apply_homeo:
                if primary_homeo:
                    self.net.apply_homeostasis(
                        list(tracts.keys()),
                        homeo_pops=primary_homeo,
                        theta_adapt_lr=0.036,
                        theta_min=0.80,
                        theta_max=1.85,
                    )
                else:
                    self.net.apply_homeostasis(list(tracts.keys()), homeo_pops=(), theta_adapt_lr=0.0)
                if stage_id == 2:
                    self.net.apply_homeostasis(
                        (),
                        homeo_pops=("MAC_HUB",),
                        theta_adapt_lr=0.032,
                        theta_min=0.92,
                        theta_max=1.38,
                    )
                elif stage_id == 3:
                    self.net.apply_homeostasis(
                        (),
                        homeo_pops=("MAC_HUB",),
                        theta_adapt_lr=0.004,
                        theta_min=0.92,
                        theta_max=1.40,
                    )
        finally:
            self.net.is_lesioned[:] = prev_lesion

        if wds:
            self._average_words(res, [img, *more])
        self._update_generative_fields(res, image=img, touch=tch, taste=tst, sound=snd, lr=0.16)

        self.current_stage = max(self.current_stage, stage_id)
        self.total_experiences += 1

        if record_episode and len(mods) >= 2:
            ep = {
                "concept": sample.concept,
                "image": img.copy() if img is not None else None,
                "touch": tch.copy() if tch is not None else None,
                "taste": tst.copy() if tst is not None else None,
                "sound": snd.copy() if snd is not None else None,
                "words": tuple(wds) if wds is not None else None,
            }
            existing = [i for i, e in enumerate(self.episodic_buffer) if e["concept"] == sample.concept]
            if len(existing) >= self.memories_per_word:
                # Forget the oldest memory of this object, so all of them stay recent
                self.episodic_buffer.pop(existing[0])
            self.episodic_buffer.append(ep)
            room = max(self.max_episodic_buffer, self.memories_per_word * len(self.noun_word_to_slot))
            if len(self.episodic_buffer) > room:
                self.episodic_buffer.pop(0)

        return res

    def _add_urge_to_speak(self, t: np.ndarray, n: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        A slowly growing push to all word neurons alike once the look is over (the urgency
        signal of Cisek et al. 2009). Until then they only gather evidence, so the word with
        the most evidence speaks first, not the one whose evidence happened to arrive first.
        """
        words = self.net.populations["LANG_NOUN"].slice
        known = words.start + np.flatnonzero([w is not None for w in self.noun_slot_to_word])
        steps = np.linspace(*self.URGE_MS, self.URGE_STEPS)
        within = np.arange(len(known)) * (steps[1] - steps[0]) / (len(known) + 1)
        times = np.concatenate([t, (steps[:, None] + within).ravel()])
        neurons = np.concatenate([n, np.tile(known, len(steps)).astype(n.dtype)])
        currents = np.concatenate([c, np.full(len(steps) * len(known), self.URGE / len(steps), dtype=c.dtype)])
        order = np.argsort(times, kind="stable")
        return times[order], neurons[order], currents[order]

    def _average_words(self, result: SimulationResult, looks: Sequence[Optional[np.ndarray]]) -> None:
        """
        Instar learning (Grossberg 1976): the receptors' synapses onto a word neuron that was
        heard drift towards what they report now, so each word comes to hold the average look,
        feel, taste and sound. Until a sense is met with a word, it is expected to be as usual
        (near the mean of all words), so that not knowing does not speak against the word.

        A lesson has two volleys of spikes and naming has three. The third tells how strongly
        each receptor of the eye responds, so for `looks` it is counted here as well.
        """
        net = self.net
        words = net.populations["LANG_NOUN"].slice
        heard = np.flatnonzero(result.spike_counts[words] > 0)
        for sense, (receptors, _) in self._direct.items():
            seen = result.spike_counts[net.populations[receptors].slice].astype(np.float32)
            if sense == "vision" and looks[0] is not None:
                seen = self._spikes_of(self._receptors(looks))
            size = float(np.linalg.norm(seen))
            times = self.times_averaged[sense]
            if size == 0.0:
                unmet, met = heard[times[heard] == 0], times > 0
                if len(unmet) and met.any():
                    pictures = self._pictures(sense)
                    pictures[:, unmet] = self.UNMET_SHARE * pictures[:, met].mean(axis=1, keepdims=True)
                continue
            if not len(heard):
                continue
            times[heard] += 1
            rate = np.maximum(1.0 / times[heard], self.EYE_TO_WORD_RATE).astype(np.float32)
            pictures = self._pictures(sense)
            surprise = seen[:, None] * (self.EYE_TO_WORD_NORM / size) - pictures[:, heard]
            if sense == "vision":
                for slot, off in zip(heard, surprise.T):
                    self._learn_spread(off, int(times[slot]) - 1)
            pictures[:, heard] += rate * surprise
            self._balance_inhibition(sense)

    def _learn_spread(self, off: np.ndarray, earlier: int) -> None:
        """
        Hebbian learning between receptors: those that stray together from what a word usually
        looks like come to be linked. `earlier` is how many looks that usual picture is based on.
        """
        if earlier > 0:
            off = off * (np.sqrt(earlier / (earlier + 1)) / self.EYE_TO_WORD_NORM)
            self.looks_compared += 1
            self.look_spread += (np.outer(off, off) - self.look_spread) / self.looks_compared

    def _pictures(self, sense: str) -> np.ndarray:
        """What each word usually looks, feels ... like, as a [receptor, word] table to read or change."""
        return self.looks_like if sense == "vision" else self._synapses(sense)

    def _synapses(self, sense: str) -> np.ndarray:
        """The synapses of a direct path as a [receptor, word] table; writing to it changes them."""
        sl = self.net.groups[f"{self._direct[sense][0]}->LANG_NOUN"].slice
        return self.net.syn_weight[sl].reshape(-1, self.N_NOUN_SLOTS)

    def developmental_prune(self, tracts: Sequence[str], prune_threshold: float = 0.36, passes: int = 3) -> int:
        """
        Biological infant synaptic pruning (Huttenlocher 1979):
        Eliminates un-potentiated neonatal exploratory synapses after a critical period
        closes so unused random seed connections never hijack single-modality recall.
        """
        pruned_count = 0
        for name in tracts:
            if name not in self.net.groups:
                continue
            sl = self.net.groups[name].slice
            w = self.net.syn_weight[sl]
            weak = (w > 0.001) & (w < prune_threshold)
            pruned_count += int(np.sum(weak))
        for _ in range(passes):
            self.net.apply_sleep_downscaling(
                tracts,
                downscale_factor=0.99,
                prune_threshold=prune_threshold,
            )
        return pruned_count

    # ------------------------------------------------------------------
    # Stage 6: Biological Sleep Replay & Synaptic Homeostasis (SHY)
    # ------------------------------------------------------------------

    def sleep_consolidate(
        self,
        n_replay_cycles: int = 2,
        *,
        downscale_factor: float = 0.98,
        prune_threshold: float = 0.03,
    ) -> Dict[str, Any]:
        """Run offline NREM hippocampal replay + Tononi-Cirelli synaptic downscaling (SHY)."""
        stage6 = DEVELOPMENTAL_STAGES[5]
        consolidate_groups = list(stage6.plastic_tracts.keys())

        # Words that have no links to the cortex have nothing to replay there
        episodes = [e for e in self.episodic_buffer if self.in_cortex(e["concept"])]
        if not episodes:
            self.net.apply_sleep_downscaling(consolidate_groups, downscale_factor=downscale_factor, prune_threshold=prune_threshold)
            self.sleep_cycles_completed += 1
            return {"replayed_episodes": 0, "sleep_cycles": self.sleep_cycles_completed}

        replayed = 0
        total_replay_spikes = 0
        # Sleep dwells on the newest memories of each object, however many are kept
        newest: Dict[str, List[int]] = {}
        for i, e in enumerate(episodes):
            newest.setdefault(e["concept"], []).append(i)
        indices = np.array(sorted(i for kept in newest.values() for i in kept[-self.REPLAYED_PER_WORD:]))
        tx_gains = self._encoding_tx_gains(())

        for _ in range(n_replay_cycles):
            self.rng.shuffle(indices)
            for idx in indices:
                ep = episodes[int(idx)]
                ext_t, ext_n, ext_c, _ = self.build_external_spikes(
                    image=ep["image"],
                    touch=ep["touch"],
                    taste=ep["taste"],
                    sound=ep["sound"],
                    words=ep["words"],
                    n_volleys=2,
                    use_jitter=True,
                )
                if len(ext_t) == 0:
                    continue
                res = self.net.run(
                    ext_t, ext_n, ext_c,
                    t_max=60.0,
                    max_spikes=6000,
                    reset_state=True,
                    enable_learning=True,
                    group_lr=stage6.plastic_tracts,
                    group_tx_gain=tx_gains,
                    a_plus=1.0,
                    a_minus=0.45,
                    ltd_inactive=0.18,
                )
                self.net.apply_homeostasis(consolidate_groups, homeo_pops=(), theta_adapt_lr=0.0)
                total_replay_spikes += res.total_spikes
                replayed += 1

            self.net.apply_sleep_downscaling(
                consolidate_groups,
                downscale_factor=downscale_factor,
                prune_threshold=prune_threshold,
            )

        self.balance_noun_inputs()
        self.sleep_cycles_completed += n_replay_cycles
        self.current_stage = max(self.current_stage, 6)
        return {
            "replayed_episodes": replayed,
            "total_replay_spikes": total_replay_spikes,
            "sleep_cycles": self.sleep_cycles_completed,
        }

    def balance_noun_inputs(self) -> None:
        """
        Homeostasis on total synaptic strength (sum of squares, as in Oja's rule): every
        noun ends up with equally strong input from each sense and from the hub. Without
        it, nouns tied to a few common features shout down nouns tied to many specific ones.
        """
        net = self.net
        senses = ("MAC_HUB", "V_IT", "S1_TOUCH", "GC_TASTE", "A1_SOUND")
        words = net.populations["LANG_NOUN"].slice
        averaged = {receptors: self.times_averaged[sense] for sense, (receptors, _) in self._direct.items()}
        for pre in senses + tuple(receptors for sense, (receptors, _) in self._direct.items() if sense != "vision"):
            sl = net.groups[f"{pre}->LANG_NOUN"].slice
            w, post = net.syn_weight[sl], net.syn_post[sl]
            strength = np.sqrt(np.bincount(post, w.astype(np.float64) ** 2, net.n_neurons))
            learned = strength > 0.05
            if pre in averaged:
                learned[words] &= averaged[pre] > 0
            if not learned.any():
                continue
            scale = np.ones(net.n_neurons)
            scale[learned] = strength[learned].mean() / strength[learned]
            net.syn_weight[sl] = np.clip(w * scale[post], net.syn_w_min[sl], net.syn_w_max[sl])
        for sense in self._direct:
            self._balance_inhibition(sense)

    def _balance_inhibition(self, sense: str) -> None:
        """
        Inhibition grows to match excitation (Vogels et al. 2011): what the receptors report for
        nearly every object is cancelled, so the words compete on what sets objects apart.
        """
        net = self.net
        pictures = self._pictures(sense)
        learned = self.times_averaged[sense] > 0
        if sense == "vision":
            if self.eye_is_tuned:
                self._tune_eye()
                return
            self._synapses(sense)[:] = pictures
        if learned.any():
            shared = self.EYE_INHIBITION * pictures[:, learned].mean(axis=1)
            net.syn_weight[net.groups[f"{self._direct[sense][1]}->LANG_NOUN"].slice] = np.repeat(-shared, self.N_NOUN_SLOTS)

    def _tune_eye(self) -> None:
        """
        Receptors that vary from look to look of the same thing inhibit one another in proportion
        (decorrelation by lateral inhibition, Foldiak 1990), so light, pose and what hides a part
        count for little and what stays the same counts for much. The outcome is computed here in
        one step and put into the words' synapses: every word neuron gathers the log-odds of its
        thing if looks vary normally around its picture (Fisher's linear discriminant).
        """
        known = np.flatnonzero(self.times_pictured > 0)
        pictures = self.looks_like[:, known].astype(np.float64) / self.EYE_TO_WORD_NORM
        usual = pictures.mean(axis=1, keepdims=True)
        apart = pictures - usual
        tuned = np.linalg.solve(self.look_spread + self.LEAST_SPREAD * np.eye(self.N_VIS_IN), apart)
        # What a word needs beyond the others before it is as likely, asked of all receptors alike
        needed = (tuned * (0.5 * apart + usual)).sum(axis=0)
        tuned -= needed / usual.sum()
        tuned *= self.TUNED_NORM / np.sqrt((tuned ** 2).sum(axis=0).mean())
        weights = np.zeros((self.N_VIS_IN, self.N_NOUN_SLOTS), dtype=np.float32)
        weights[:, known] = tuned
        self._synapses("vision")[:] = np.clip(weights, 0.0, 1.0)
        sl = self.net.groups[f"{self._direct['vision'][1]}->LANG_NOUN"].slice
        self.net.syn_weight[sl] = np.clip(weights, -1.0, 0.0).ravel()

    # ------------------------------------------------------------------
    # Online Few-Shot Adult Neurogenesis (Learn a Brand-New Concept Live!)
    # ------------------------------------------------------------------

    @property
    def _grows_beside_cortex(self) -> bool:
        """With direct paths from every sense, later words need no room in the cortex and the hub."""
        return self.eye_to_words and self.senses_to_words

    def grow_vocabulary(self, n: int = SPARE_WORDS) -> None:
        """
        Grow `n` more word neurons. Everything the brain has learned stays exactly as it was. They
        connect to the receptors only, or to everything in a brain without direct paths to the words.
        """
        self.N_NOUN_SLOTS += n
        if self._grows_beside_cortex:
            self.net.grow_populations(("noun_in", "LANG_NOUN"), n, [
                "noun_in->LANG_NOUN", "LANG_NOUN->LANG_noun_inh", "LANG_noun_inh->LANG_NOUN", *self._direct_tracts()])
            self._adopt(self.net)
        else:
            grown = self._build_connectome(self.seed)
            grown.inherit(self.net)
            self._adopt(grown)
        self.looks_like = np.pad(self.looks_like, ((0, 0), (0, n)))
        self.noun_slot_to_word += [None] * n
        self.times_averaged = {
            sense: np.r_[times, np.zeros(n, dtype=times.dtype)] for sense, times in self.times_averaged.items()
        }
        self.growths.append(n)
        # Room to remember meeting them, without pushing out older memories
        self.max_episodic_buffer = max(self.max_episodic_buffer, 8 * self.N_NOUN_SLOTS)
        for sense in self._direct:
            self._balance_inhibition(sense)

    def allocate_word_slot(self, word: str) -> int:
        """Find a free noun slot for a brand-new word, growing more when all are taken."""
        key = word.strip().lower()
        if key in self.noun_word_to_slot:
            return self.noun_word_to_slot[key]
        for slot in range(self.NOVEL_NOUN_OFFSET, self.N_NOUN_SLOTS):
            if self.noun_slot_to_word[slot] is None:
                self.noun_slot_to_word[slot] = key
                self.noun_word_to_slot[key] = slot
                return slot
        self.grow_vocabulary()
        return self.allocate_word_slot(key)

    def in_cortex(self, word: str) -> bool:
        """Whether the neuron of this word is connected to the cortex, or only to the receptors."""
        return not self._grows_beside_cortex or (
            self.noun_word_to_slot.get(word.strip().lower(), 0) < self.NOVEL_NOUN_OFFSET + self.SPARE_WORDS)

    def recruit_hub_neurons(self) -> np.ndarray:
        """Make the 3 least-committed (silent/reserve) MAC_HUB neurons easier to fire (norepinephrine novelty boost)."""
        mac_pop = self.net.populations["MAC_HUB"]
        mac_load = self.net.get_group_weights_matrix("LANG_NOUN->MAC_HUB").max(axis=0)
        reserve_local = np.argsort(mac_load)[:3]
        for loc in reserve_local:
            self.net.theta_base[mac_pop.start_idx + int(loc)] = 0.84
        return reserve_local

    def teach_concept(
        self,
        word: str,
        *,
        image: Optional[np.ndarray] = None,
        touch: Optional[np.ndarray] = None,
        taste: Optional[np.ndarray] = None,
        sound: Optional[np.ndarray] = None,
        attributes: Optional[Sequence[str]] = None,
        views: Optional[Sequence[SensorySample]] = None,
        n_exposures: int = 6,
        sleep_after: bool = True,
    ) -> Dict[str, Any]:
        """
        Teach the trained brain a brand-new concept in just a few live exposures via
        novelty-gated online STDP + adult hippocampal neurogenesis — without retraining!

        `views` are different looks at the object (other angles, light, grip). They are shown
        in turn instead of repeating one look, so pass at least `n_exposures` of them to never
        repeat. The object is then learned at everyday strength rather than with a novelty boost.
        """
        key = word.strip().lower()
        slot = self.allocate_word_slot(key)

        in_cortex = self.in_cortex(key)
        reserve_local = self.recruit_hub_neurons() if in_cortex else np.empty(0, dtype=int)

        if views:
            image, touch, taste, sound = views[0].image, views[0].touch, views[0].taste, views[0].sound
        valid_attrs = [a.strip().lower() for a in (attributes or []) if a.strip().lower() in self.attr_word_to_slot]
        sample = SensorySample(
            concept=key,
            image=image if image is not None else np.full((24, 24, 3), 0.08, dtype=np.float32),
            touch=touch if touch is not None else np.full(len(TOUCH_DIMS), 0.5, dtype=np.float32),
            taste=taste if taste is not None else np.full(len(TASTE_DIMS), 0.2, dtype=np.float32),
            sound=sound if sound is not None else np.full(len(SOUND_DIMS), 0.3, dtype=np.float32),
            words=tuple([key] + valid_attrs),
        )

        novel_tracts = {
            "V_IT->MAC_HUB": 0.14 if image is not None else 0.0,
            "S1_TOUCH->MAC_HUB": 0.14 if touch is not None else 0.0,
            "GC_TASTE->MAC_HUB": 0.14 if taste is not None else 0.0,
            "A1_SOUND->MAC_HUB": 0.14 if sound is not None else 0.0,
            "MAC_HUB->V_IT": 0.16 if image is not None else 0.0,
            "MAC_HUB->S1_TOUCH": 0.16 if touch is not None else 0.0,
            "MAC_HUB->GC_TASTE": 0.16 if taste is not None else 0.0,
            "MAC_HUB->A1_SOUND": 0.16 if sound is not None else 0.0,
            "MAC_HUB->LANG_NOUN": 0.24,
            "LANG_NOUN->MAC_HUB": 0.28,
            "V_IT->LANG_NOUN": 0.14 if image is not None else 0.0,
            "LANG_NOUN->V_IT": 0.18 if image is not None else 0.0,
            "S1_TOUCH->LANG_NOUN": 0.14 if touch is not None else 0.0,
            "LANG_NOUN->S1_TOUCH": 0.18 if touch is not None else 0.0,
            "GC_TASTE->LANG_NOUN": 0.14 if taste is not None else 0.0,
            "LANG_NOUN->GC_TASTE": 0.18 if taste is not None else 0.0,
            "A1_SOUND->LANG_NOUN": 0.14 if sound is not None else 0.0,
            "LANG_NOUN->A1_SOUND": 0.18 if sound is not None else 0.0,
        }
        novel_tracts = {k: v for k, v in novel_tracts.items() if v > 0.0}

        active_mods = ["language"]
        if image is not None:
            active_mods.append("vision")
        if touch is not None:
            active_mods.append("touch")
        if taste is not None:
            active_mods.append("taste")
        if sound is not None:
            active_mods.append("sound")

        total_spikes = 0
        looks = [replace(v, concept=key, words=sample.words) for v in views] if views else [sample]
        for i in range(n_exposures):
            res = self.experience(
                looks[i % len(looks)],
                stage_id=5,
                plastic_tracts=novel_tracts,
                neuromod_gain=1.0 if views else 1.35,
                active_modalities=active_mods,
                record_episode=True,
                apply_homeo=True,
            )
            total_spikes += res.total_spikes

        if self.BALANCE_ON_TEACH:
            self.balance_noun_inputs()
        sleep_info = None
        if sleep_after and in_cortex:
            sleep_info = self.sleep_consolidate(n_replay_cycles=1, downscale_factor=0.992, prune_threshold=0.02)

        return {
            "word": key,
            "slot": slot,
            "exposures": n_exposures,
            "total_spikes": total_spikes,
            "recruited_mac_neurons": [int(x) for x in reserve_local],
            "sleep_info": sleep_info,
        }

    # ------------------------------------------------------------------
    # Pure Inference & Top-Down Mental Imagery Decoding
    # ------------------------------------------------------------------

    def recall(self, word: str) -> Dict[str, np.ndarray]:
        """
        What a thing usually feels, tastes and sounds like, read back from the synapses that
        connect the receptors with its word, and what it looked like the last few times. Empty
        for a brain without `senses_to_words`; senses never met with this word are left out.
        """
        if not self.senses_to_words:
            return {}
        slot, out = self.noun_word_to_slot[word], {}
        for sense, encoder in (("touch", self.touch_encoder), ("taste", self.taste_encoder), ("sound", self.sound_encoder)):
            if self.times_averaged[sense][slot]:
                out[sense] = encoder.decode(self._pictures(sense)[:, slot])
        looks = [e["image"] for e in self.episodic_buffer if e["concept"] == word and e["image"] is not None]
        if looks:
            out["image"] = np.mean(looks, axis=0, dtype=np.float32)
        return out

    def perceive(
        self,
        *,
        image: Optional[np.ndarray] = None,
        touch: Optional[np.ndarray] = None,
        taste: Optional[np.ndarray] = None,
        sound: Optional[np.ndarray] = None,
        words: Optional[Sequence[str]] = None,
        t_max: float = 92.0,
        use_jitter: bool = False,
        backend: str = "cpp",
    ) -> BrainPerception:
        """
        Run strictly asynchronous one-neuron-at-a-time inference (no learning) on ANY
        subset of sensory modalities or words, and decode all emergent cross-modal
        mental imagery and spoken lexical predictions.
        """
        more: List[np.ndarray] = []
        if image is not None:
            image, *more = self.glimpses(image)
        ext_t, ext_n, ext_c, active_mods = self.build_external_spikes(
            image=image, glimpses=more, touch=touch, taste=taste, sound=sound, words=words,
            n_volleys=3, use_jitter=use_jitter,
        )
        if "language" not in active_mods and any(m in self._direct for m in active_mods):
            ext_t, ext_n, ext_c = self._add_urge_to_speak(ext_t, ext_n, ext_c)

        # Respect developmental maturation stage
        prev_lesion = self.net.is_lesioned.copy()
        if self.current_stage == 1:
            for p in ("S1_TOUCH", "GC_TASTE", "A1_SOUND", "MAC_HUB", "LANG_NOUN", "LANG_ATTR"):
                self.net.is_lesioned[self.net.populations[p].slice] = 1
        elif self.current_stage == 2:
            for p in ("GC_TASTE", "A1_SOUND", "LANG_NOUN", "LANG_ATTR"):
                self.net.is_lesioned[self.net.populations[p].slice] = 1
        elif self.current_stage == 3:
            for p in ("A1_SOUND", "LANG_NOUN", "LANG_ATTR"):
                self.net.is_lesioned[self.net.populations[p].slice] = 1
        elif self.current_stage == 4:
            for p in ("LANG_NOUN", "LANG_ATTR"):
                self.net.is_lesioned[self.net.populations[p].slice] = 1

        tx_gains = self._retrieval_tx_gains(active_mods, words=words)

        try:
            sim = self.net.run(
                ext_t, ext_n, ext_c,
                t_max=t_max,
                max_spikes=7000,
                reset_state=True,
                enable_learning=False,
                group_tx_gain=tx_gains,
                backend=backend,
            )
        finally:
            self.net.is_lesioned[:] = prev_lesion

        cortical_pops = ("V_IT", "S1_TOUCH", "GC_TASTE", "A1_SOUND", "MAC_HUB", "LANG_NOUN", "LANG_ATTR")
        activities = {p: self.net.get_population_activity(sim, p, latency_weight=0.40) for p in cortical_pops}

        def decode_bank(act: np.ndarray, bank: np.ndarray, counts: np.ndarray) -> Optional[np.ndarray]:
            valid = (act > 0.0) & (counts > 0.0)
            if not np.any(valid):
                return None
            weights = np.power(act[valid], 1.45)
            weights = weights / (weights.sum() + 1e-8)
            if bank.ndim == 4:
                return np.clip(np.tensordot(weights, bank[valid], axes=(0, 0)), 0.0, 1.0).astype(np.float32)
            return np.clip(weights @ bank[valid], 0.0, 1.0).astype(np.float32)

        imagined_image = decode_bank(activities["V_IT"], self.gen_vis, self.gen_vis_count)
        imagined_touch = decode_bank(activities["S1_TOUCH"], self.gen_touch, self.gen_touch_count)
        imagined_taste = decode_bank(activities["GC_TASTE"], self.gen_taste, self.gen_taste_count)
        imagined_sound = decode_bank(activities["A1_SOUND"], self.gen_sound, self.gen_sound_count)

        # Decode spoken lexical output from LANG_NOUN & LANG_ATTR
        noun_act = activities["LANG_NOUN"]
        noun_scores: List[Tuple[str, float]] = []
        for s, w in enumerate(self.noun_slot_to_word):
            if w is not None and noun_act[s] > 0.0:
                noun_scores.append((w, float(noun_act[s])))
        noun_scores.sort(key=lambda x: x[1], reverse=True)
        if noun_scores:
            tot_n = sum(v for _, v in noun_scores) + 1e-8
            noun_scores = [(w, float(v / tot_n)) for w, v in noun_scores[:6]]

        # What the senses do not tell now is recalled with the word that was heard or came to mind
        nouns_heard = [w for w in map(str.lower, map(str.strip, words or ())) if w in self.noun_word_to_slot]
        in_mind = nouns_heard if words else [w for w, _ in noun_scores[:1]]
        recalled = self.recall(in_mind[0]) if len(in_mind) == 1 else {}
        if image is None:
            imagined_image = recalled.get("image", imagined_image)
        if touch is None:
            imagined_touch = recalled.get("touch", imagined_touch)
        if taste is None:
            imagined_taste = recalled.get("taste", imagined_taste)
        if sound is None:
            imagined_sound = recalled.get("sound", imagined_sound)

        attr_act = activities["LANG_ATTR"]
        attr_scores: List[Tuple[str, float]] = []
        for s, w in enumerate(self.attr_slot_to_word):
            if attr_act[s] > 0.0:
                attr_scores.append((w, float(attr_act[s])))
        attr_scores.sort(key=lambda x: x[1], reverse=True)
        if attr_scores:
            max_a = attr_scores[0][1] + 1e-8
            attr_scores = [(w, float(v / max_a)) for w, v in attr_scores[:10]]

        # Region-level physiological telemetry
        all_monitored = ("vis_in", "touch_in", "taste_in", "sound_in", "noun_in", "attr_in") + cortical_pops
        region_spike_counts: Dict[str, int] = {}
        region_first_spike: Dict[str, Optional[float]] = {}
        region_active_frac: Dict[str, float] = {}
        for p in all_monitored:
            pop = self.net.populations[p]
            sc = sim.spike_counts[pop.slice]
            ft = sim.first_spike_times[pop.slice]
            region_spike_counts[p] = int(sc.sum())
            fired_ft = ft[ft >= 0.0]
            region_first_spike[p] = float(fired_ft.min()) if len(fired_ft) > 0 else None
            region_active_frac[p] = float(np.count_nonzero(sc) / max(1, pop.size))

        return BrainPerception(
            sim=sim,
            stage_id=self.current_stage,
            input_modalities=active_mods,
            imagined_image=imagined_image,
            imagined_touch=imagined_touch,
            imagined_taste=imagined_taste,
            imagined_sound=imagined_sound,
            predicted_nouns=noun_scores,
            predicted_attributes=attr_scores,
            region_spike_counts=region_spike_counts,
            region_first_spike_ms=region_first_spike,
            region_active_fractions=region_active_frac,
            activities=activities,
        )

    # ------------------------------------------------------------------
    # Serialization (Checkpoints)
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "seed": self.seed,
            "rng_state": self.rng.bit_generator.state,
            "size": self.size,
            "eye_to_words": self.eye_to_words,
            "senses_to_words": self.senses_to_words,
            "seeks_objects": self.seeks_objects,
            "born_with": self.NOVEL_NOUN_OFFSET,
            "current_stage": self.current_stage,
            "total_experiences": self.total_experiences,
            "sleep_cycles_completed": self.sleep_cycles_completed,
            "noun_slot_to_word": self.noun_slot_to_word,
            "growths": self.growths,
            "attr_slot_to_word": self.attr_slot_to_word,
            "stage_history": self.stage_history,
            "memories": [
                {"concept": e["concept"], "words": e["words"], "senses": [k for k in _MEMORY_SENSES if e[k] is not None]}
                for e in self.episodic_buffer
            ],
        }
        memories = {
            f"memory_{k}": np.stack(lived) for k in _MEMORY_SENSES
            if (lived := [e[k] for e in self.episodic_buffer if e[k] is not None])
        }
        np.savez_compressed(
            p,
            syn_weight=self.net.syn_weight,
            syn_delay=self.net.syn_delay,
            theta_base=self.net.theta_base,
            gen_vis=self.gen_vis,
            gen_vis_count=self.gen_vis_count,
            gen_touch=self.gen_touch,
            gen_touch_count=self.gen_touch_count,
            gen_taste=self.gen_taste,
            gen_taste_count=self.gen_taste_count,
            gen_sound=self.gen_sound,
            gen_sound_count=self.gen_sound_count,
            **{f"times_averaged_{sense}": times for sense, times in self.times_averaged.items()},
            object_cues=self.object_cues,
            looks_like=self.looks_like,
            look_spread=self.look_spread,
            looks_compared=self.looks_compared,
            **memories,
            meta_json=np.array(json.dumps(meta)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "NeuroGenesisBrain":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        n_words = len(meta["noun_slot_to_word"])
        born_with = int(meta.get("born_with", n_words - cls.SPARE_WORDS))
        brain = cls(
            seed=int(meta["seed"]),
            size=int(meta.get("size", 1)),
            nouns=meta["noun_slot_to_word"][:born_with],
            eye_to_words=bool(meta.get("eye_to_words", False)),
            senses_to_words=bool(meta.get("senses_to_words", False)),
            seeks_objects=bool(meta.get("seeks_objects", False)),
        )
        for n in meta.get("growths", []):
            brain.grow_vocabulary(int(n))
        brain.net.syn_weight[:] = data["syn_weight"]
        brain.net.syn_delay[:] = data["syn_delay"]
        brain.net.theta_base[:] = data["theta_base"]
        brain.gen_vis[:] = data["gen_vis"]
        brain.gen_vis_count[:] = data["gen_vis_count"]
        brain.gen_touch[:] = data["gen_touch"]
        brain.gen_touch_count[:] = data["gen_touch_count"]
        brain.gen_taste[:] = data["gen_taste"]
        brain.gen_taste_count[:] = data["gen_taste_count"]
        brain.gen_sound[:] = data["gen_sound"]
        brain.gen_sound_count[:] = data["gen_sound_count"]
        if "times_pictured" in data:  # as it was called when only sight had a direct path
            brain.times_averaged["vision"][:] = data["times_pictured"]
        for sense, times in brain.times_averaged.items():
            if f"times_averaged_{sense}" in data:
                times[:] = data[f"times_averaged_{sense}"]
        if "object_cues" in data:
            brain.object_cues[:] = data["object_cues"]
        if "looks_like" in data:
            brain.looks_like[:] = data["looks_like"]
            brain.look_spread[:] = data["look_spread"]
            brain.looks_compared = int(data["looks_compared"])
        elif brain.eye_to_words:  # the pictures used to be the synapses themselves
            brain.looks_like[:] = brain._synapses("vision")
        brain.current_stage = int(meta["current_stage"])
        brain.total_experiences = int(meta["total_experiences"])
        brain.sleep_cycles_completed = int(meta["sleep_cycles_completed"])
        brain.stage_history = list(meta.get("stage_history", []))
        brain.noun_slot_to_word = list(meta["noun_slot_to_word"])
        brain.noun_word_to_slot = {w: i for i, w in enumerate(brain.noun_slot_to_word) if w is not None}
        brain.attr_slot_to_word = list(meta["attr_slot_to_word"])
        brain.attr_word_to_slot = {w: i for i, w in enumerate(brain.attr_slot_to_word)}
        # Checkpoints saved before memories were kept load without any
        lived = {k: iter(data[f"memory_{k}"]) for k in _MEMORY_SENSES if f"memory_{k}" in data}
        for m in meta.get("memories", []):
            brain.episodic_buffer.append({
                "concept": m["concept"], "words": None if m["words"] is None else tuple(m["words"]),
                **{k: next(lived[k]).copy() if k in m["senses"] else None for k in _MEMORY_SENSES},
            })
        brain.max_episodic_buffer = max(brain.max_episodic_buffer, len(brain.episodic_buffer))
        # Resume sensory jitter and replay order. Older checkpoints only have a seed.
        if "rng_state" in meta:
            brain.rng.bit_generator.state = meta["rng_state"]
        return brain

    def summary(self) -> Dict[str, Any]:
        return {
            "n_neurons": self.net.n_neurons,
            "n_excitatory": int(np.sum(self.net.is_inhibitory == 0)),
            "n_inhibitory": int(np.sum(self.net.is_inhibitory == 1)),
            "n_synapses": self.net.n_synapses,
            "n_tracts": self.net.n_groups,
            "dales_law_verified": self.net.verify_dales_law(),
            "current_stage": self.current_stage,
            "total_experiences": self.total_experiences,
            "sleep_cycles_completed": self.sleep_cycles_completed,
            "vocabulary_size": len(self.noun_word_to_slot) + len(self.attr_word_to_slot),
            "known_nouns": [w for w in self.noun_slot_to_word if w is not None],
            "known_attributes": list(self.attr_slot_to_word),
            "free_neurogenesis_slots": sum(
                1 for s in range(self.NOVEL_NOUN_OFFSET, self.N_NOUN_SLOTS) if self.noun_slot_to_word[s] is None
            ),
        }
