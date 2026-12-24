"""
Developmental Training Curriculum & Scientific Ablation Protocols for NeuroGenesis.

Trains the 6-region event-driven spiking brain through human-inspired developmental stages
(Sight -> Touch -> Taste/Smell -> Sound -> Language -> Sleep Replay Consolidation),
saving a complete checkpoint at every developmental age so users can inspect or run
inference at any stage of brain maturation.

Also provides matched-budget baseline training protocols (Word-First and Simultaneous Flat
Multimodal SNN) for rigorous scientific ablation benchmarking.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.brain.connectome import DEVELOPMENTAL_STAGES, NeuroGenesisBrain
from neurogenesis.world.sensory_world import CORE_CONCEPTS, EmbodiedWorld


DEFAULT_STAGE_EPOCHS: Dict[int, int] = {
    1: 12,  # Sight Awakening
    2: 14,  # Touch & Visuo-Tactile Binding
    3: 10,  # Taste, Smell & Oral Grounding
    4: 10,  # Auditory & Acoustic Grounding
    5: 14,  # Dual-Stream Language Grounding
}


def _cosine(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return float("nan")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return float("nan")
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def probe_stage_snapshot(brain: NeuroGenesisBrain, world: EmbodiedWorld) -> Dict[str, Any]:
    """Quick cognitive + physiological snapshot evaluated at the end of a developmental stage."""
    concepts = world.core_concepts
    ap = world.canonical("apple" if "apple" in concepts else concepts[0])
    p_ap = brain.perceive(image=ap.image)

    all_top1, vis_top1, vis_top3, tt_top1 = 0, 0, 0, 0
    v2t, v2g, v2a = [], [], []
    w2v, w2t, w2g, w2a = [], [], [], []
    strict_seq_ok = True
    mean_active_fracs = []
    mean_sops = []

    for c in concepts:
        s = world.canonical(c)
        p_all = brain.perceive(image=s.image, touch=s.touch, taste=s.taste, sound=s.sound)
        p_vis = brain.perceive(image=s.image)
        if not p_all.sim.is_strictly_sequential() or not p_vis.sim.is_strictly_sequential():
            strict_seq_ok = False
        mean_active_fracs.append(p_vis.sim.active_neuron_fraction)
        mean_sops.append(p_vis.sim.synaptic_ops)

        if p_all.predicted_nouns and p_all.predicted_nouns[0][0] == c:
            all_top1 += 1
        if p_vis.predicted_nouns and p_vis.predicted_nouns[0][0] == c:
            vis_top1 += 1
        if any(w == c for w, _ in p_vis.predicted_nouns[:3]):
            vis_top3 += 1

        if p_vis.imagined_touch is not None:
            v2t.append(_cosine(p_vis.imagined_touch, s.touch))
        if p_vis.imagined_taste is not None:
            v2g.append(_cosine(p_vis.imagined_taste, s.taste))
        if p_vis.imagined_sound is not None:
            v2a.append(_cosine(p_vis.imagined_sound, s.sound))

        if brain.current_stage >= 5:
            p_tt = brain.perceive(touch=s.touch, taste=s.taste)
            if p_tt.predicted_nouns and p_tt.predicted_nouns[0][0] == c:
                tt_top1 += 1
            p_w = brain.perceive(words=[c])
            if p_w.imagined_image is not None:
                w2v.append(_cosine(p_w.imagined_image, brain.look(s.image)))
            if p_w.imagined_touch is not None:
                w2t.append(_cosine(p_w.imagined_touch, s.touch))
            if p_w.imagined_taste is not None:
                w2g.append(_cosine(p_w.imagined_taste, s.taste))
            if p_w.imagined_sound is not None:
                w2a.append(_cosine(p_w.imagined_sound, s.sound))

    def safe_mean(vals: List[float]) -> Optional[float]:
        arr = [x for x in vals if not np.isnan(x)]
        return round(float(np.mean(arr)), 4) if arr else None

    return {
        "stage_id": brain.current_stage,
        "strictly_sequential": strict_seq_ok,
        "mean_active_fraction": round(float(np.mean(mean_active_fracs)), 4),
        "mean_synaptic_ops": int(round(float(np.mean(mean_sops)))),
        "apple_vision_cascade": {
            k: p_ap.region_spike_counts[k]
            for k in ("V_IT", "S1_TOUCH", "GC_TASTE", "A1_SOUND", "MAC_HUB", "LANG_NOUN", "LANG_ATTR")
        },
        "apple_predicted_nouns": [(w, round(sc, 3)) for w, sc in p_ap.predicted_nouns[:3]],
        "four_sense_naming_acc": round(all_top1 / len(concepts), 4),
        "vision_naming_top1": round(vis_top1 / len(concepts), 4),
        "vision_naming_top3": round(vis_top3 / len(concepts), 4),
        "touch_taste_naming_acc": round(tt_top1 / len(concepts), 4) if brain.current_stage >= 5 else 0.0,
        "vision_to_touch_cos": safe_mean(v2t),
        "vision_to_touch_coverage": len(v2t) / len(concepts),
        "vision_to_taste_cos": safe_mean(v2g),
        "vision_to_taste_coverage": len(v2g) / len(concepts),
        "vision_to_sound_cos": safe_mean(v2a),
        "vision_to_sound_coverage": len(v2a) / len(concepts),
        "word_to_vision_cos": safe_mean(w2v),
        "word_to_touch_cos": safe_mean(w2t),
        "word_to_taste_cos": safe_mean(w2g),
        "word_to_sound_cos": safe_mean(w2a),
    }


def train_developmental_curriculum(
    brain: Optional[NeuroGenesisBrain] = None,
    world: Optional[EmbodiedWorld] = None,
    *,
    seed: int = 42,
    epochs_per_stage: Optional[Dict[int, int]] = None,
    sleep_cycles: int = 2,
    variation: float = 0.85,
    sensory_noise: float = 0.035,
    checkpoint_dir: Optional[str | Path] = None,
    verbose: bool = True,
    progress_callback: Optional[Callable[[int, str, Dict[str, Any]], None]] = None,
) -> Tuple[NeuroGenesisBrain, Dict[str, Any]]:
    """
    Execute the complete 6-stage human developmental curriculum and optionally save
    a checkpoint after every developmental stage (stage_1.npz .. stage_6.npz + latest.npz).
    """
    world = world if world is not None else EmbodiedWorld(seed=seed)
    brain = brain if brain is not None else NeuroGenesisBrain(seed=seed, nouns=world.core_concepts)
    ep_cfg = dict(DEFAULT_STAGE_EPOCHS)
    if epochs_per_stage:
        ep_cfg.update(epochs_per_stage)

    concepts = world.core_concepts

    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)

    t_total = time.perf_counter()
    history: List[Dict[str, Any]] = []

    for sid in (1, 2, 3, 4, 5):
        stage_spec = DEVELOPMENTAL_STAGES[sid - 1]
        n_ep = int(ep_cfg[sid])
        t_st = time.perf_counter()
        trial_spikes: List[int] = []
        trial_sops: List[int] = []
        seq_ok = True

        for _ in range(n_ep):
            order = list(concepts)
            brain.rng.shuffle(order)
            for concept in order:
                sample = world.sample(concept, variation=variation, sensory_noise=sensory_noise)
                res = brain.experience(sample, stage_id=sid)
                trial_spikes.append(res.total_spikes)
                trial_sops.append(res.synaptic_ops)
                if not res.is_strictly_sequential():
                    seq_ok = False

        elapsed = time.perf_counter() - t_st
        snap = probe_stage_snapshot(brain, world)
        record = {
            "stage_id": sid,
            "name": stage_spec.name,
            "age_label": stage_spec.age_label,
            "description": stage_spec.description,
            "active_modalities": list(stage_spec.active_modalities),
            "epochs": n_ep,
            "experiences": n_ep * len(concepts),
            "elapsed_sec": round(elapsed, 2),
            "mean_trial_spikes": round(float(np.mean(trial_spikes)), 1),
            "mean_trial_sops": int(round(float(np.mean(trial_sops)))),
            "training_strictly_sequential": seq_ok,
            "snapshot": snap,
        }
        history.append(record)
        brain.stage_history = list(history)

        if ckpt_root is not None:
            brain.save(ckpt_root / f"stage_{sid}.npz")

        if verbose:
            print(
                f"[Stage {sid}: {stage_spec.name}] {elapsed:.2f}s | "
                f"mean_spikes={record['mean_trial_spikes']} | "
                f"4S->Word={100*snap['four_sense_naming_acc']:.1f}% | "
                f"Vis->Word={100*snap['vision_naming_top1']:.1f}% | "
                f"apple={snap['apple_vision_cascade']}"
            )
        if progress_callback is not None:
            progress_callback(sid, stage_spec.name, record)

    # Stage 6: Sleep Replay & Synaptic Homeostasis Consolidation (SHY)
    t_slp = time.perf_counter()
    stage6_spec = DEVELOPMENTAL_STAGES[5]
    sleep_stats = brain.sleep_consolidate(n_replay_cycles=sleep_cycles)
    slp_elapsed = time.perf_counter() - t_slp
    snap6 = probe_stage_snapshot(brain, world)
    record6 = {
        "stage_id": 6,
        "name": stage6_spec.name,
        "age_label": stage6_spec.age_label,
        "description": stage6_spec.description,
        "active_modalities": [],
        "epochs": sleep_cycles,
        "experiences": int(sleep_stats.get("replayed_episodes", 0)),
        "elapsed_sec": round(slp_elapsed, 2),
        "sleep_stats": sleep_stats,
        "snapshot": snap6,
    }
    history.append(record6)
    brain.stage_history = list(history)

    if ckpt_root is not None:
        brain.save(ckpt_root / "stage_6.npz")
        brain.save(ckpt_root / "latest.npz")
        summary_payload = {
            "seed": seed,
            "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
            "brain_summary": brain.summary(),
            "stages": history,
        }
        (ckpt_root / "training_history.json").write_text(json.dumps(summary_payload, indent=2))
    else:
        summary_payload = {
            "seed": seed,
            "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
            "brain_summary": brain.summary(),
            "stages": history,
        }

    if verbose:
        print(
            f"[Stage 6: {stage6_spec.name}] {slp_elapsed:.2f}s | "
            f"replayed={sleep_stats['replayed_episodes']} | "
            f"4S->Word={100*snap6['four_sense_naming_acc']:.1f}% | "
            f"Vis->Word={100*snap6['vision_naming_top1']:.1f}% | "
            f"Word->Vis={snap6['word_to_vision_cos']} | Word->Touch={snap6['word_to_touch_cos']}"
        )
    if progress_callback is not None:
        progress_callback(6, stage6_spec.name, record6)

    return brain, summary_payload


def train_word_first_baseline(
    world: EmbodiedWorld,
    *,
    seed: int = 42,
    variation: float = 0.85,
    sensory_noise: float = 0.035,
) -> NeuroGenesisBrain:
    """
    Scientific Ablation 1 — Word-First (Language-Before-Senses) Baseline.

    Matched total experience budget (60 epochs across 24 concepts = 1,440 experiences),
    but trains spoken words FIRST alongside unorganized sensory cortices before visual,
    tactile, gustatory, and acoustic representations have matured. Demonstrates why
    human sensory-first developmental staging prevents ungrounded symbol interference.
    """
    brain = NeuroGenesisBrain(seed=seed)

    # All tracts open together during inverted word-first schedule
    word_first_tracts = {
        "vis_in->V_IT": 0.07,
        "touch_in->S1_TOUCH": 0.07,
        "taste_in->GC_TASTE": 0.07,
        "sound_in->A1_SOUND": 0.07,
        "V_IT->MAC_HUB": 0.12,
        "S1_TOUCH->MAC_HUB": 0.12,
        "GC_TASTE->MAC_HUB": 0.12,
        "A1_SOUND->MAC_HUB": 0.12,
        "MAC_HUB->V_IT": 0.12,
        "MAC_HUB->S1_TOUCH": 0.12,
        "MAC_HUB->GC_TASTE": 0.12,
        "MAC_HUB->A1_SOUND": 0.12,
        "MAC_HUB->LANG_NOUN": 0.22,
        "LANG_NOUN->MAC_HUB": 0.24,
        "V_IT->LANG_NOUN": 0.16,
        "S1_TOUCH->LANG_NOUN": 0.16,
        "GC_TASTE->LANG_NOUN": 0.16,
        "A1_SOUND->LANG_NOUN": 0.14,
        "LANG_NOUN->V_IT": 0.16,
        "LANG_NOUN->S1_TOUCH": 0.16,
        "LANG_NOUN->GC_TASTE": 0.16,
        "LANG_NOUN->A1_SOUND": 0.16,
        "MAC_HUB->LANG_ATTR": 0.16,
        "LANG_ATTR->MAC_HUB": 0.16,
        "V_IT->LANG_ATTR": 0.16,
        "LANG_ATTR->V_IT": 0.16,
        "S1_TOUCH->LANG_ATTR": 0.16,
        "LANG_ATTR->S1_TOUCH": 0.16,
        "GC_TASTE->LANG_ATTR": 0.16,
        "LANG_ATTR->GC_TASTE": 0.16,
        "A1_SOUND->LANG_ATTR": 0.16,
        "LANG_ATTR->A1_SOUND": 0.16,
    }

    # Phase A (24 epochs): Language-only exposure (words without physical sensory grounding!)
    lang_only_tracts = {k: v for k, v in word_first_tracts.items() if "LANG_" in k}
    for _ in range(24):
        order = list(CORE_CONCEPTS)
        brain.rng.shuffle(order)
        for c in order:
            s = world.sample(c, variation=variation, sensory_noise=sensory_noise)
            brain.experience(
                s,
                stage_id=5,
                plastic_tracts=lang_only_tracts,
                active_modalities=("language",),
                record_episode=False,
                apply_homeo=True,
            )

    # Phase B (36 epochs): Suddenly expose all 4 raw unorganized senses + words simultaneously
    for _ in range(36):
        order = list(CORE_CONCEPTS)
        brain.rng.shuffle(order)
        for c in order:
            s = world.sample(c, variation=variation, sensory_noise=sensory_noise)
            brain.experience(
                s,
                stage_id=5,
                plastic_tracts=word_first_tracts,
                active_modalities=("vision", "touch", "taste", "sound", "language"),
                record_episode=False,
                apply_homeo=True,
            )
    brain.current_stage = 5
    return brain


def train_simultaneous_baseline(
    world: EmbodiedWorld,
    *,
    seed: int = 42,
    total_epochs: int = 60,
    variation: float = 0.85,
    sensory_noise: float = 0.035,
) -> NeuroGenesisBrain:
    """
    Scientific Ablation 2 — Simultaneous Flat Multimodal SNN Baseline.

    Matched total experience budget (60 epochs = 1,440 experiences), with all 5 modalities
    and all cortico-cortical tracts thrown in simultaneously from trial 1 (no developmental
    critical periods, no staged sensory maturation, no sleep consolidation).
    """
    brain = NeuroGenesisBrain(seed=seed)
    all_tracts = {
        "vis_in->V_IT": 0.075,
        "touch_in->S1_TOUCH": 0.075,
        "taste_in->GC_TASTE": 0.075,
        "sound_in->A1_SOUND": 0.075,
        "V_IT->MAC_HUB": 0.11,
        "S1_TOUCH->MAC_HUB": 0.11,
        "GC_TASTE->MAC_HUB": 0.11,
        "A1_SOUND->MAC_HUB": 0.11,
        "MAC_HUB->V_IT": 0.11,
        "MAC_HUB->S1_TOUCH": 0.11,
        "MAC_HUB->GC_TASTE": 0.11,
        "MAC_HUB->A1_SOUND": 0.11,
        "MAC_HUB->MAC_HUB": 0.04,
        "V_IT->S1_TOUCH": 0.08,
        "S1_TOUCH->V_IT": 0.08,
        "V_IT->GC_TASTE": 0.08,
        "GC_TASTE->V_IT": 0.08,
        "MAC_HUB->LANG_NOUN": 0.16,
        "LANG_NOUN->MAC_HUB": 0.18,
        "V_IT->LANG_NOUN": 0.12,
        "S1_TOUCH->LANG_NOUN": 0.12,
        "GC_TASTE->LANG_NOUN": 0.12,
        "A1_SOUND->LANG_NOUN": 0.12,
        "LANG_NOUN->V_IT": 0.12,
        "LANG_NOUN->S1_TOUCH": 0.12,
        "LANG_NOUN->GC_TASTE": 0.12,
        "LANG_NOUN->A1_SOUND": 0.12,
        "MAC_HUB->LANG_ATTR": 0.14,
        "LANG_ATTR->MAC_HUB": 0.14,
        "V_IT->LANG_ATTR": 0.14,
        "LANG_ATTR->V_IT": 0.14,
        "S1_TOUCH->LANG_ATTR": 0.14,
        "LANG_ATTR->S1_TOUCH": 0.14,
        "GC_TASTE->LANG_ATTR": 0.14,
        "LANG_ATTR->GC_TASTE": 0.14,
        "A1_SOUND->LANG_ATTR": 0.14,
        "LANG_ATTR->A1_SOUND": 0.14,
    }

    for _ in range(total_epochs):
        order = list(CORE_CONCEPTS)
        brain.rng.shuffle(order)
        for c in order:
            s = world.sample(c, variation=variation, sensory_noise=sensory_noise)
            brain.experience(
                s,
                stage_id=5,
                plastic_tracts=all_tracts,
                active_modalities=("vision", "touch", "taste", "sound", "language"),
                record_episode=False,
                apply_homeo=True,
            )
    brain.current_stage = 5
    return brain
