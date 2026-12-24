"""
Human Developmental 8-Stage Pretraining Curriculum for NeuroGenesis-GPT.

Mirrors human cognitive maturation from raw sensory experience to grounded
contextual reasoning and continual lifelong learning (zero backpropagation):
  Stages 1-4: Sensory-First Awakening (Sight -> Touch -> Taste -> Sound)
  Stage 5:    Grounded Vocabulary & Dual-Stream Language (Nouns + Attributes)
  Stage 6:    Multi-Step Embodied Sequence, Coreference & Autoregressive STDP Pretraining
  Stage 7:    NREM Sleep Replay & Tononi-Cirelli Synaptic Consolidation (SHY)
  Stage 8:    Online Few-Shot Adult Neurogenesis (Unseen concepts -> Zero-Shot Reasoning!)
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.training.curriculum import (
    train_developmental_curriculum,
    train_word_first_baseline,
)
from neurogenesis.transformer.episodes import (
    _CONTRAST_SPECS,
    ReasoningEpisode,
    build_reasoning_datasets,
    concept_sensory_profile,
)
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, EmbodiedWorld


def build_pointing_lessons(
    train_episodes: Sequence[ReasoningEpisode], n: int, seed: int
) -> List[Tuple[str, Tuple[str, ...], int]]:
    """
    (word, scene, index of the object pointed at) lessons for learning what describing
    words mean. Scenes hold 2-4 objects, and only pairs that already occur in training.
    """
    pairs: Set[FrozenSet[str]] = {
        frozenset(p) for ep in train_episodes for p in itertools.combinations(ep.scene_entities, 2)
    }
    profiles = {c: concept_sensory_profile(CONCEPT_SPECS[c]) for c in CORE_CONCEPTS}
    rng = np.random.default_rng(seed + 31_000)
    lessons: List[Tuple[str, Tuple[str, ...], int]] = []
    while len(lessons) < n:
        size = int(rng.choice([2, 3, 4], p=[0.6, 0.25, 0.15]))
        scene = tuple(str(c) for c in rng.choice(CORE_CONCEPTS, size=size, replace=False))
        if any(frozenset(p) not in pairs for p in itertools.combinations(scene, 2)):
            continue
        if rng.random() < 0.15:
            slot = int(rng.integers(size))
            words = [w for i, w in enumerate(("first", "second", "third")) if i == slot]
            words += ["last"] if slot == size - 1 else []
            lessons.append((str(rng.choice(words)), scene, slot))
            continue
        word, attr, _, gap = _CONTRAST_SPECS[int(rng.integers(len(_CONTRAST_SPECS)))]
        values = np.array([profiles[c][attr] for c in scene])
        slot = int(values.argmax())
        if values[slot] >= 0.55 and values[slot] - np.delete(values, slot).max() >= gap:
            lessons.append((word, scene, slot))
    return lessons


def hear_episodes(
    model: SpikingCorticalTransformer, episodes: List[ReasoningEpisode], n_seq_epochs: int = 2
) -> Dict[str, int]:
    """Stage 6: listen to every episode, with faster plasticity on the first pass."""
    spikes = ties = 0
    for ep_i in range(n_seq_epochs):
        lr = 0.18 if ep_i == 0 else 0.10
        for episode in episodes:
            r = model.pretrain_episode(episode, lr=lr)
            spikes += int(r["total_spikes"])
            ties += int(r["simultaneous_count"])
    return {"total_spikes": spikes, "simultaneous_count": ties}


def pretrain_neurogenesis_gpt(
    checkpoint_dir: str | Path = "checkpoints",
    seed: int = 42,
    reuse_sensory_checkpoint: bool = True,
    n_seq_epochs: int = 2,
    size: int = 1,
    learned_attention: bool = False,
    n_pointing_lessons: int = 6000,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train NeuroGenesis-GPT through Human Developmental Stages 1 -> 7 and save
    checkpoints (`gpt_stage_6.npz`, `gpt_stage_7.npz`, `gpt_latest.npz`).

    `size` grows the sensory brain (see `NeuroGenesisBrain`). A reused sensory
    checkpoint must have been trained at the same size. With `learned_attention`, the
    brain first learns what describing words refer to from `n_pointing_lessons` scenes in
    which the meant object is pointed at, instead of having that wired in.
    """
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Stages 1-5/6: Sensory-First Foundation Brain (Sight -> Touch -> Taste -> Sound -> Words -> Sleep)
    stage6_sens = ckpt_dir / "stage_6.npz"
    if reuse_sensory_checkpoint and stage6_sens.exists():
        sensory_brain = NeuroGenesisBrain.load(stage6_sens)
        if sensory_brain.size != size:
            raise ValueError(
                f"{stage6_sens} has size {sensory_brain.size}, not {size}; use another "
                "checkpoint_dir or reuse_sensory_checkpoint=False"
            )
        if verbose:
            print(f"[NeuroGenesis-GPT] Loaded pre-trained Stage 1-6 Sensory-First Foundation Brain ({stage6_sens})")
    else:
        if verbose:
            print("[NeuroGenesis-GPT] Running full Stages 1-6 Sensory-First Developmental Curriculum...")
        sensory_brain, _ = train_developmental_curriculum(
            brain=NeuroGenesisBrain(seed=seed, size=size), checkpoint_dir=ckpt_dir, seed=seed, verbose=verbose
        )

    datasets = build_reasoning_datasets(seed=seed)
    train_eps = datasets["train"]

    model = SpikingCorticalTransformer(
        sensory_brain=sensory_brain,
        seed=seed,
        use_cpp=True,
        sensory_first_grounded=True,
        learned_attention=learned_attention,
    )

    # Stage 6: Multi-Step Sequence, Coreference & Autoregressive Local STDP Pretraining
    t_s6 = time.perf_counter()
    lesson_ties = 0
    if learned_attention:
        for word, scene, slot in build_pointing_lessons(train_eps, n_pointing_lessons, seed):
            lesson_ties += model.learn_word(word, scene, slot)
    heard = hear_episodes(model, train_eps, n_seq_epochs)
    total_pretrain_spikes = heard["total_spikes"]
    total_pretrain_ties = lesson_ties + heard["simultaneous_count"]
    model.stage = 6
    s6_time = time.perf_counter() - t_s6
    model.save_checkpoint(ckpt_dir / "gpt_stage_6.npz")

    # Stage 7: NREM Sleep Replay & Synaptic Homeostasis (SHY)
    t_s7 = time.perf_counter()
    sleep_stats = model.consolidate_sleep(train_eps, n_replay=36)
    s7_time = time.perf_counter() - t_s7
    model.save_checkpoint(ckpt_dir / "gpt_stage_7.npz")
    model.save_checkpoint(ckpt_dir / "gpt_latest.npz")

    elapsed = time.perf_counter() - t0
    summary = {
        "seed": seed,
        "total_neurons": model.total_neurons,
        "total_synapses": model.total_synapses,
        "sensory_brain_neurons": model.sensory_brain.net.n_neurons,
        "transformer_cortex_neurons": model.cortex.n_neurons,
        "train_episodes": len(train_eps),
        "seq_epochs": n_seq_epochs,
        "stage6_time_s": round(s6_time, 3),
        "stage7_sleep_time_s": round(s7_time, 3),
        "total_time_s": round(elapsed, 3),
        "pretrain_total_spikes": total_pretrain_spikes,
        "pretrain_simultaneous_ties": total_pretrain_ties,
        "sleep_stats": sleep_stats,
        "dales_law_valid": bool(model.cortex.verify_dales_law()),
        "checkpoint": str(ckpt_dir / "gpt_latest.npz"),
    }
    (ckpt_dir / "gpt_training_history.json").write_text(json.dumps(summary, indent=2))
    if verbose:
        print(
            f"[NeuroGenesis-GPT] Pretraining complete in {elapsed:.2f}s | "
            f"{model.total_neurons} neurons | {model.total_synapses:,} synapses | "
            f"0 simultaneous ties: {total_pretrain_ties == 0}"
        )
    return {"model": model, "datasets": datasets, "summary": summary}


def train_word_first_spiking_gpt(
    train_eps: List[ReasoningEpisode],
    seed: int = 42,
) -> SpikingCorticalTransformer:
    """
    Ablation Baseline: Word-First Spiking Transformer (skips sensory-first developmental
    grounding — learns words BEFORE senses, then trains the exact same Spiking Cortical
    Transformer cortex on the exact same reasoning episodes).
    """
    wf_sensory = train_word_first_baseline(world=EmbodiedWorld(seed=seed), seed=seed)
    model = SpikingCorticalTransformer(
        sensory_brain=wf_sensory,
        seed=seed,
        use_cpp=True,
        sensory_first_grounded=False,  # Ablates Stages 1-4 continuous sensory simulation!
    )
    hear_episodes(model, train_eps)
    model.consolidate_sleep(train_eps, n_replay=36)
    return model
