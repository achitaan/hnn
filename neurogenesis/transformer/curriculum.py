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

import json
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.training.curriculum import (
    train_developmental_curriculum,
    train_word_first_baseline,
)
from neurogenesis.transformer.episodes import ReasoningEpisode, build_reasoning_datasets
from neurogenesis.transformer.reasoning import play_with_things
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.word_learning import FIRST_KINDS_MIX, WordLesson, build_word_lessons
from neurogenesis.world.room_world import RoomWorld
from neurogenesis.world.sensory_world import EmbodiedWorld


CLOSE_UPS = 1 / 3   # share of what a brain with everything on sees up close and on a plain ground


def everything_on(seed: int) -> Dict[str, Any]:
    """
    Options for `pretrain_neurogenesis_gpt` that raise a brain with every improvement: it grows
    up on close-ups and on films of a busy room, learns what question words mean, and plays with
    things to find out what heating, cooling, soaking and dropping do.
    """
    return {
        "world": RoomWorld(seed, films=True, close_ups=CLOSE_UPS), "learned_attention": True,
        "reuse_sensory_checkpoint": False, "watches_events": True,
    }


def teach_words(
    model: SpikingCorticalTransformer, lessons: Sequence[WordLesson], first_words: int, pointing: bool = True
) -> int:
    """
    Describing words first; then whole sentences, in which the words that already have a
    meaning keep it and only the rest ("not", "beside", "other", "the") are still open.
    Within each part, synapses change quickly at first and then ever more slowly.
    """
    ties = 0
    settled: FrozenSet[str] = frozenset()
    if model.operations is not None and not pointing:
        raise ValueError("learned operations need pointing")
    for part in (lessons[:first_words], lessons[first_words:]):
        if settled and model.operations is not None:
            ops = model.operations
            for lesson, lr in zip(part, np.geomspace(ops.LR, ops.LR_END, max(1, len(part)))):
                model.learn_operations(lesson, lr)
            break
        rates = np.geomspace(model.WORD_LR, model.WORD_LR_END, max(1, len(part)))
        ties += sum(model.learn_words(lesson, lr, settled, pointing) for lesson, lr in zip(part, rates))
        settled = frozenset(w for w, _ in model.hear(list(model.heard_words)))
    return ties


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
    learned_operations: bool = False,
    n_word_lessons: Tuple[int, int] = (6000, 3000),
    world: Optional[EmbodiedWorld] = None,
    brain_options: Optional[Dict[str, Any]] = None,
    watches_events: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train NeuroGenesis-GPT through Human Developmental Stages 1 -> 7 and save
    checkpoints (`gpt_stage_6.npz`, `gpt_stage_7.npz`, `gpt_latest.npz`).

    `size` grows the sensory brain (see `NeuroGenesisBrain`). A reused sensory
    checkpoint must have been trained at the same size. With `learned_attention`, the
    brain first learns what the words of a question mean from sentences said while the meant
    object is pointed at (simple ones, then all kinds), instead of having that wired in. With
    `learned_operations` as well, it also learns what words such as "not" do.

    `world` is where the senses grow up and new objects are met later (by default a plain
    `EmbodiedWorld`), and `brain_options` go to `NeuroGenesisBrain`, such as `seeks_objects`.
    Neither fits a reused sensory checkpoint. With `watches_events` it plays with half of the
    things at the end, so that it can think through what happens to any of them (see `reasoning`).
    """
    if reuse_sensory_checkpoint and (world is not None or brain_options):
        raise ValueError("world and brain_options need reuse_sensory_checkpoint=False")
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
            brain=NeuroGenesisBrain(seed=seed, size=size, **(brain_options or {})), world=world,
            checkpoint_dir=ckpt_dir, seed=seed, verbose=verbose
        )

    datasets = build_reasoning_datasets(seed=seed)
    train_eps = datasets["train"]

    model = SpikingCorticalTransformer(
        sensory_brain=sensory_brain,
        seed=seed,
        use_cpp=True,
        sensory_first_grounded=True,
        learned_attention=learned_attention,
        learned_operations=learned_operations,
    )
    if world is not None:
        model.world = world

    # Stage 6: Multi-Step Sequence, Coreference & Autoregressive Local STDP Pretraining
    t_s6 = time.perf_counter()
    lesson_ties = 0
    if learned_attention:
        n_simple, n_all = n_word_lessons
        lessons = build_word_lessons(train_eps, n_simple, seed, FIRST_KINDS_MIX)
        lessons += build_word_lessons(train_eps, n_all, seed + 1)
        lesson_ties += teach_words(model, lessons, first_words=n_simple)
    heard = hear_episodes(model, train_eps, n_seq_epochs)
    total_pretrain_spikes = heard["total_spikes"]
    total_pretrain_ties = lesson_ties + heard["simultaneous_count"]
    model.stage = 6
    s6_time = time.perf_counter() - t_s6
    model.save_checkpoint(ckpt_dir / "gpt_stage_6.npz")

    # Stage 7: NREM Sleep Replay & Synaptic Homeostasis (SHY)
    t_s7 = time.perf_counter()
    sleep_stats = model.consolidate_sleep(train_eps, n_replay=36)
    if watches_events:
        play_with_things(model, seed)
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
