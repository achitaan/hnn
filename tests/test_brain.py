"""Integration tests for the 6-region NeuroGenesis developmental spiking brain."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.world.sensory_world import CORE_CONCEPTS, EmbodiedWorld


def test_developmental_stage_maturation_gating() -> None:
    """Verify Stage 1 infant only activates V_IT while Stage 2 adds MAC_HUB + S1_TOUCH."""
    world = EmbodiedWorld(seed=42)
    brain = NeuroGenesisBrain(seed=42)
    ap = world.canonical("apple")

    # Stage 1: Vision only
    for c in CORE_CONCEPTS[:6]:
        brain.experience(world.canonical(c), stage_id=1)
    p1 = brain.perceive(image=ap.image)
    assert p1.sim.is_strictly_sequential()
    assert p1.region_spike_counts["V_IT"] > 0
    assert p1.region_spike_counts["S1_TOUCH"] == 0
    assert p1.region_spike_counts["GC_TASTE"] == 0
    assert p1.region_spike_counts["A1_SOUND"] == 0
    assert p1.region_spike_counts["MAC_HUB"] == 0
    assert p1.region_spike_counts["LANG_NOUN"] == 0

    # Stage 2: Touch + Vision opens S1_TOUCH and MAC_HUB, keeps Taste/Sound/Language silent
    for c in CORE_CONCEPTS[:6]:
        brain.experience(world.canonical(c), stage_id=2)
    p2 = brain.perceive(image=ap.image, touch=ap.touch)
    assert p2.sim.is_strictly_sequential()
    assert p2.region_spike_counts["S1_TOUCH"] > 0
    assert p2.region_spike_counts["MAC_HUB"] > 0
    assert p2.region_spike_counts["GC_TASTE"] == 0
    assert p2.region_spike_counts["LANG_NOUN"] == 0


def test_checkpoint_save_and_load_exact_roundtrip(tmp_path: Path) -> None:
    world = EmbodiedWorld(seed=42)
    brain = NeuroGenesisBrain(seed=42)
    brain.experience(world.canonical("apple"), stage_id=1)

    ckpt = tmp_path / "test_stage1.npz"
    brain.save(ckpt)
    loaded = NeuroGenesisBrain.load(ckpt)

    assert loaded.current_stage == brain.current_stage
    assert np.array_equal(loaded.net.syn_weight, brain.net.syn_weight)
    assert np.array_equal(loaded.net.theta_base, brain.net.theta_base)
    assert np.array_equal(loaded.gen_vis, brain.gen_vis)

    ap = world.canonical("apple")
    p_orig = brain.perceive(image=ap.image)
    p_load = loaded.perceive(image=ap.image)
    assert np.array_equal(p_orig.sim.spike_neurons, p_load.sim.spike_neurons)
    assert np.allclose(p_orig.sim.spike_times, p_load.sim.spike_times, atol=1e-6)


def test_resume_sensory_lessons_reproduces_spike_times(tmp_path):
    world = EmbodiedWorld(seed=1)
    brain = NeuroGenesisBrain(seed=1)
    brain.experience(world.canonical("apple"), stage_id=1)
    resumed = NeuroGenesisBrain.load(brain.save(tmp_path / "sensory.npz"))
    sample = world.canonical("coffee")
    first = brain.experience(sample, stage_id=2)
    again = resumed.experience(sample, stage_id=2)
    assert first.is_strictly_sequential() and again.is_strictly_sequential()
    assert first.simultaneous_count == again.simultaneous_count == 0
    np.testing.assert_array_equal(first.spike_neurons, again.spike_neurons)
    np.testing.assert_array_equal(first.spike_times, again.spike_times)
    np.testing.assert_array_equal(brain.net.syn_weight, resumed.net.syn_weight)


def test_trained_stage6_checkpoint_cognitive_benchmarks() -> None:
    """Validate trained Stage 6 brain if checkpoints exist (runs after curriculum training)."""
    ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "stage_6.npz"
    if not ckpt.exists():
        pytest.skip("stage_6.npz not trained yet")

    world = EmbodiedWorld(seed=42)
    brain = NeuroGenesisBrain.load(ckpt)
    assert brain.net.verify_dales_law()

    hits_4s = 0
    hits_w2mac = 0
    for c in CORE_CONCEPTS:
        can = world.canonical(c)
        p4 = brain.perceive(image=can.image, touch=can.touch, taste=can.taste, sound=can.sound)
        pw = brain.perceive(words=[c])
        assert p4.sim.is_strictly_sequential()
        assert pw.sim.is_strictly_sequential()
        if p4.predicted_nouns and p4.predicted_nouns[0][0] == c:
            hits_4s += 1
        if pw.region_spike_counts["MAC_HUB"] > 0:
            hits_w2mac += 1

    assert hits_4s >= 21, f"Expected >= 21/24 4-Sense naming accuracy, got {hits_4s}/24"
    assert hits_w2mac >= 22, f"Expected >= 22/24 Word->MAC activation, got {hits_w2mac}/24"

    # Verify online few-shot teaching works live without destroying core memory
    nov = world.canonical("orange")
    info = brain.teach_concept(
        "orange", image=nov.image, touch=nov.touch, taste=nov.taste, sound=nov.sound,
        attributes=nov.words[1:], n_exposures=6, sleep_after=True,
    )
    assert info["word"] == "orange"
    p_nov = brain.perceive(image=nov.image, touch=nov.touch, taste=nov.taste, sound=nov.sound)
    assert p_nov.predicted_nouns and p_nov.predicted_nouns[0][0] == "orange"
