"""The brain can learn what describing words refer to, from pointing alone."""

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.transformer.curriculum import build_pointing_lessons
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer

CKPT = "checkpoints/stage_6.npz"


def _choice_accuracy(model, episodes):
    return np.mean([model.think_and_generate(e.prompt).attended_slot == e.target_slot for e in episodes])


def test_choice_is_at_chance_before_pointing_lessons_and_learned_after(tmp_path):
    data = build_reasoning_datasets(seed=42)
    test = data["test_unseen_pairs"]
    model = SpikingCorticalTransformer(NeuroGenesisBrain.load(CKPT), seed=42, learned_attention=True)
    before = _choice_accuracy(model, test)
    ties = sum(model.learn_word(*lesson) for lesson in build_pointing_lessons(data["train"], 6000, seed=42))
    after = _choice_accuracy(model, test)

    assert before < 0.7 and after > 0.9
    assert ties == 0
    assert model.cortex.verify_dales_law()

    model.save_checkpoint(tmp_path / "m.npz")
    loaded = SpikingCorticalTransformer.load_checkpoint(tmp_path / "m.npz")
    assert _choice_accuracy(loaded, test) == after


def test_lessons_never_use_held_out_pairs():
    data = build_reasoning_datasets(seed=42)
    held_out = {frozenset(e.scene_entities) for e in data["test_unseen_pairs"]}
    for _, scene, _ in build_pointing_lessons(data["train"], 300, seed=42):
        assert not any(pair <= set(scene) for pair in held_out)


def test_wired_brain_refuses_word_lessons():
    model = SpikingCorticalTransformer(NeuroGenesisBrain.load(CKPT), seed=42)
    with pytest.raises(ValueError):
        model.learn_word("cold", ("apple", "coffee"), 0)
