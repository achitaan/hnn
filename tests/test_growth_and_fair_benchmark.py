"""Tests for the growable sensory brain and the fair (fresh, multi-seed) benchmark."""

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.transformer.curriculum import pretrain_neurogenesis_gpt
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS, build_fair_questions
from neurogenesis.world.sensory_world import CORE_CONCEPTS, EmbodiedWorld


def test_grown_brain_keeps_drive_constant_and_obeys_guardrails(tmp_path):
    small, big = NeuroGenesisBrain(seed=3), NeuroGenesisBrain(seed=3, size=2)
    assert big.net.populations["MAC_HUB"].size == 2 * small.net.populations["MAC_HUB"].size
    for group in ("MAC_HUB->LANG_NOUN", "V_IT->V_IT_inh"):
        assert big.net.syn_w_max[big.net.groups[group].slice].max() == pytest.approx(
            small.net.syn_w_max[small.net.groups[group].slice].max() / 2
        )

    sample = EmbodiedWorld(seed=3).canonical("apple")
    res = big.experience(sample, stage_id=5)
    assert res.simultaneous_count == 0 and res.is_strictly_sequential()
    assert big.net.verify_dales_law()

    loaded = NeuroGenesisBrain.load(big.save(tmp_path / "big.npz"))
    assert loaded.size == 2
    np.testing.assert_array_equal(loaded.net.syn_weight, big.net.syn_weight)


def test_reusing_a_checkpoint_of_another_size_is_refused(tmp_path):
    NeuroGenesisBrain(seed=3).save(tmp_path / "stage_6.npz")
    with pytest.raises(ValueError, match="size"):
        pretrain_neurogenesis_gpt(checkpoint_dir=tmp_path, seed=3, size=2, verbose=False)


def test_fair_questions_are_fresh_and_balanced():
    assert not set(DEV_SEEDS) & set(FINAL_SEEDS)
    seed = DEV_SEEDS[0]
    questions = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS)
    assert {q.target_noun for q in questions} == set(CORE_CONCEPTS)
    prompts = [q.prompt for q in questions]
    assert len(prompts) == len(set(prompts))

    data = build_reasoning_datasets(seed=seed)
    trained = {
        frozenset((a, b)) for ep in data["train"] for a in ep.scene_entities for b in ep.scene_entities if a != b
    }
    assert not trained & {frozenset(q.scene_entities) for q in questions}
    locked = {ep.prompt for ep in build_reasoning_datasets(seed=42)["test_unseen_pairs"]}
    assert not locked & set(prompts)
