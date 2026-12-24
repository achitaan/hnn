"""Tests for naming from the senses that are really active, and for keeping recent memories."""

from collections import Counter

import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.world.sensory_world import EmbodiedWorld

NOUN_TRACTS = {
    "vision": "V_IT->LANG_NOUN",
    "touch": "S1_TOUCH->LANG_NOUN",
    "taste": "GC_TASTE->LANG_NOUN",
    "sound": "A1_SOUND->LANG_NOUN",
}


@pytest.mark.parametrize("active", [("vision",), ("touch", "taste"), tuple(NOUN_TRACTS)])
def test_only_active_senses_vote_and_total_evidence_is_fixed(active):
    brain = NeuroGenesisBrain(seed=3, eye_to_words=False, senses_to_words=False)
    gains = brain._retrieval_tx_gains(active)
    total = 0.0
    for sense, tract in NOUN_TRACTS.items():
        if sense in active:
            total += gains[tract] * abs(brain.net.groups[tract].target_weight_sum)
        else:
            assert gains[tract] == 0.0
    assert total == pytest.approx(brain.NAMING_DRIVE)


def test_sight_votes_through_the_eye_and_the_other_senses_keep_their_share():
    old = NeuroGenesisBrain(seed=3, eye_to_words=False, senses_to_words=False)._retrieval_tx_gains(tuple(NOUN_TRACTS))
    new = NeuroGenesisBrain(seed=3, senses_to_words=False)._retrieval_tx_gains(tuple(NOUN_TRACTS))
    for tract in NOUN_TRACTS.values():
        assert new[tract] == pytest.approx(0.75 * old[tract])
    assert new["vis_in->LANG_NOUN"] > 0.0
    only_sight = NeuroGenesisBrain(seed=3)._retrieval_tx_gains(("vision",))
    assert all(only_sight[tract] == 0.0 for tract in NOUN_TRACTS.values())


def test_with_all_direct_paths_every_sense_has_one_equal_vote_and_the_cortex_none():
    brain = NeuroGenesisBrain(seed=3)
    gains = brain._retrieval_tx_gains(("touch", "taste"))
    assert all(gains[tract] == 0.0 for tract in (*NOUN_TRACTS.values(), "MAC_HUB->LANG_NOUN"))
    votes = {pre: gains[f"{pre}->LANG_NOUN"] for pre in ("vis_in", "touch_in", "taste_in", "sound_in")}
    assert votes == {"vis_in": 0.0, "touch_in": brain.EYE_TO_WORD_DRIVE / 2, "taste_in": brain.EYE_TO_WORD_DRIVE / 2, "sound_in": 0.0}


def test_hearing_a_word_is_not_affected_by_naming_gains():
    brain = NeuroGenesisBrain(seed=3)
    gains = brain._retrieval_tx_gains(("language",), words=["apple"])
    assert all(gains[tract] == 0.0 for tract in NOUN_TRACTS.values())
    assert gains["LANG_NOUN->MAC_HUB"] == 1.0


def test_memories_of_an_object_are_replaced_oldest_first():
    brain = NeuroGenesisBrain(seed=3)
    world = EmbodiedWorld(seed=3)
    kept = brain.memories_per_word
    for stage in [2] * kept + [5] * kept:
        brain.experience(world.sample("apple"), stage_id=stage, plastic_tracts={})
    assert Counter(m["concept"] for m in brain.episodic_buffer) == {"apple": kept}
    assert all(m["words"] is not None and m["taste"] is not None for m in brain.episodic_buffer)
