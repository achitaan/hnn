"""Tests for the told-description memory and the learned word order."""

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.transformer.curriculum import hear_episodes
from neurogenesis.transformer.episodes import ReasoningEpisode, format_grounded_response
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import EmbodiedWorld

FEEL = "i see a apple . i touch it ."


def _told(noun, attrs, action="touch_feel"):
    return ReasoningEpisode(
        episode_id="told", category="test", prompt=f"i see a {noun} . i touch it .",
        target_response=format_grounded_response(noun, action, attrs), scene_entities=(noun,),
        target_slot=0, target_noun=noun, action_mode=action, expected_attrs=attrs, primary_head="position",
    )


@pytest.fixture
def model():
    brain = NeuroGenesisBrain.load("checkpoints/stage_6.npz")
    return SpikingCorticalTransformer(sensory_brain=brain, seed=5)


def test_recalls_only_what_it_was_told(model):
    r = hear_episodes(model, [_told("apple", ("smooth", "hard"))] * 3)
    assert r["simultaneous_count"] == 0
    told = model.think_and_generate(FEEL)
    assert told.description_recalled and told.thought_attributes == ["smooth", "hard"]
    assert told.simultaneous_count == 0
    # same object with another action, and another object with the same action, were never described
    assert not model.think_and_generate("i see a apple . i listen to it .").description_recalled
    assert not model.think_and_generate("i see a rock . i touch it .").description_recalled
    assert model.cortex.verify_dales_law()


def test_a_later_description_replaces_the_earlier_one(model):
    hear_episodes(model, [_told("apple", ("smooth", "hard"))] * 3)
    hear_episodes(model, [_told("apple", ("cold", "wet"))] * 6)
    assert model.think_and_generate(FEEL).thought_attributes == ["cold", "wet"]


def test_present_sensation_and_stated_words_overrule_memory(model):
    hear_episodes(model, [_told("apple", ("cold", "hard"))] * 3)
    assert model.think_and_generate(FEEL).description_recalled
    assert not model.think_and_generate("i see a hot apple . i touch it .").description_recalled
    s = EmbodiedWorld(seed=1).canonical("apple")
    live = {0: dict(image=s.image, touch=s.touch, taste=s.taste, sound=s.sound)}
    assert not model.think_and_generate(FEEL, raw_stimuli=live).description_recalled


def test_word_order_follows_what_was_heard_for_the_action(model):
    hear_episodes(model, [_told("rock", ("dry", "hard")), _told("coin", ("dry", "hard"))] * 4)
    i = {w: k for k, w in enumerate(model.sensory_brain.attr_slot_to_word)}
    sim = model.cortex.run(
        ext_times=np.array([1.0, 4.0, 7.0]),
        ext_neurons=np.full(3, model.cortex.populations["Q_ACTION"].start_idx + 1, dtype=np.int32),
        ext_currents=np.full(3, 2.35, dtype=np.float32), t_max=20.0, enable_learning=False,
    )
    assert model._habitual_order(sim, [i["hard"], i["dry"]]) == [i["dry"], i["hard"]]
    assert model._habitual_order(sim, [i["dry"], i["hard"]]) == [i["dry"], i["hard"]]


def test_checkpoint_keeps_the_memory(model, tmp_path):
    hear_episodes(model, [_told("apple", ("smooth", "hard"))] * 3)
    model.save_checkpoint(tmp_path / "m.npz")
    again = SpikingCorticalTransformer.load_checkpoint(tmp_path / "m.npz")
    assert again.think_and_generate(FEEL).description_recalled


def test_hears_a_new_object_described_while_meeting_it(model):
    model.teach_concept_online("glass", descriptions=["it feels cold and smooth ."])
    felt = model.think_and_generate("i see a glass . i touch it .")
    assert felt.description_recalled and felt.thought_attributes == ["cold", "smooth"]
    # what was not said still comes from the senses
    assert not model.think_and_generate("i see a glass . i look at it .").description_recalled
    # hearing it once more, differently, replaces what was remembered
    model.hear_description("glass", "it feels hard and dry")
    assert model.think_and_generate("i see a glass . i touch it .").thought_attributes == ["hard", "dry"]


def test_refuses_what_it_cannot_understand(model):
    with pytest.raises(ValueError, match="not been met"):
        model.hear_description("zeppelin", "it feels cold")
    with pytest.raises(ValueError, match="describing"):
        model.hear_description("apple", "it is on the table")
