"""Tests for teaching a new object from several angles."""

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import EmbodiedWorld


def test_each_view_is_shown_and_stored_under_the_new_word():
    brain = NeuroGenesisBrain(seed=4)
    world = EmbodiedWorld(seed=4)
    views = [world.sample("soup") for _ in range(3)]
    brain.teach_concept("broth", views=views, attributes=["hot", "wet"], n_exposures=3, sleep_after=False)

    assert [m["concept"] for m in brain.episodic_buffer] == ["broth"] * 3
    for memory, view in zip(brain.episodic_buffer, views):
        assert np.array_equal(memory["image"], brain.look(view.image))
        assert memory["words"] == ("broth", "hot", "wet")
    assert views[0].concept == "soup"
    assert brain.net.verify_dales_law()


def test_several_views_differ_while_the_default_repeats_one_look():
    for several, distinct in ((False, 1), (True, 3)):
        model = SpikingCorticalTransformer(sensory_brain=NeuroGenesisBrain(seed=4), seed=4)
        model.teach_concept_online("soup", n_exposures=3, several_views=several)
        looks = {m["touch"].tobytes() for m in model.sensory_brain.episodic_buffer}
        assert len(looks) == distinct


def test_several_views_need_an_object_the_world_can_show():
    model = SpikingCorticalTransformer(sensory_brain=NeuroGenesisBrain(seed=4), seed=4)
    with pytest.raises(ValueError):
        model.teach_concept_online("zorp", several_views=True)
