"""Tests for one brain that sees busy rooms and speaks about what is in them."""

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.transformer.curriculum import pretrain_neurogenesis_gpt
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.room_world import RoomWorld
from neurogenesis.world.sensory_world import CORE_CONCEPTS

SCENE = "i see an object next to another object . i touch the first one ."


def test_everyday_objects_in_busy_rooms():
    world, rng = RoomWorld(1, films=True), np.random.default_rng(1)
    for name in world.all_concepts:
        film, shown = world.film(name, rng)
        assert film.shape == (5, 48, 48, 3) and shown[2].any()
    assert world.sample("apple", rng=rng).words[0] == "apple"


def test_speech_looks_at_each_thing_once_and_works_on_that_look(monkeypatch):
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    world, rng = RoomWorld(2, films=True), np.random.default_rng(2)
    looked = []
    real = NeuroGenesisBrain.look

    def look(self, view, **kw):
        looked.append(np.asarray(view).shape)
        return real(self, view, **kw)

    monkeypatch.setattr(NeuroGenesisBrain, "look", look)
    stimuli = {}
    for i, name in enumerate(("apple", "rock")):
        a, b = world.sample(name, rng=rng), world.sample(name, rng=rng)
        stimuli[i] = {"image": a.image, "touch": a.touch, "taste": a.taste, "again": {
            "image": b.image, "touch": b.touch, "taste": b.taste}}
    res = model.think_and_generate(SCENE, raw_stimuli=stimuli)
    assert res.simultaneous_count == 0 and res.generated_tokens
    assert looked.count((5, 48, 48, 3)) == 4
    assert stimuli[0]["image"].shape == (5, 48, 48, 3)


def test_options_for_growing_up_do_not_fit_a_reused_brain():
    with pytest.raises(ValueError):
        pretrain_neurogenesis_gpt(world=RoomWorld(0))
