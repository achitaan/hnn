"""Tests for one brain that sees busy rooms and speaks about what is in them."""

import numpy as np
import pytest

from neurogenesis.brain import gaze
from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.exploration import Explorer
from neurogenesis.training.curriculum import train_developmental_curriculum
from neurogenesis.transformer.curriculum import pretrain_neurogenesis_gpt
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.room_world import RoomWorld
from neurogenesis.world.sensory_world import EmbodiedWorld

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


def test_close_ups_and_rooms_look_alike_at_the_centre_of_gaze():
    brain = NeuroGenesisBrain(seed=1)
    close, room, rng = EmbodiedWorld(1), RoomWorld(1, hard=()), np.random.default_rng(1)
    for name in ("banana", "cactus", "fire"):
        a, b = brain.look(close.sample(name, rng=rng).image), brain.look(room.sample(name, rng=rng).image)
        assert gaze.looked_at(a) and gaze.looked_at(b)
        assert np.abs(a - b).mean() < 0.12
        assert np.array_equal(brain.look(a), a), "what was already looked at must not change"
        grainy = np.clip(close.sample(name, rng=rng).image + rng.normal(0, 0.12, (24, 24, 3)), 0, 1)
        assert gaze.looked_at(brain.look(grainy))
    busy = RoomWorld(1).sample("apple", rng=rng).image
    assert gaze.on_bare_ground(busy) is None


def test_memories_and_pictures_decide_together():
    # All single memories of the apple are of something else, but its average picture is intact
    brain = NeuroGenesisBrain(seed=1)
    world, rng = EmbodiedWorld(1), np.random.default_rng(1)
    train_developmental_curriculum(
        brain, world, seed=1, verbose=False, epochs_per_stage={1: 2, 2: 2, 3: 2, 4: 2, 5: 6})
    view = [{"image": world.sample("apple", rng=rng).image}]
    explorer = Explorer(brain, rng)
    assert explorer.closest(view)[0] == "apple"
    for memory in brain.episodic_buffer:
        if memory["concept"] == "apple":
            memory["image"] = brain.look(world.sample("water", rng=rng).image)
    assert explorer._picture_mismatch([view[0]["image"]])["apple"] == min(
        explorer._picture_mismatch([view[0]["image"]]).values())
    memories_only = Explorer(brain, rng)
    memories_only.PICTURE_SHARE = 0.0
    assert memories_only.closest(view)[0] != "apple"
    pictures_only = Explorer(brain, rng)
    pictures_only.PICTURE_SHARE = 1.0
    assert pictures_only.closest(view)[0] == "apple"


def test_a_brain_that_sees_varied_views_keeps_more_of_them_but_sleeps_on_three():
    brain = NeuroGenesisBrain(seed=1)
    world, rng = EmbodiedWorld(1), np.random.default_rng(1)
    for name in ("apple", "rock"):
        for _ in range(brain.memories_per_word + 2):
            brain.experience(world.sample(name, rng=rng), stage_id=5)
    assert len(brain.episodic_buffer) == 2 * brain.memories_per_word > 6
    assert brain.sleep_consolidate(n_replay_cycles=1)["replayed_episodes"] == 6
    assert NeuroGenesisBrain(seed=1, eye_to_words=False).memories_per_word == 3


def test_what_was_only_seen_does_not_win_over_what_was_also_felt():
    # Two words with the same look; only one has ever been touched, and it felt just like this
    brain = NeuroGenesisBrain(seed=1)
    world, rng = EmbodiedWorld(1), np.random.default_rng(1)
    train_developmental_curriculum(
        brain, world, seed=1, verbose=False, epochs_per_stage={1: 2, 2: 2, 3: 2, 4: 2, 5: 6})
    explorer = Explorer(brain, rng)
    explorer.PICTURE_SHARE = 0.0
    now = world.sample("apple", rng=rng)
    twin = {"concept": "twin", "words": ("twin",), "image": brain.look(now.image), "touch": None, "taste": None, "sound": None}
    brain.episodic_buffer.append(twin)
    assert explorer.closest([{"image": now.image}])[0] == "twin"
    assert explorer.closest([{"image": now.image, "touch": now.touch, "taste": now.taste}])[0] == "apple"


def test_seeing_a_thing_brings_to_mind_how_it_feels():
    brain = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz").sensory_brain
    world, rng = EmbodiedWorld(7), np.random.default_rng(7)
    likeness = []
    for name in ("apple", "rock", "banana", "ice", "fire", "bread"):
        for _ in range(3):
            thing = world.sample(name, rng=rng)
            seen = brain.perceive(image=thing.image)
            assert seen.imagined_touch is not None and seen.imagined_taste is not None
            felt = seen.imagined_touch
            likeness.append(felt @ thing.touch / (np.linalg.norm(felt) * np.linalg.norm(thing.touch)))
    assert np.mean(likeness) > 0.88


def test_a_named_object_is_recalled_by_its_most_typical_memory():
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    brain, world = model.sensory_brain, EmbodiedWorld(3)
    typical = [m for m in brain.episodic_buffer if m["concept"] == "apple"]
    odd = {**typical[-1], "image": brain.look(world.canonical("water").image)}
    assert model._most_typical_first("apple", [*typical, odd])[-1] is odd
    brain.eye_to_words = False
    assert model._most_typical_first("apple", [*typical, odd]) == [odd]
