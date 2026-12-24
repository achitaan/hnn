"""Tests for learning many objects: growing word neurons, and hearing out the receptors of every sense."""

import copy

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.exploration import Explorer
from neurogenesis.training.curriculum import train_developmental_curriculum
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.big_world import BigWorld

BORN, LEARNED = 10, 30   # more than the 12 words there is room for at birth


def senses(sample, *names):
    return {k: getattr(sample, k) for k in names or ("image", "touch", "taste", "sound")}


def teach(brain, world, names, seed=0):
    rng = np.random.default_rng(seed)
    for name in names:
        brain.teach_concept(name, views=[world.sample(name, rng=rng) for _ in range(6)])


@pytest.fixture(scope="module")
def world():
    world = BigWorld(BORN + LEARNED, seed=6)
    world.core_concepts = world.all_concepts[:BORN]
    return world


@pytest.fixture(scope="module")
def young(world):
    brain = NeuroGenesisBrain(seed=6, nouns=world.core_concepts)
    train_developmental_curriculum(brain, world, seed=6, verbose=False)
    return brain


@pytest.fixture(scope="module")
def learned(world, young):
    brain = copy.deepcopy(young)
    teach(brain, world, world.all_concepts[BORN:])
    return brain


def test_growing_changes_nothing_that_is_known(world, young):
    brain = copy.deepcopy(young)
    before = {g: brain.net.get_group_weights_matrix(g) for g in brain.net.group_order}
    old_slots, old_synapses = brain.N_NOUN_SLOTS, brain.net.n_synapses
    brain._grow_word_neurons(12)
    assert brain.net.populations["LANG_NOUN"].size == brain.N_NOUN_SLOTS == old_slots + 12
    assert brain.net.verify_dales_law()
    for name, old in before.items():
        new = brain.net.get_group_weights_matrix(name)
        assert np.array_equal(new[: old.shape[0], : old.shape[1]], old), name
    # A new word costs its links to and from the receptors' side, not a whole new brain
    assert brain.net.n_synapses - old_synapses < 12 * 520
    rng = np.random.default_rng(1)
    for name in world.core_concepts:
        s = world.sample(name, rng=rng)
        a, b = (x.perceive(**senses(s)).predicted_nouns for x in (young, brain))
        assert a[0][0] == b[0][0]


def test_growing_in_one_step_or_two_gives_the_same_layout():
    one, two = (NeuroGenesisBrain(seed=2, nouns=["a", "b"]) for _ in range(2))
    one._grow_word_neurons(24)
    two._grow_word_neurons(12)
    two._grow_word_neurons(12)
    assert np.array_equal(one.net.syn_pre, two.net.syn_pre)
    assert np.array_equal(one.net.syn_post, two.net.syn_post)
    assert np.array_equal(one.net.syn_group, two.net.syn_group)


def test_brain_learns_far_more_words_than_it_was_born_with_room_for(world, learned):
    assert learned.N_NOUN_SLOTS >= BORN + LEARNED
    rng = np.random.default_rng(2)
    right = {("image",): 0, ("touch", "taste"): 0, ("image", "touch", "taste", "sound"): 0}
    for name in world.all_concepts:
        s = world.sample(name, rng=rng)
        for used in right:
            heard = learned.perceive(**senses(s, *used))
            assert heard.sim.simultaneous_count == 0
            right[used] += heard.predicted_nouns[0][0] == name
    n = len(world.all_concepts)
    assert right[("touch", "taste")] / n > 0.95
    assert right[("image", "touch", "taste", "sound")] / n > 0.95
    assert right[("image",)] / n > 0.8


def test_later_words_leave_the_cortex_alone(world, learned):
    brain = copy.deepcopy(learned)
    cortex = [g for g in brain.net.group_order if "_in->" not in g and "inh" not in g]
    before = {g: brain.net.get_group_weights_matrix(g) for g in cortex}
    rng = np.random.default_rng(3)
    brain.teach_concept("zuzuzu", views=[world.sample(world.all_concepts[0], rng=rng) for _ in range(6)])
    assert not brain.in_cortex("zuzuzu")
    for g in cortex:
        if not g.endswith("->LANG_NOUN"):   # those are evened out after every lesson
            after = brain.net.get_group_weights_matrix(g)
            assert np.array_equal(after[: before[g].shape[0], : before[g].shape[1]], before[g]), g


def test_word_brings_back_how_the_thing_feels(world, learned):
    feels = np.array([world.specs[n].touch for n in world.all_concepts])
    for i, name in enumerate(world.all_concepts):
        felt = learned.perceive(words=[name]).imagined_touch
        assert ((feels - felt) ** 2).sum(axis=1).argmin() == i


def test_memories_of_every_object_are_kept_and_new_things_noticed(world, learned):
    assert {e["concept"] for e in learned.episodic_buffer} == set(world.all_concepts)
    explorer = Explorer(copy.deepcopy(learned))
    rng = np.random.default_rng(4)
    other = BigWorld(5, seed=77)
    known = [explorer.is_new([senses(world.sample(n, rng=rng)) for _ in range(2)]) for n in world.all_concepts]
    new = [explorer.is_new([senses(other.sample(n, rng=rng)) for _ in range(2)]) for n in other.all_concepts]
    assert np.mean(known) < 0.1 and np.mean(new) > 0.9


def test_exploring_can_grow_word_neurons_too(world, learned):
    brain = copy.deepcopy(learned)
    explorer = Explorer(brain, np.random.default_rng(5))
    more = BigWorld(20, seed=78)
    rng = np.random.default_rng(5)
    for name in more.all_concepts:
        for sense in ("touch", "taste"):
            explorer.explore(more.sample(name, rng=rng), sense)
    said = [brain.perceive(**senses(more.sample(n, rng=rng), "touch", "taste")).predicted_nouns[0][0] for n in more.all_concepts]
    assert np.mean([a == b for a, b in zip(said, more.all_concepts)]) > 0.9


def test_a_sense_never_met_with_a_word_does_not_speak_against_it(world, young):
    brain = copy.deepcopy(young)
    explorer = Explorer(brain, np.random.default_rng(8))
    new, rng = world.all_concepts[BORN:BORN + 10], np.random.default_rng(8)
    for name in new:
        for _ in range(3):
            explorer.explore(world.sample(name, rng=rng), "touch")
    said = [brain.perceive(**senses(world.sample(n, rng=rng))).predicted_nouns[0][0] for n in new]
    assert np.mean([a == b for a, b in zip(said, new)]) > 0.8
    assert "taste" not in brain.recall(new[0]) and "touch" in brain.recall(new[0])
    known = [brain.perceive(**senses(world.sample(n, rng=rng))).predicted_nouns[0][0] for n in world.core_concepts]
    assert known == world.core_concepts


def test_grown_brain_survives_saving(world, learned, tmp_path):
    loaded = NeuroGenesisBrain.load(learned.save(tmp_path / "b.npz"))
    assert loaded.net.n_synapses == learned.net.n_synapses
    for sense, times in learned.times_averaged.items():
        assert np.array_equal(loaded.times_averaged[sense], times)
    rng = np.random.default_rng(6)
    for name in world.all_concepts:
        s = world.sample(name, rng=rng)
        assert loaded.perceive(**senses(s)).predicted_nouns == learned.perceive(**senses(s)).predicted_nouns
    teach(loaded, BigWorld(15, seed=79), BigWorld(15, seed=79).all_concepts)


def test_kernels_agree_in_a_grown_brain(world, learned):
    s = world.sample(world.all_concepts[-1], rng=np.random.default_rng(7))
    a, b = (learned.perceive(**senses(s, "touch", "taste"), backend=k) for k in ("cpp", "python"))
    assert a.sim.total_spikes == b.sim.total_spikes
    assert a.predicted_nouns == b.predicted_nouns


def test_brain_without_direct_paths_says_when_it_is_full(world):
    brain = NeuroGenesisBrain(seed=1, nouns=["a"], senses_to_words=False)
    for i in range(12):
        brain.allocate_word_slot(f"w{i}")
    with pytest.raises(RuntimeError, match="full"):
        brain.allocate_word_slot("one_more")


def test_speech_says_when_it_has_no_room_for_another_object():
    model = SpikingCorticalTransformer(sensory_brain=NeuroGenesisBrain(seed=1), seed=1)
    for i in range(12):
        model.sensory_brain.allocate_word_slot(f"w{i}")
    with pytest.raises(RuntimeError, match="room for 36"):
        model.teach_concept_online("one_more", touch=np.zeros(8, dtype=np.float32))
    assert "one_more" not in model.sensory_brain.noun_word_to_slot
