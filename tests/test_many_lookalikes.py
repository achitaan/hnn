"""Tests for telling many look-alike objects apart: slow sense maps and balanced noun inputs."""

import numpy as np

from neurogenesis.brain.connectome import DEVELOPMENTAL_STAGES, NeuroGenesisBrain
from neurogenesis.training.curriculum import train_developmental_curriculum
from neurogenesis.world.big_world import BigWorld

SENSE_AREAS = ("MAC_HUB", "V_IT", "S1_TOUCH", "GC_TASTE", "A1_SOUND")


def noun_input_strength(brain, pre):
    group = brain.net.groups[f"{pre}->LANG_NOUN"].slice
    weights = brain.net.syn_weight[group].astype(np.float64)
    per_neuron = np.sqrt(np.bincount(brain.net.syn_post[group], weights**2, brain.net.n_neurons))
    return per_neuron[brain.net.populations["LANG_NOUN"].slice]


def test_sense_input_maps_learn_slower_than_the_links_to_names():
    naming = max(stage.plastic_tracts.get("V_IT->LANG_NOUN", 0.0) for stage in DEVELOPMENTAL_STAGES)
    for stage in DEVELOPMENTAL_STAGES:
        for tract, rate in stage.plastic_tracts.items():
            if tract in ("vis_in->V_IT", "touch_in->S1_TOUCH", "taste_in->GC_TASTE", "sound_in->A1_SOUND"):
                assert rate < naming


def test_balancing_equalizes_learned_nouns_and_leaves_unlearned_ones_silent():
    brain = NeuroGenesisBrain(seed=5)
    group = brain.net.groups["V_IT->LANG_NOUN"].slice
    post = brain.net.syn_post[group] - brain.net.populations["LANG_NOUN"].slice.start
    brain.net.syn_weight[group] = np.where(post == 0, 0.10, np.where(post == 1, 0.20, 0.0))

    brain.balance_noun_inputs()
    strength = noun_input_strength(brain, "V_IT")
    assert np.isclose(strength[0], strength[1], rtol=1e-4)
    assert (strength[2:] == 0).all()
    assert brain.net.verify_dales_law()


def test_brain_names_a_world_of_lookalikes():
    world = BigWorld(30, seed=5)
    brain = NeuroGenesisBrain(seed=5, nouns=world.core_concepts)
    train_developmental_curriculum(brain, world, seed=5, verbose=False)
    for pre in SENSE_AREAS:
        group = brain.net.groups[f"{pre}->LANG_NOUN"].slice
        assert (brain.net.syn_weight[group] <= brain.net.syn_w_max[group]).all()

    rng = np.random.default_rng(5)
    correct = 0
    for name in world.core_concepts:
        s = world.sample(name, rng=rng)
        res = brain.perceive(image=s.image, touch=s.touch, taste=s.taste, sound=s.sound)
        assert res.sim.simultaneous_count == 0
        correct += res.predicted_nouns[0][0] == name
    assert correct / 30 >= 0.9


def test_sight_map_changes_less_per_look_in_a_richer_world(monkeypatch):
    def rate(n_objects, tracts=None):
        world = BigWorld(n_objects, seed=5)
        brain = NeuroGenesisBrain(seed=5, nouns=world.core_concepts)
        used = {}
        run = brain.net.run
        monkeypatch.setattr(brain.net, "run", lambda *a, **k: used.update(k["group_lr"]) or run(*a, **k))
        brain.experience(world.canonical(world.core_concepts[0]), stage_id=1, plastic_tracts=tracts)
        return used["vis_in->V_IT"]

    assert np.isclose(rate(20), 3 * rate(60))
    # Rates that a caller sets itself (the ablation baselines) are left alone
    assert rate(60, {"vis_in->V_IT": 0.07}) == 0.07
