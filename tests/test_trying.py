"""Tests for trying a plan out and learning from what happens."""

import numpy as np
import pytest

from neurogenesis.brain.consequences import FELT, Consequences
from neurogenesis.transformer.reasoning import play_with_things, things_played_with
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.trying import learn_from, try_until
from neurogenesis.transformer.trying_benchmark import BUDGET, RealThing, attempt, two_step_goals
from neurogenesis.world.sensory_world import CORE_CONCEPTS

SEED = 42


@pytest.fixture(scope="module")
def model():
    m = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    play_with_things(m, SEED)
    return m


@pytest.fixture(scope="module")
def saved(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("mind") / "mind.npz"
    model.consequences.save(path)
    return path


def test_memories_of_play_are_saved(model, saved):
    again = Consequences.load(saved)
    assert len(again.lived) == len(model.consequences.lived) == 160
    for (b1, e1, a1), (b2, e2, a2) in zip(again.lived, model.consequences.lived):
        assert e1 == e2 and all(np.allclose(b1[k], b2[k]) and np.allclose(a1[k], a2[k]) for k, _ in FELT)


def test_a_surprise_is_learned_from_at_once(model, saved):
    model.consequences = mind = Consequences.load(saved)
    rng, thing = np.random.default_rng(0), RealThing("pillow", 0)
    before = thing.fresh()
    # In this world, soaking a pillow makes it hot, which nothing it has lived through suggests
    after = {k: v.copy() for k, v in before.items()}
    after["touch"][0] = 0.97
    assert mind.foresee(before, "soak")["touch"][0] < 0.5
    assert learn_from(mind, before, "soak", after, rng)
    assert mind.foresee(before, "soak")["touch"][0] > 0.8
    assert len(mind.lived) == 161


def test_trying_beats_carrying_out_the_first_plan(model, saved):
    goals = two_step_goals([c for c in CORE_CONCEPTS if c not in things_played_with(SEED)])
    reached = {}
    for way in ("random", "blind", "correct"):
        model.consequences = Consequences.load(saved)
        took = [attempt(model, way, g, i) for i, g in enumerate(goals)]
        assert all(t is None or t <= BUDGET for t in took)
        reached[way] = np.mean([t is not None for t in took])
    assert reached["correct"] >= 0.75
    assert reached["correct"] > max(reached["blind"], reached["random"])


def test_the_brain_only_learns_from_what_it_feels(model, saved, monkeypatch):
    model.consequences = Consequences.load(saved)
    weights = model.consequences.net.syn_weight.copy()
    monkeypatch.setattr("neurogenesis.transformer.reasoning.happen", None)   # the rules of the world
    assert try_until(model, RealThing("water", 0), "hard", learn=False).reached
    assert np.array_equal(weights, model.consequences.net.syn_weight)


def test_needs_to_have_played_first(model, saved):
    model.consequences = None
    with pytest.raises(ValueError, match="play_with_things"):
        try_until(model, RealThing("water", 0), "hard")
    model.consequences = Consequences.load(saved)
