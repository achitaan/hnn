"""Tests for noticing unfamiliar objects and choosing what to sense next."""

import copy
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from neurogenesis.benchmarks.exploration_benchmark import make_world, naming, play
from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.exploration import SENSES, Explorer
from neurogenesis.training.curriculum import train_developmental_curriculum


@pytest.fixture(scope="module")
def grown():
    world, known, new = make_world("original", 5)
    brain = NeuroGenesisBrain(seed=5, nouns=known)
    train_developmental_curriculum(brain, world, seed=5, verbose=False)
    return brain, world, known, new


def takes(world, name, rng, noise=0.035, senses=SENSES):
    out = []
    for _ in range(2):
        s = world.sample(name, sensory_noise=noise, rng=rng)
        out.append({x: getattr(s, x) for x in senses})
    return out


@pytest.mark.parametrize("noise", [0.035, 0.12])
def test_new_objects_are_noticed_and_known_ones_recognised(grown, noise):
    brain, world, known, new = grown
    rng = np.random.default_rng(5)
    explorer = Explorer(copy.deepcopy(brain), rng)
    assert all(explorer.is_new(takes(world, n, rng, noise)) for n in new)
    seen = [explorer.recognise(takes(world, n, rng, noise)) for n in known]
    assert np.mean([w == n for (w, _), n in zip(seen, known)]) >= 0.95
    assert np.mean([strange > explorer.NEW_ABOVE for _, strange in seen]) <= 0.1


def test_curiosity_goes_to_the_new_object_then_to_the_senses_not_tried_yet(grown):
    brain, world, known, new = grown
    rng = np.random.default_rng(5)
    explorer = Explorer(copy.deepcopy(brain), rng)
    tried = []
    for _ in range(6):
        view = {n: takes(world, n, rng, senses=("image",)) for n in (known[0], known[1], new[0])}
        thing, sense = explorer.choose(view)
        assert thing == new[0]
        explorer.explore(world.sample(thing, rng=rng), sense)
        tried.append(sense)
    assert {"touch", "taste", "sound"} <= set(tried)
    assert not explorer.is_new(takes(world, new[0], rng))


def test_exploring_uses_only_the_chosen_sense_and_forgets_no_sense(grown):
    brain, world, known, new = grown
    brain = copy.deepcopy(brain)
    explorer = Explorer(brain, np.random.default_rng(5))
    for sense in ("taste", "touch", "sound", *["image"] * explorer.memories_per_word):
        result = explorer.explore(world.sample(new[0]), sense)
        assert result.simultaneous_count == 0
        memory = brain.episodic_buffer[-1]
        assert {s for s in SENSES if memory[s] is not None} == {"image", sense}
    mine = [m for m in brain.episodic_buffer if m["concept"] == new[0]]
    assert len(mine) == explorer.memories_per_word
    assert all(any(m[s] is not None for m in mine) for s in SENSES)
    assert Counter(m["concept"] for m in brain.episodic_buffer)[known[0]] == brain.memories_per_word
    assert brain.net.verify_dales_law()


def test_a_much_explored_brain_can_still_judge_what_is_new(grown):
    """Every object has been sensed one sense at a time, many times over."""
    brain, world, known, new = grown
    brain = copy.deepcopy(brain)
    explorer = Explorer(brain, np.random.default_rng(5))
    for name in known:
        for sense in SENSES * 4:
            explorer._store(world.sample(name), {"image", sense})
    for name in known:
        mine = [m for m in brain.episodic_buffer if m["concept"] == name]
        assert len(mine) == explorer.memories_per_word
        assert all(sum(m[s] is not None for m in mine) >= 2 for s in SENSES)
    fresh = Explorer(brain, np.random.default_rng(6))
    assert fresh.name(takes(world, known[0], fresh.rng)) == known[0]
    assert fresh.name(takes(world, new[0], fresh.rng)) is None


def test_choosing_for_itself_teaches_more_than_random_experiences(grown):
    brain, world, known, new = grown
    learned = {"curious": [], "random": []}
    for policy, scores in learned.items():
        for seed in range(5, 13):  # the luck of a single life weighs heavily
            pupil = copy.deepcopy(brain)
            play(pupil, world, known, new, policy, steps=3 * len(new), seed=seed)
            scores.append(naming(pupil, world, new, seed=seed, tries=4)["all_senses"])
    assert np.mean(learned["curious"]) > np.mean(learned["random"]) + 0.2


def test_a_screen_of_static_does_not_hold_its_attention(grown):
    brain, world, known, new = grown
    rng = np.random.default_rng(5)
    explorer = Explorer(copy.deepcopy(brain), rng)

    def static():
        return replace(
            world.canonical(new[0]), concept="static", words=("static",),
            image=rng.random((24, 24, 3)).astype(np.float32), touch=rng.random(8).astype(np.float32),
            taste=rng.random(10).astype(np.float32), sound=rng.random(6).astype(np.float32),
        )

    visits = Counter()
    for _ in range(35):
        look = lambda n: static() if n == "static" else world.sample(n, rng=rng)
        thing, sense = explorer.choose({n: [{"image": look(n).image} for _ in range(2)] for n in (*new, "static")})
        explorer.explore(look(thing), sense)
        visits[thing] += 1
    assert visits["static"] <= 35 * 2 / 7  # at most twice its fair share


def test_recognising_needs_memories_and_two_takes(grown):
    with pytest.raises(ValueError, match="memories"):
        Explorer(NeuroGenesisBrain(seed=5))
    brain, world, known, _ = grown
    explorer = Explorer(copy.deepcopy(brain))
    with pytest.raises(ValueError, match="twice"):
        explorer.recognise([{"touch": world.canonical(known[0]).touch}])
