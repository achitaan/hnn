"""Tests for seeing objects that move, turn, change size, are half hidden or stand in a busy room."""

import copy

import numpy as np
import pytest

from neurogenesis.brain import gaze
from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.exploration import Explorer
from neurogenesis.training.curriculum import train_developmental_curriculum
from neurogenesis.world.scene_world import HARD, SceneWorld


def overlap(a, b):
    return (a & b).sum() / (a | b).sum()


@pytest.fixture(scope="module")
def grown():
    world = SceneWorld(8, seed=3, films=True)
    brain = NeuroGenesisBrain(seed=3, nouns=world.core_concepts)
    train_developmental_curriculum(
        brain, world, seed=3, verbose=False, epochs_per_stage={1: 3, 2: 3, 3: 3, 4: 3, 5: 14})
    return brain, world


def score(brain, world, seed=11, tries=6):
    rng = np.random.default_rng(seed)
    right = []
    for name in world.core_concepts:
        for _ in range(tries):
            res = brain.perceive(image=world.sample(name, rng=rng).image)
            assert res.sim.is_strictly_sequential()
            right.append(bool(res.predicted_nouns) and res.predicted_nouns[0][0] == name)
    return np.mean(right)


def test_unknown_difficulty_is_rejected():
    with pytest.raises(ValueError):
        SceneWorld(4, hard=("foggy",))


def test_covered_objects_stay_partly_visible():
    rng = np.random.default_rng(0)
    world = SceneWorld(10, seed=1)
    for name in world.all_concepts:
        film, shown = world.film(name, rng)
        assert film.shape == (5, 48, 48, 3) and shown[2].any()
        assert film.min() >= 0.0 and film.max() <= 1.0


def test_movement_picks_out_the_object():
    rng = np.random.default_rng(1)
    world = SceneWorld(20, seed=2, hard=HARD)
    found = []
    for name in world.all_concepts:
        film, shown = world.film(name, rng)
        masks = gaze.candidates(film[2])
        found.append(overlap(masks[gaze.moving_together(gaze.movement(gaze.steady(film))[0], masks).argmax()], shown[2]))
    assert np.mean(found) > 0.6


def test_movement_is_seen_on_a_bare_ground():
    # Nothing but the object can tell how the eye trembled; following it would hide its movement
    rng = np.random.default_rng(1)
    world = SceneWorld(20, seed=2, hard=())
    found = []
    for name in world.all_concepts:
        film, shown = world.film(name, rng)
        masks = gaze.candidates(film[2])
        found.append(overlap(masks[gaze.moving_together(gaze.movement(gaze.steady(film))[0], masks).argmax()], shown[2]))
    assert np.mean(found) > 0.8


def test_films_teach_what_objects_of_any_kind_look_like(grown):
    brain, _ = grown
    rng = np.random.default_rng(2)
    strangers = SceneWorld(20, seed=9)  # objects and rooms it never saw
    rank = []
    before = brain.object_cues.copy()
    for name in strangers.all_concepts:
        film, shown = strangers.film(name, rng)
        masks = gaze.candidates(film[2])
        best = np.argmax([overlap(m, shown[2]) for m in masks])
        odds = brain._objectness(gaze.describe(film[2], masks))
        rank.append(np.mean(odds < odds[best]))
        brain.look(film)
    assert np.mean(rank) > 0.75   # chance is 0.5
    assert np.array_equal(brain.object_cues, before), "only learning may change what it knows"


def test_eyes_follow_the_object_through_the_film():
    rng = np.random.default_rng(3)
    world = SceneWorld(20, seed=2, hard=HARD)
    found = []
    for name in world.all_concepts:
        film, shown = world.film(name, rng)
        film = gaze.steady(film)
        masks = gaze.candidates(film[2])
        best = masks[np.argmax([overlap(m, shown[2]) for m in masks])]
        followed = gaze.follow(film, best, gaze.movement(film)[1])
        assert len(followed) <= 4
        # The eye trembles by a pixel, so sizes are compared rather than places
        found += [min(m.sum(), best.sum()) / max(m.sum(), best.sum()) for _, m in followed]
    assert len(found) > 40 and np.mean(found) > 0.8


def test_there_is_one_glimpse_of_a_still_picture_and_several_of_a_film(grown):
    brain, world = grown
    film = world.sample(world.core_concepts[0], rng=np.random.default_rng(6)).image
    assert 1 < len(brain.glimpses(film)) <= 5
    assert np.array_equal(brain.look(film), brain.glimpses(film)[0])
    assert len(brain.glimpses(film[2])) == 1


def test_what_varies_between_looks_of_the_same_thing_counts_for_little(grown):
    brain, world = copy.deepcopy(grown[0]), grown[1]
    brain.LOOKS_TO_TUNE = 100   # it grew up quickly and has seen little
    brain.balance_noun_inputs()
    rng = np.random.default_rng(7)
    looks = [(i, brain.look(world.sample(n, rng=rng).image)) for i, n in enumerate(world.core_concepts) for _ in range(12)]
    names, pictures = np.array([i for i, _ in looks]), [x for _, x in looks]
    tuned = np.mean(brain.likeness(pictures).argmax(axis=1) == names)
    plain = np.mean(brain.match_pictures(pictures).argmax(axis=1) == names)
    assert tuned > plain
    # The synapses convey that likeness: excitation from receptors that speak for a word, inhibition from the others
    said = [brain.perceive(image=x).predicted_nouns for x in pictures]
    agree = [bool(s) and s[0][0] == world.core_concepts[i] for s, i in zip(said, brain.likeness(pictures).argmax(axis=1))]
    assert np.mean(agree) > 0.8


def test_looking_undoes_place_size_and_turn():
    yy, xx = np.mgrid[0:48, 0:48]

    def scene(cx, cy, size, turned):
        a, b = (xx - cx) / size, (yy - cy) / size
        if turned:
            a, b = b, -a
        mask = (abs(a) <= 0.4) & (abs(b) <= 1.0)
        picture = np.full((48, 48, 3), 0.5, dtype=np.float32)
        picture[mask] = (0.9, 0.1, 0.1)
        picture[mask & (b < 0)] = (0.9, 0.9, 0.1)
        return gaze.look_at(picture, mask)

    assert np.abs(scene(15, 14, 8, False) - scene(30, 29, 14, True)).mean() < 0.05


def test_brain_with_the_old_sight_sees_the_whole_picture():
    brain = NeuroGenesisBrain(seed=1, eye_to_words=False, seeks_objects=False)
    assert "EYE_inh" not in brain.net.populations and "vis_in->LANG_NOUN" not in brain.net.groups
    small = np.random.default_rng(0).random((24, 24, 3)).astype(np.float32)
    assert np.array_equal(brain.look(small), small)
    large = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
    assert np.allclose(brain.look(large), small)
    with pytest.raises(ValueError):
        brain.look(np.zeros((30, 30, 3)))


def test_grown_brain_names_objects_in_films_and_still_pictures(grown):
    brain, world = grown
    assert brain.net.verify_dales_law()
    still = SceneWorld(8, seed=3)
    assert score(brain, world) > 0.5   # guessing gives 0.125
    assert score(brain, still) > 0.35


def test_kernels_agree_with_the_path_from_eye_to_words(grown):
    brain, world = grown
    picture = world.sample(world.core_concepts[0], rng=np.random.default_rng(4)).image
    a, b = (brain.perceive(image=picture, backend=k) for k in ("cpp", "python"))
    assert a.sim.total_spikes == b.sim.total_spikes
    assert a.predicted_nouns == b.predicted_nouns


def test_saved_brain_sees_the_same(grown, tmp_path):
    brain, world = grown
    loaded = NeuroGenesisBrain.load(brain.save(tmp_path / "b.npz"))
    assert loaded.eye_to_words and loaded.seeks_objects
    assert np.array_equal(loaded.times_pictured, brain.times_pictured)
    assert np.array_equal(loaded.object_cues, brain.object_cues)
    assert np.array_equal(loaded.looks_like, brain.looks_like) and np.array_equal(loaded.look_spread, brain.look_spread)
    rng = np.random.default_rng(5)
    for name in world.core_concepts:
        picture = world.sample(name, rng=rng).image
        assert brain.perceive(image=picture).predicted_nouns == loaded.perceive(image=picture).predicted_nouns


def test_memories_hold_what_was_looked_at(grown):
    brain, world = grown
    assert all(e["image"].shape == (24, 24, 3) for e in brain.episodic_buffer)
    film = world.sample(world.core_concepts[0], rng=np.random.default_rng(6)).image
    assert Explorer(brain).closest([{"image": film}])[0] in world.core_concepts


def test_brain_saved_when_pictures_were_the_synapses_still_loads(grown, tmp_path):
    brain, _ = grown
    path = brain.save(tmp_path / "b.npz")
    data = dict(np.load(path))
    for added in ("looks_like", "look_spread", "looks_compared"):
        del data[added]
    np.savez(path, **data)
    loaded = NeuroGenesisBrain.load(path)
    assert loaded.looks_compared == 0
    assert np.array_equal(loaded.looks_like, loaded._synapses("vision"))
    assert np.array_equal(loaded.net.syn_weight, brain.net.syn_weight)


def test_recognition_uses_what_varies_between_looks(grown):
    """Speech and curiosity recognise things by `Explorer`, which must profit from the tuned eye too."""
    _, world = grown
    rng = np.random.default_rng(12)
    looks = {n: [world.sample(n, rng=rng).image for _ in range(8)] for n in world.core_concepts}
    right = {}
    for tuned in (False, True):
        brain = copy.deepcopy(grown[0])
        brain.LOOKS_TO_TUNE = 100 if tuned else 10**9
        assert brain.eye_is_tuned == tuned
        explorer = Explorer(brain, np.random.default_rng(1))
        right[tuned] = np.mean([explorer.closest([{"image": x}])[0] == n for n, seen in looks.items() for x in seen])
    assert right[True] >= right[False] and right[True] > 0.5
