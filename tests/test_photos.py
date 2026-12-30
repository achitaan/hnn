"""Learning words from photos and captions. None of this needs the real photos."""

import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from neurogenesis.photos.benchmark import measure
from neurogenesis.photos.deep_eye import DeepEye
from neurogenesis.photos.eye import PLACES, Eye, FirstEye
from neurogenesis.photos.words import PhotoWords, common_words, said_about
from neurogenesis.world import photo_world
from neurogenesis.world.photo_world import SIDE, Photos, Shown, shrink, words_of

COLOURS = {"red": (200, 40, 40), "green": (40, 180, 40), "blue": (40, 60, 210)}


def coloured_photos(n: int, seed: int) -> Photos:
    """A coloured block on grey, with captions that also hold words that say nothing about it."""
    rng = np.random.default_rng(seed)
    names = list(COLOURS)
    kind = rng.integers(3, size=n)
    pictures = np.full((n, SIDE, SIDE, 3), 120.0)
    for i, k in enumerate(kind):
        y, x = rng.integers(0, SIDE - 56, 2)
        pictures[i, y:y + 56, x:x + 56] = COLOURS[names[k]]
    pictures += rng.normal(0, 8, pictures.shape)
    captions = [["a photo of a " + names[k] + (" thing" if rng.random() < 0.5 else " block")] for k in kind]
    return Photos(pictures.clip(0, 255).astype(np.uint8), captions, np.eye(3, dtype=bool)[kind], tuple(names))


@pytest.fixture(scope="module")
def raised():
    lessons = coloured_photos(300, 0)
    eye = Eye(0, n_features=40, n_close=10)
    eye.grow_up(lessons.pictures, n_patches=20_000)
    words = PhotoWords(common_words(lessons.captions), eye.n_cells, eye.n_active, 0)
    looks = eye.look(lessons.pictures)
    words.learn(looks, said_about(lessons.captions, words.words))
    words.settle(looks[:100])
    return eye, words


def test_words_of_a_caption():
    assert words_of("A dog's red ball, on the GRASS.") == ["a", "dog", "red", "ball", "on", "the", "grass"]


def test_every_photo_makes_the_same_number_of_cells_fire(raised):
    eye, _ = raised
    looks = eye.look(coloured_photos(20, 1).pictures)
    assert looks.shape == (20, eye.n_active)
    assert all(len(set(row)) == eye.n_active for row in looks)
    assert (np.bincount(looks[0] // eye.n_features, minlength=2 * PLACES + 2)[:2 * PLACES] == eye.n_firing).all()
    assert (looks[:, -eye.n_close:] >= 2 * PLACES * eye.n_features).all() and looks.max() < eye.n_cells


def test_learns_which_word_goes_with_what_in_new_photos(raised):
    eye, words = raised
    test = coloured_photos(60, 2)
    fit = words.fits(eye.look(test.pictures))
    colours = fit[:, [words.index[c] for c in COLOURS]]
    assert (colours.argmax(1) == test.objects.argmax(1)).mean() >= 0.9
    assert words.net.verify_dales_law()


def test_rarely_said_words_need_more_evidence(raised):
    _, words = raised
    assert words.common[words.index["a"]] > words.common[words.index["red"]]


def test_both_engines_fire_the_same_and_one_at_a_time():
    rng = np.random.default_rng(0)
    looks = np.array([np.sort(rng.choice(30, 6, replace=False)) for _ in range(12)], dtype=np.int32)
    said = rng.random((12, 5)) < 0.4
    fits, weights = [], []
    for use_cpp in (True, False):
        words = PhotoWords(list("abcde"), 30, 6, 0, use_cpp=use_cpp)
        words.learn(looks, said)          # raises if two neurons ever fire together
        words.settle(looks)
        fits.append(words.fits(looks))
        weights.append(words.net.syn_weight.copy())
    np.testing.assert_allclose(weights[0], weights[1], atol=1e-6)
    one_push = 2 * PhotoWords.SPAN / PhotoWords.STEPS   # a rounding error can make a neuron fire one push later
    assert np.abs(fits[0] - fits[1]).max() <= 1.01 * one_push
    assert not np.allclose(weights[0], 0.5)


def test_saved_and_loaded_brain_answers_the_same(raised, tmp_path):
    eye, words = raised
    words.save(tmp_path / "brain.npz", eye)
    again, eye_again = PhotoWords.load(tmp_path / "brain.npz")
    pictures = coloured_photos(5, 3).pictures
    assert np.array_equal(words.fits(eye.look(pictures)), again.fits(eye_again.look(pictures)))


def test_scores_are_at_chance_without_knowledge_and_full_with_it(raised):
    _, words = raised
    rng = np.random.default_rng(0)
    n, kinds = 400, tuple("kind" + c for c in "abcdefghijkl")
    objects = np.eye(12, dtype=bool)[rng.integers(12, size=n)]
    test = Photos(np.zeros((n, 1)), [[kinds[k]] for k in objects.argmax(1)], objects, kinds)
    words = PhotoWords(kinds, 30, 6, 0)
    nothing, _ = measure(np.zeros((n, 12)), words, test, 0)
    assert abs(nothing["name_1_of_10"] - 0.1) < 0.04 and nothing["photo_has_it"] == 0.5
    assert abs(nothing["caption_1_of_10"] - 0.1) < 0.05
    everything, _ = measure(objects.astype(float), words, test, 0)
    assert everything["name_1_of_10"] == 1.0 and everything["first_word"] == 1.0


def test_first_eye_gives_one_cell_per_receptor():
    pictures = coloured_photos(20, 4).pictures
    eye = FirstEye()
    eye.grow_up(pictures)
    assert (eye.look(pictures) // eye.LEVELS == np.arange(96)).all()


def test_shrinks_any_photo_file():
    from PIL import Image
    file = io.BytesIO()
    Image.new("RGB", (200, 130), (10, 200, 30)).save(file, "PNG")
    small = shrink(file.getvalue())
    assert small.shape == (SIDE, SIDE, 3) and tuple(small[5, 5]) == (10, 200, 30)


def test_looking_closer_does_not_care_where_a_small_thing_is(raised):
    """The cells of the closer look overlap more between two places of one thing than between two things."""
    eye, _ = raised

    def small(colour, y, x):
        picture = np.full((1, SIDE, SIDE, 3), 120, dtype=np.uint8)
        picture[0, y:y + 20, x:x + 20] = COLOURS[colour]
        return set(eye.look(picture)[0, -eye.n_close:])

    here, there, other = small("red", 6, 6), small("red", 54, 54), small("blue", 6, 6)
    assert len(here & there) > len(here & other)


def test_brain_without_a_closer_look_can_be_saved(tmp_path):
    pictures = coloured_photos(40, 5).pictures
    eye = Eye(0, n_features=40, n_close=0)
    eye.grow_up(pictures, n_patches=5_000, rounds=2)
    PhotoWords(["red"], eye.n_cells, eye.n_active, 0).save(tmp_path / "brain.npz", eye)
    _, again = PhotoWords.load(tmp_path / "brain.npz")
    assert np.array_equal(eye.look(pictures), again.look(pictures))


@pytest.fixture(scope="module")
def deep():
    lessons = coloured_photos(300, 0)
    names = common_words(lessons.captions)
    said = said_about(lessons.captions, names)
    eye = DeepEye(0, n_features=40, n_combinations=60, n_kinds=40, firing=0.05)
    eye.grow_up(lessons.pictures, said, n_patches=20_000, n_seen=6_000)
    words = PhotoWords(names, eye.n_cells, eye.n_active, 0)
    looks = eye.look(lessons.pictures)
    words.learn(looks, said)
    words.settle(looks[:100])
    return eye, words


def test_deep_eye_learns_which_word_goes_with_what_in_new_photos(deep):
    eye, words = deep
    test = coloured_photos(60, 2)
    looks = eye.look(test.pictures)
    assert looks.shape == (60, eye.n_active) and looks.max() < eye.n_cells
    assert all(len(set(row)) == eye.n_active for row in looks)
    colours = words.fits(looks)[:, [words.index[c] for c in COLOURS]]
    assert (colours.argmax(1) == test.objects.argmax(1)).mean() >= 0.9


def test_deep_eye_is_saved_with_the_brain(deep, tmp_path):
    eye, words = deep
    words.save(tmp_path / "brain.npz", eye)
    again, eye_again = PhotoWords.load(tmp_path / "brain.npz")
    pictures = coloured_photos(5, 3).pictures
    assert np.array_equal(words.fits(eye.look(pictures)), again.fits(eye_again.look(pictures)))


def test_the_last_sheet_is_tuned_to_what_changes_the_words(deep):
    """One thing in another light looks more alike to it than two things in the same light."""
    eye, _ = deep

    def thing(colour, light):
        picture = np.full((1, SIDE, SIDE, 3), 120.0)
        picture[0, 20:76, 20:76] = np.array(COLOURS[colour]) * light
        return set(eye.look(picture.astype(np.uint8))[0])

    here, dim, other = thing("red", 1.0), thing("red", 0.7), thing("blue", 1.0)
    assert len(here & dim) > len(here & other)


def test_photos_are_shown_in_order_without_copying_them_all():
    pictures = np.arange(10)[:, None]
    shown = Shown(pictures, np.array([3, 1, 7]))
    assert len(shown) == 3 and shown[1:9].ravel().tolist() == [1, 7]


def test_preparing_more_photos_cannot_reuse_lesson_ids_for_testing(tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / photo_world.CAPTIONS, "w") as archive:
        for part, ids in (("val2017", range(21, 24)), ("train2017", range(1, 21))):
            captions = [{"image_id": i, "caption": str(i)} for i in ids]
            archive.writestr(f"annotations/captions_{part}.json", json.dumps({"annotations": captions}))
            archive.writestr(f"annotations/instances_{part}.json", '{"annotations": [], "categories": []}')
    monkeypatch.setattr(photo_world, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(photo_world, "_fetch", lambda url: np.zeros((2, 2, 3), dtype=np.uint8))
    photo_world.prepare(8, 2, 4, home=tmp_path, workers=1)
    # Shrinking the earlier splits would place all four fresh photos in the old training set.
    with pytest.raises(ValueError, match="split"):
        photo_world.prepare(4, 2, 2, 4, home=tmp_path, workers=1)
    with pytest.raises(ValueError, match="split"):
        photo_world.prepare(8, 2, 4, 4, home=tmp_path, seed=7, workers=1)
    assert not (tmp_path / "fresh.npz").exists()
    photo_world.prepare(8, 2, 4, 4, home=tmp_path, workers=1)
    assert len(photo_world.load("fresh", tmp_path)) == 4


def test_rejects_preexisting_overlapping_photo_splits(tmp_path):
    for name, ids in (("lessons", [1, 2]), ("fresh", [2, 3])):
        np.savez(tmp_path / f"{name}.npz", ids=ids, pictures=np.zeros((2, 2, 2, 3)),
                 objects=np.eye(2, dtype=bool), kinds=["dog", "cat"], captions='[["dog"], ["cat"]]')
    with pytest.raises(ValueError, match="overlap"):
        photo_world.load("fresh", tmp_path)
