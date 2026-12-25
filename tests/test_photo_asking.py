"""Talking about photos inside the conversation of the whole brain. None of this needs the real photos."""

import copy

import numpy as np
import pytest

from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.mind.mind import Mind
from neurogenesis.photos import held_out_asking
from neurogenesis.photos.asking import CALLED, EITHER, LESSONS, MEANS, OTHER, SAY, THERE, WHICH, PhotoEar, PhotoTalk, learn_when_to_say_yes
from neurogenesis.photos.eye import Eye
from neurogenesis.photos.words import PhotoWords, common_words, said_about
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from tests.test_photos import coloured_photos

NAMES = {"red": "dog", "green": "train", "blue": "snow"}


@pytest.fixture(scope="module")
def raised():
    """Red things are called dogs here, green ones trains, and blue ones snow, which it knows by touch."""
    photos = coloured_photos(300, 0)
    captions = [[" ".join(NAMES.get(w, w) for w in c.split()) for c in x] for x in photos.captions]
    eye = Eye(0, n_features=40, n_close=10)
    eye.grow_up(photos.pictures, n_patches=20_000)
    words = PhotoWords(common_words(captions), eye.n_cells, eye.n_active, 0)
    looks, said = eye.look(photos.pictures), said_about(captions, words.words)
    words.learn(looks, said)
    words.settle(looks[:100])
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    mind = Mind.of(learn_to_converse(model, 0, n_lessons=4000))
    ear = PhotoEar(mind.listener, frozenset(words.words), 0)
    ear.learn(0, n=4000)
    fits = words.fits(looks)
    mind.photos = PhotoTalk(words, eye, ear, learn_when_to_say_yes(fits, said, 0), fits[:60])
    mind.photos.GUESS = 0.2      # a third of all photos here are blue, so nothing fits them unusually well
    return mind


@pytest.fixture
def mind(raised):
    return copy.deepcopy(raised)


def photo(colour, seed=5):
    photos = coloured_photos(40, seed)
    return photos.pictures[next(i for i, c in enumerate(photos.captions) if colour in c[0])]


def test_no_held_out_wording_is_in_the_lessons():
    blank = lambda text: text.replace("{list}", "{l}").replace("a {n}", "{a}").replace("{ns}", "{a}").replace("a {w}", "{a}").replace("{w}", "{a}")
    taught = {t for ways in LESSONS.values() for t in ways}
    for wordings in (held_out_asking.DEV, held_out_asking.FINAL):
        assert not taught & {blank(t) for ways in wordings.values() for t in ways}
    assert not {t for w in held_out_asking.DEV.values() for t in w} & {t for w in held_out_asking.FINAL.values() for t in w}


def test_hears_what_is_wanted(mind):
    ear = mind.photos.ear
    assert ear.understand("is there a dog in it ?".split(), False) == (THERE, ["dog"])
    assert ear.understand("is it a dog , a train or a zorp ?".split(), False) == (EITHER, ["dog", "train", "zorp"])
    assert ear.understand("which one has a train ?".split(), True) == (WHICH, ["train"])
    assert ear.understand("this is a zorp .".split(), False) == (CALLED, ["zorp"])
    assert ear.understand("a zorp is a train .".split(), False)[0] == MEANS
    assert ear.understand("what do you see ?".split(), False)[0] == SAY
    assert ear.understand("make the bell hot .".split(), False)[0] == OTHER


def test_answers_about_what_is_in_view(mind):
    mind.look_at(photo("red")[None])
    assert mind.say("is there a dog ?").text == "yes , i see a dog ."
    assert mind.say("is there a train ?").text.startswith("no")
    assert mind.say("is it a train or a dog ?").text == "i see a dog ."
    assert mind.say("is there a gryphon ?").text == "i do not know what a gryphon looks like ."
    mind.look_at(np.stack([photo("red"), photo("green")]))
    assert mind.say("which one has a train ?").text == "the second one ."
    assert mind.say("which one has a train ?").simultaneous_count == 0


def test_knows_from_touch_what_it_only_sees(mind):
    mind.look_at(photo("blue")[None])
    said = mind.say("is it cold ?").text
    assert "i think i see snow ." in said and "yes" in said
    mind.look_at(photo("red")[None])
    assert mind.say("is it cold ?").text == "i can not tell from the photo ."


def test_learns_new_words_from_photos_and_from_being_told(mind):
    for seed in range(5, 10):
        mind.look_at(photo("green", seed)[None])
        assert mind.say("this is a zorp .").text == "okay , this is a zorp ."
    mind.say("a blick is a dog .")
    mind.look_at(np.stack([photo("red", 20), photo("green", 20)]))
    assert mind.say("which one has a zorp ?").text == "the second one ."
    assert mind.say("which one has a blick ?").text == "the first one ."
    assert mind.photos.new.net.net.verify_dales_law()


def test_goes_on_as_before_without_a_photo(mind, tmp_path):
    lines = ["there is a bell and a pillow .", "which one is loud ?", "is it soft ?"]
    blind = copy.deepcopy(mind)
    blind.photos = None
    mind.look_at(photo("red")[None])
    mind.start_over()
    assert [mind.say(x).text for x in lines] == [blind.say(x).text for x in lines]


def test_can_be_saved(mind, tmp_path):
    mind.look_at(photo("green")[None])
    mind.say("this is a zorp .")
    mind.save(tmp_path / "mind.npz")
    again = Mind.load(tmp_path / "mind.npz")
    for m in (mind, again):
        m.look_at(photo("green", 7)[None])
    for line in ("is there a zorp ?", "is there a train ?", "what do you see ?", "is it a dog or a train ?"):
        assert mind.say(line).text == again.say(line).text
