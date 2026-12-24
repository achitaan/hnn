"""Tests for all language skills in one conversation."""

import copy

import pytest

from neurogenesis.conversation.conversation import Conversation, learn_to_converse
from neurogenesis.language.togetherness import Togetherness
from neurogenesis.language.word_kinds import WordKinds
from neurogenesis.language.word_store import WordStore
from neurogenesis.language_test.models import Joined
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from test_word_kinds import small_talk


@pytest.fixture(scope="module")
def schooled():
    kinds, words = WordKinds(0, n_kinds=8, n_neighbours=30), WordStore()
    kinds.listen(small_talk(3000), often=20, places_from=20_000)
    words.learn([("scarlet", ("red", "colour")), ("big", ("size", "number")), ("small", ("size", "number")), ("wet", ("water",))])
    together = Togetherness()
    together.listen(["you kick a ball".split(), "kick the ball".split(), "you wear a hat".split(), "wear the hat".split()] * 20)
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    return learn_to_converse(model, seed=42, word_kinds=kinds, words=words, together=together, own_sentences=True)


@pytest.fixture
def talk(schooled):
    return copy.deepcopy(schooled)


def test_endings_do_not_hide_who_did_it(talk):
    talk.say("i see a apple and a bell .")
    talk.say("the apple bit the bell .")
    assert "apple" in talk.say("who bit the bell ?").text
    talk.start_over()
    talk.say("i see a apple and a bell .")
    talk.say("the apple was bitten by the bell .")
    assert "bell" in talk.say("who did the biting ?").text


def test_one_conversation_uses_every_skill(talk):
    talk.listener.other_names["doorbell"] = "bell"
    assert {"apple", "bell"} <= set(talk.say("there is a apple and a doorbell .").text.split())
    assert "red" in talk.say("is the apple scarlet ?").text                                 # from the dictionary
    assert talk.say("how many of them are red ?").text == "one of them is red ."            # a set phrase
    assert talk.say("the bell is not loud .").text.startswith("okay , the bell is not loud")   # its own sentence
    assert talk.say("are the apples cold ?").text.split()[0] in ("yes", "no")


def test_it_tells_what_it_was_told(talk):
    talk.say("there is a dax .")
    talk.say("it is cold and soft .")
    assert {"cold", "soft"} <= set(talk.say("what do you think the dax is like ?").text.split())


def test_who_did_it_does_not_hide_what_it_is_like(talk):
    talk.say("i see a apple and a bell .")
    assert "feels" in talk.say("the boy squeezed the apple .").text
    assert "boy" in talk.say("who squeezed the apple ?").text


def test_a_question_about_what_happened_is_not_whether_it_is_true(talk):
    talk.say("i see a apple and a bell .")
    talk.say("the bell gorped the apple .")
    assert "bell" in talk.say("any idea who was gorping just now ?").text


def test_everything_survives_saving(talk, tmp_path):
    talk.listener.other_names["doorbell"] = "bell"
    talk.save(tmp_path / "brain.npz")
    again = Conversation.load(tmp_path / "brain.npz")
    for text in ("there is a apple and a doorbell .", "is the apple scarlet ?", "the apple bit the bell .", "who bit the bell ?", "how do the apples taste ?"):
        assert again.say(text).text == talk.say(text).text
    sentences = ["the thing1 is quality2 .", "the is thing1 quality2 ."]
    assert Joined(again).judge(sentences) == Joined(talk).judge(sentences) != [0.0, 0.0]


def test_copies_do_not_teach_each_other(talk, schooled):
    assert talk.words is schooled.words and talk.listener.word_kinds is schooled.listener.word_kinds
    talk.say("blicky means red .")
    assert talk.listener.sort_of("blicky") == "quality" and schooled.listener.sort_of("blicky") == "<new>"


def test_it_judges_what_makes_sense(talk):
    good = ["you kick a ball .", "you wear a hat .", "the opposite of big is small ."]
    bad = ["you wear a ball .", "you kick a hat .", "the opposite of big is wet ."]
    talk.listener.word_kinds = None        # this one only heard made-up words
    scores = talk.judge(good + bad)
    assert all(g > b for g, b in zip(scores[:3], scores[3:]))
    talk.words = talk.together = None
    assert talk.judge(good) is None


def test_it_asks_about_the_thing_something_was_done_to(talk):
    talk.say("i see a apple and a bell .")
    assert talk.say("the bell gorped the apple .").text == "is the apple gone ?"
    assert "gone" in talk.say("yes .").text.split()
    assert talk.scene == ["bell"] and "bell" in talk.say("who gorped the apple ?").text
