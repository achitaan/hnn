"""Tests for telling the brain of `gpt-talk` what happened, and correcting how it says it."""

import copy

import pytest

from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.family.english import Happening, Home, Mention
from neurogenesis.family.judge import make_sense, words_of
from neurogenesis.family.speaker import Speaker
from neurogenesis.family.talk import UNKNOWN, Talk, raise_speaker
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer

ABOUT_THINGS = ("i see a apple and a bell .", "which one is loud ?", "is it hot ?", "and the other one ?", "the bell is gone .", "scorching means hot .")


@pytest.fixture(scope="module")
def raised():
    brain = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    return Talk(learn_to_converse(brain, seed=42), raise_speaker(0))


@pytest.fixture
def talk(raised):
    return copy.deepcopy(raised)


def test_it_remembers_what_it_is_told_and_answers_about_it(talk):
    assert talk.say("what happened ?").text == UNKNOWN
    talk.say("the dog found a coin yesterday .")
    assert [(h.who.noun, h.does, h.what.noun, h.when) for h in talk.told] == [("dog", "find", "coin", "past")]
    assert talk.say("did the dog find the coin ?").text.startswith("yes ,")
    assert talk.say("who found the coin ?").text.startswith("the dog ")
    assert talk.say("what did the cat find ?").text == UNKNOWN


def test_a_correction_changes_how_it_says_that(talk):
    # It is made to say it wrongly first, whatever it learned from its parent
    fact = talk._understand(words_of("the dog found a coin ."))
    for _ in range(8):
        talk.speaker.hear(("the", "dog", "finded", "a", "coin", "."), fact, "brain")
    assert talk.say("the dog found a coin .").text.endswith("the dog finded a coin .")
    assert talk.say("no , the dog found a coin .").text == "the dog found a coin ."
    assert talk.told == [fact]
    assert talk.say("what did the dog find ?").text == "the dog found a coin ."


def test_no_with_another_fact_is_a_new_fact(talk):
    talk.say("the boy hugged the baby .")
    talk.say("no , the girl hugged the baby .")
    assert [h.who.noun for h in talk.told] == ["girl"]


def test_it_asks_about_a_form_it_does_not_know_and_only_an_explanation_answers_that(talk):
    talk.speaker.stands_for.pop("drew", None)
    talk.speaker.times.pop("drew", None)
    assert talk.say("the girl drew the mouse .").text == "what does drew mean ?"
    assert talk.say("no , the girl drew the mouse .").text == "what does drew mean ?"
    assert talk.say("it means draw .").text == "okay , drew means draw . the girl drew the mouse ."
    assert talk.told == [Happening(Mention("girl"), "draw", Mention("mouse"), when="past")]


def test_talk_about_things_in_view_goes_on_as_before(talk):
    before = copy.deepcopy(talk.conversation)
    for text in ABOUT_THINGS:
        assert talk.say(text).text == before.say(text).text
    assert not talk.told


def test_odd_sentences_do_not_break_it(talk):
    for text in ("", "?", "no", "no , .", "who ?", "mumble mumble .", "it means .", "the dog", "went , not goed ."):
        assert isinstance(talk.say(text).text, str)


def test_what_it_was_told_to_say_survives_saving(talk, tmp_path):
    talk.say("the girl drew a mouse .")
    talk.say("no , the girl drew a mouse .")
    talk.save(tmp_path / "talk.npz")
    loaded = Talk.load(tmp_path / "talk.npz")
    home = Home(3)
    for _ in range(30):
        h = home.happens()
        assert loaded.speaker.say(h) == talk.speaker.say(h)
    h = home.happens()
    loaded.speaker.hear(("she", "went", "."), h)
    talk.speaker.hear(("she", "went", "."), h)
    assert loaded.speaker.say(h) == talk.speaker.say(h)


def test_it_can_be_told_that_a_word_is_a_form_of_another():
    speaker = Speaker(0)
    speaker.learn_form("went", "go")
    meaning, _ = make_sense(speaker, words_of("She went every day."), when="past")
    assert (meaning.who.noun, meaning.does) == ("she", "go")


def test_questions_about_things_in_view_are_left_to_the_conversation(talk):
    before = copy.deepcopy(talk.conversation)
    for text in ("i see a apple and a bell .", "what is the bell like ?", "what does the apple taste like ?", "i held the bell .", "i made the bell wet .", "is the bell wet ?"):
        assert talk.say(text).text == before.say(text).text
    assert not talk.told


def test_what_things_and_people_do_goes_together(talk):
    talk.say("i see a apple and a bell .")
    talk.say("the bell hit the apple .")
    assert not talk.told                                                    # the conversation understands that by itself
    talk.say("the girl found a coin yesterday .")
    assert len(talk.told) == 1
    assert talk.say("who found the coin ?").text.startswith("the girl")
    assert "coin" in talk.say("what was found by the girl ?").text          # asked in the conversation's way
    assert "bell" in talk.say("what hit the apple ?").text
    assert "girl" in talk.say("what happened ?").text


def test_in_other_words_corrects_what_it_said_last(talk):
    fact = talk._understand(words_of("the dog found a coin ."))
    for _ in range(8):
        talk.speaker.hear(("the", "dog", "finded", "a", "coin", "."), fact, "brain")
    assert talk.say("the dog found a coin .").text.endswith("finded a coin .")
    assert talk.say("in other words , the dog found a coin .").text == "the dog found a coin ."


def test_it_asks_when_the_person_insists_and_then_uses_the_word_elsewhere(talk):
    talk.speaker.stands_for.pop("threw", None)
    talk.speaker.times.pop("threw", None)
    talk.say("i see a flower .")
    talk.say("they threw the flower .")
    if talk.puzzle is None:         # it took the flower to be gone
        assert talk.say("no , they threw the flower .").text == "what does threw mean ?"
    talk.say("it means throw .")
    others = [talk.speaker.say(Happening(Mention(who), "throw", Mention("rock"), when="past")) for who in ("she", "it", "we", "brain", "dog")]
    assert sum("threw" in words for words in others) >= 3
