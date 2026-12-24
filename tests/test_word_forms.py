"""Tests for learning how words change ("wugs", "went")."""

import copy

import pytest

from neurogenesis.conversation.conversation import Conversation, learn_to_converse
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.word_forms.benchmark import by_rule, is_exception, split
from neurogenesis.word_forms.lessons import learn_word_forms, load_forms
from neurogenesis.word_forms.word_forms import Change, Example, WordForms, apply, difference


@pytest.fixture(scope="module")
def forms():
    return learn_word_forms(1, n=8000)


@pytest.fixture(scope="module")
def talked(tmp_path_factory):
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    return learn_to_converse(model, seed=42)


@pytest.fixture
def talk(talked):
    return copy.deepcopy(talked)


def test_changes_are_read_off_real_words_and_give_them_back():
    assert difference("wug", "wugs") == Change("", "s") and difference("stop", "stopped") == Change("", "=ed")
    assert difference("sing", "sang") == Change("i", "a", True) and difference("go", "went") == Change("go", "went")
    for e, _ in load_forms():
        assert apply(difference(e.base, e.form), e.base) == e.form


def test_it_puts_endings_on_made_up_words_and_keeps_common_exceptions(forms):
    asked = [("wug", "many"), ("gutch", "many"), ("rick", "before"), ("zib", "going on"), ("go", "before"), ("come", "before")]
    assert forms.say(asked) == ["wugs", "gutches", "ricked", "zibbing", "went", "came"]
    assert forms.sorter.net.verify_dales_law()


def test_an_exception_never_heard_gets_the_rule():
    lessons = [(e, n) for e, n in load_forms() if e.base not in ("teach", "mouse")]
    brain = WordForms(1)
    from neurogenesis.word_forms.lessons import stream
    for batch in stream(lessons, 6000, 1):
        brain.hear(batch)
    assert brain.say([("teach", "before"), ("mouse", "many")]) == ["teached", "mouses"]


def test_both_engines_agree():
    examples = [Example("dog", "many", "dogs"), Example("go", "before", "went"), Example("walk", "before", "walked")]
    brains = [WordForms(3, use_cpp=c, n_cues=64, n_changes=8) for c in (True, False)]
    for brain in brains:
        for _ in range(4):
            brain.hear(examples)
    asked = [("cat", "many"), ("go", "before"), ("talk", "before")]
    assert brains[0].say(asked) == brains[1].say(asked) == ["cats", "went", "talked"]


def test_held_out_words_are_never_heard():
    for final in (False, True):
        lessons, unheard = split(load_forms(), final)
        assert unheard and not {e.base for e, _ in lessons} & {e.base for e in unheard}
    assert not {e.base for e in split(load_forms(), True)[1]} & {e.base for e in split(load_forms(), False)[1]}


def test_what_counts_as_an_exception():
    assert is_exception(Example("go", "before", "went")) and is_exception(Example("mouse", "many", "mice"))
    assert not is_exception(Example("visit", "before", "visited")) and not is_exception(Example("stop", "before", "stopped"))
    assert by_rule("try", "before") == "tried" and by_rule("nice", "most") == "nicest"


def test_other_forms_of_known_words_are_understood_in_conversation(talk):
    assert talk.say("i see apples and bells .").text == "i see the apple . i see the bell ."
    assert talk.say("are the apples hot ?").text == "no , the apple is cold ."
    assert "bell" in talk.say("i touched the bell .").text and talk.scene == ["apple", "bell"]
    assert talk.say("which one is the loudest ?").text == "it is the bell ."
    talk.say("a blick is cold and hard .")
    assert talk.say("are the blicks soft ?").text == "no , the blick is hard ."


def test_comparing_is_not_mistaken_for_asking(talk):
    assert talk.listener.plain(["is", "the", "bell", "glimmier"]) == ["is", "the", "bell", "glimmier"]
    assert talk.listener.plain("are you sure the bell is loud ?".split()) == "are you sure the bell is loud ?".split()


def test_word_forms_survive_saving(talk, tmp_path):
    talk.save(tmp_path / "talk.npz")
    loaded = Conversation.load(tmp_path / "talk.npz")
    asked = [("wug", "many"), ("go", "before"), ("zib", "who does")]
    assert loaded.listener.forms.say(asked) == talk.listener.forms.say(asked)
