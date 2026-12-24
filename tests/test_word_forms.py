"""Tests for learning how words change ("wugs", "went")."""

import copy

import numpy as np
import pytest

from neurogenesis.conversation.conversation import Conversation, learn_to_converse
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.word_forms.benchmark import by_rule, is_exception, split
from neurogenesis.word_forms.families import Company, find_past
from neurogenesis.word_forms.lessons import learn_word_forms, load_forms
from neurogenesis.word_forms.spiking_families import find_past_spiking, hearings
from neurogenesis.word_forms.word_forms import Change, Example, WordForms, apply, difference


@pytest.fixture(scope="module")
def forms():
    return learn_word_forms(1)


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
    assert loaded.listener.forms.heard == talk.listener.forms.heard


@pytest.mark.parametrize("way", ["computed", "spiking"])
def test_it_finds_out_from_use_that_went_belongs_to_go(way):
    """In made-up speech where only what stands around the words links them."""
    rng = np.random.default_rng(0)
    past = {"go": "went", "eat": "ate", "see": "saw", "take": "took", "sing": "sang", "fall": "fell", "teach": "taught", "ride": "rode",
            "break": "broke", "come": "came", "draw": "drew", "fly": "flew"}
    regular_ones = "walk jump play wash open pull kick clean".split()
    sentences = []
    for i, verb in enumerate([*past, *regular_ones]):
        for _ in range(150):
            what = f"thing{'abc'[rng.integers(3)]}{chr(97 + i)}"      # what one does it with
            sentences += [f"i want to {verb} {what} now .".split(), f"yesterday she {past.get(verb, verb + 'ed')} {what} again .".split(),
                          f"he is {verb.removesuffix('e')}ing {what} now .".split()]
        sentences += [f"look at the {verb}s there .".split()] * 12
    company = Company(sentences)
    if way == "spiking":
        regular, found = find_past_spiking(company, hearings(sentences, company, 200), 1)
    else:
        regular, found = find_past(company)
    pairs = {(m.base, m.form) for m in found}
    assert set(regular) == {(w, w + "ed") for w in regular_ones}
    assert ("go", "went") in pairs and pairs <= set(past.items()) and len(pairs) >= 6


def test_doing_and_having_done_are_not_leaving(talk):
    for text in ("i was holding the apple .", "she held the apple .", "he is touching the apple ."):
        talk.start_over()
        talk.say("i see a apple and a bell .")
        assert "feels" in talk.say(text).text and "apple" in talk.scene, text
    assert talk.say("he took the apple .").text == "okay , the apple is gone ."


def test_a_bit_is_not_a_bite(talk):
    talk.say("i see a apple .")
    assert talk.say("the apple is a bit hot .").text == "okay , the apple is hot ."


def test_naming_several_of_each(talk):
    for text in ("in the garden there are apples and bells .", "there are bells and cactuses ."):
        talk.start_over()
        talk.say(text)
        assert len(talk.scene) == 2, text


def test_what_changes_is_the_thing_it_knows(talk):
    talk.say("i see a rock .")
    assert talk.say("all of a sudden the rock is hot .").text == "okay , the rock is hot ."


def test_it_understands_forms_it_would_not_say(forms):
    usual = frozenset((w, "many") for w in ("cactus", "glass", "apple"))
    assert [forms.recognise(w, usual) for w in ("cactuses", "glasses", "apples")] == sorted(usual, key=lambda x: ["cactus", "glass", "apple"].index(x[0]))
    assert forms.recognise("cactusing", usual) is None
