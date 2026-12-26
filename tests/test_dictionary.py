"""Tests for the dictionary: a book outside the brain."""

import copy
import gzip
import json

import pytest

from neurogenesis.language.dictionary import Dictionary, Sense
from neurogenesis.language.meaning_benchmark import NONE, _judge, _questions

OPPOSITE = {"cold": "hot", "hot": "cold", "wet": "dry", "dry": "wet", "red": None, "loud": "quiet", "quiet": "loud"}


def test_without_a_sensory_quality_the_only_good_reply_is_to_ask():
    from neurogenesis.conversation.benchmark import WORDINGS, _Bookkeeper

    questions = _questions("blicket", NONE, _Bookkeeper(1, *WORDINGS["second"]))
    assert [q[0] for q in questions] == ["yes", "no", "which"]
    for kind, scene, _, right in questions:
        assert right is None
        assert _judge("What does blicket mean?", kind, right, "blicket") == "asked"
        for reply in ("yes .", "no .", *scene, "what does another mean ?", "what does blicket mean ? why ?"):
            assert _judge(reply, kind, right, "blicket") == "wrong"


def test_only_score_the_answer_after_a_complete_explanation():
    assert _judge("I think moist means wet. Yes, it is.", "yes", "yes", "moist") == "right"
    assert _judge("it is the apple .", "which", "apple", "moist") == "right"
    assert _judge("what does moist mean ?", "which", "apple", "moist") == "asked"
    for reply in ("i think", "i think moist means wet", "i think red means apple . apple .",
                  "is it the apple ?", "not the apple .", "apple or bell ."):
        assert _judge(reply, "which", "apple", "moist") == "wrong"


@pytest.fixture(scope="module")
def book():
    return Dictionary()


def test_a_word_is_found_in_any_of_its_forms_and_the_page_is_remembered(book):
    assert book.entry("chairs") == "chair" and book.entry("berries") == "berry"
    assert book.look_up("chairs")[0].kind == "n" and "chair" in book.opened
    assert book.look_up("blicket") == []


def test_it_gives_the_known_quality_a_word_means_or_nothing(book):
    assert [book.quality(w, OPPOSITE) for w in ("scarlet", "arctic", "moist", "noisy")] == ["red", "cold", "wet", "loud"]
    assert [book.quality(w, OPPOSITE) for w in ("expensive", "blicket")] == [None, None]
    assert book.quality("arctic", {"red": None}) is None


def test_what_a_definition_denies_is_not_meant():
    votes = Dictionary._pointed_to
    assert votes([Sense("a", [], [], [], [], "free of wet or moist parts")], "a", OPPOSITE) is None
    assert votes([Sense("a", [], [], ["wet"], [], "")], "a", OPPOSITE) == "dry"


def test_sentences_that_make_sense_fit_better(book):
    for good, bad in (("a hammer is a tool .", "a cloud is a tool ."), ("you sleep in a bed .", "you sleep in a spoon .")):
        assert book.fits(good.split()) > book.fits(bad.split())
    assert book.fits("the of .".split()) == 0.0


def test_copying_a_brain_does_not_copy_the_book(book):
    assert copy.deepcopy([book])[0] is book


def test_no_distinctive_words_give_no_evidence(tmp_path):
    path = tmp_path / "small.json.gz"
    with gzip.open(path, "wt") as stream:
        json.dump({"words": {
            "red": [Sense("a", ["scarlet"], [], [], [], "")],
            "scarlet": [Sense("a", ["red"], [], [], [], "")],
        }}, stream)
    assert Dictionary(path).fits(["red", "scarlet"]) == 0.0


def test_dictionary_has_no_word_order_evidence(book):
    words = "apple red leaf tree fruit garden plant".split()
    # The language scorer uses exact ties on pairs of sentences.
    assert book.fits(words) == book.fits(words[::-1])
