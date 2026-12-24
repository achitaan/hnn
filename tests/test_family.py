"""Tests for learning to speak from a parent."""

import numpy as np
import pytest

from neurogenesis.family.benchmark import raise_child
from neurogenesis.family.english import (
    KEPT_BACK_PAST, MADE_UP, NOUNS, VERBS, Happening, Home, Mention, is_kept_back, past, plural, say_it, spell,
)
from neurogenesis.family.judge import surprise
from neurogenesis.family.parent import Child, Parent, going_on
from neurogenesis.family.speaker import Speaker

SHE, BRAIN, PARENT = Mention("she"), Mention("brain"), Mention("parent")


@pytest.mark.parametrize("happening, words", [
    (Happening(SHE, "go", when="past", timed=True), "she went yesterday ."),
    (Happening(SHE, "eat", Mention("egg", known=False), when="always"), "she eats an egg ."),
    (Happening(SHE, "eat", Mention("egg", known=False, quality="big"), when="past", form="ask"), "did she eat a big egg ?"),
    (Happening(Mention("child", many=True), "cry", when="now", form="deny"), "the children are not crying ."),
    (Happening(BRAIN, "drink", Mention("water", known=False)), "you are drinking some water ."),
    (Happening(PARENT, "make", Mention("soup"), when="later"), "i will make the soup ."),
    (Happening(SHE, "find", Mention("coin"), when="always", form="ask_what"), "what does she find ?"),
    (Happening(Mention("mouse", many=True), what=Mention("box"), place="in", when="past"), "the mice were in the box ."),
])
def test_the_parent_speaks_correct_english(happening, words):
    assert " ".join(say_it(happening)) == words


def test_i_and_you_depend_on_who_speaks():
    h = Happening(BRAIN, like="cold")
    assert " ".join(say_it(h, "parent")) == "you are cold ." and " ".join(say_it(h, "brain")) == "i am cold ."


def test_spelling():
    assert [spell(v, "-ing") for v in ("make", "swim", "see", "play", "drop", "cry")] == ["making", "swimming", "seeing", "playing", "dropping", "crying"]
    assert [spell(v, "-s") for v in ("cry", "catch", "go", "play")] == ["cries", "catches", "goes", "plays"]
    assert [spell(v, "-ed") for v in ("cry", "bake", "hug", "blick")] == ["cried", "baked", "hugged", "blicked"]
    assert past("go") == "went" and plural("foot") == "feet"


def test_forms_kept_back_for_testing_are_never_heard():
    assert not MADE_UP & {*VERBS, *NOUNS}
    for way in ("shown", "corrected"):
        child = Child(3, way, alike=True)
        for _ in range(60):
            x = child.exchange()
            assert not is_kept_back(x.meant)
            assert not {past(v) for v in KEPT_BACK_PAST} & {*x.words}


def test_the_parent_understands_and_corrects():
    went, sleeps = Happening(BRAIN, "go", when="past"), Happening(SHE, "sleep")
    x = Parent(np.random.default_rng(0)).answers("i goed .".split(), went, [sleeps, went])
    assert x.meant == went
    assert str(x) == "brain: i goed .\nparent: you goed ? yes , you went ."


def test_the_parent_answers_what_is_asked_properly():
    h = Happening(SHE, "eat", Mention("egg"), when="past", form="ask")
    x = Parent(np.random.default_rng(0)).answers(say_it(h, "brain"), h, [h])
    assert x.words in (("she", "ate", "the", "egg", "."), ("she", "did", "not", "eat", "the", "egg", "."))


def test_it_overdoes_a_rule_and_drops_that_after_hearing_the_right_form():
    speaker = Speaker(0)
    for _ in range(6):
        for v in ("walk", "jump", "play", "laugh", "talk"):
            h = Happening(SHE, v, when="past")
            speaker.hear(say_it(h), h)
    went = Happening(SHE, "go", when="past")
    assert speaker.say(went) == ["she", "goed", "."]
    assert speaker.say(Happening(SHE, "blick", when="past")) == ["she", "blicked", "."]
    for v in ("walk", "jump", "play", "laugh"):
        for h in (went, Happening(SHE, v, when="past")):
            speaker.hear(say_it(h), h)
    assert speaker.say(went) == ["she", "went", "."]
    assert speaker.say(Happening(SHE, "blick", when="past")) == ["she", "blicked", "."]


def test_a_child_learns_and_is_repeatable():
    (row, _), (again, _) = (raise_child((2, "shown", False, (20, 200), None)) for _ in range(2))
    assert row == again
    assert row["curve"]["200"]["statements"] > row["curve"]["20"]["statements"]


def test_it_can_tell_which_sentence_sounds_right():
    child = Child(1, "shown")
    for _ in range(400):
        child.exchange()
    for good, bad in (("the box is not red .", "the box not is red ."), ("is the dog cold ?", "is cold the dog ?")):
        assert surprise(child.speaker, good) < surprise(child.speaker, bad)


def test_things_that_are_alike_differ_in_one_respect():
    home, rng = Home(1), np.random.default_rng(1)
    for _ in range(20):
        things = going_on(home, rng, alike=True)
        assert len({(h.does, h.who.noun) for h in things}) == 1
