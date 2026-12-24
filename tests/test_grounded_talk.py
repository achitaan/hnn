"""The grounded brain answers in words."""

import numpy as np
import pytest

from neurogenesis.grounding.first_lessons import LESSONS
from neurogenesis.grounding.brain import GroundedBrain
from neurogenesis.grounding.saving import load, save
from neurogenesis.grounding.senses import MOVE, WHERE
from neurogenesis.grounding.talk import NOT, NUMBER, ORDER, Talk, group_cells, spelled_out
from neurogenesis.grounding.talk_benchmark import KINDS_ASKED, Interviewer, true_of
from neurogenesis.grounding.talking_lessons import (
    ALL_KINDS, ALL_PARTS, ANSWERS, ASKED, ASKING, DEV_ASKED, DEV_TALKS, FINAL_ASKED, FINAL_TALKS, INSIDE, SHARED_FORMS, _TESTED,
    _alike, talking_lessons,
)
from neurogenesis.grounding.voice import Voice
from neurogenesis.world.everyday_things import KINDS
from neurogenesis.world.everyday_world import ADJECTIVES, EverydayWorld

@pytest.fixture(scope="module")
def talk():
    brain = GroundedBrain(EverydayWorld(3), 3).grow_up(share=0.3)
    return Talk(brain, 3).learn(3000, 1500, 1500)


def test_test_wordings_are_not_in_the_lessons():
    alone = {_alike(f) for group in ASKED.values() for f in group}
    old = {_alike(f).replace("the {n}", "{A}").replace("{w}", "{x}").replace("{m}", "{q}") for group in LESSONS.values() for f in group}
    put_together = {_alike(f"{a} {f}") for a in ASKING for group in INSIDE.values() for f in group}

    def asked(asked):
        return {_alike(f) for group in asked.values() for f in group}

    final = asked(FINAL_ASKED) | {_alike(f) for group in FINAL_TALKS.values() for before, question in group for f in (*before, question)}
    # What is told in the talks for tuning is often as plain as can be ("{A} {does} {B} ."), so only their questions count
    dev = asked(DEV_ASKED)
    assert not (dev | final) & alone
    assert not final & old
    assert not (dev | {_alike(q) for group in DEV_TALKS.values() for _, q in group}) & final
    assert not alone & {_alike(form) for form in SHARED_FORMS}
    assert (dev | final) & put_together <= _TESTED          # those are left out when lessons are put together


def test_lessons_are_well_formed():
    for lesson in talking_lessons(400, 1, list(KINDS)):
        assert len(lesson.words) == len(lesson.parts)
        assert lesson.kind in ALL_KINDS and set(lesson.parts) <= set(ALL_PARTS)


def test_the_voice_learns_every_answer():
    voice = Voice(1)
    assert voice.learn() == 0
    assert voice.say("place", {"<1>": ["dog"], "<2>": ["box"], "<where>": ["in front of"]}) == "the dog is in front of the box ."
    assert voice.say("quality", {"<1>": ["dog"], "<q>": ["red", "hot"]}) == "the dog is red and hot ."
    assert voice.say("count", {"<n>": ["one of them"], "<q>": ["red"]}, one=True) == "one of them is red ."
    assert len(ANSWERS) > 20


def test_words_for_places_numbers_and_not_are_told_apart(talk):
    assert [talk.ear.sort_of(w) for w in ("first", "last", "two", "not", "on", "pushing")] == [ORDER, ORDER, NUMBER, NOT, WHERE, MOVE]
    assert {"in front of", "next to", "on"} <= set(talk.phrases)
    assert "into" in talk.ways and "in front of" not in talk.ways
    assert group_cells(3, 2)[-2] == 1 and group_cells(3, 0)[-2] == 0


def test_it_answers_about_things_it_sees(talk):
    world, right = EverydayWorld(5), []
    for q in ("red", "hot", "wet", "sweet", "loud"):
        a, b = world.thing("dog", [q]), world.thing("ball", but=[q])
        talk.look([a, b])
        right += [talk.say(f"is the dog {q} ?") == f"yes , the dog is {q} .", talk.say(f"is the ball {q} ?") == f"no , the ball is not {q} .",
                  talk.say(f"which one is {q} ?") == "it is the dog ."]
    assert np.mean(right) >= 0.7


def test_what_it_is_told_counts_for_more_than_what_it_sees(talk):
    before = talk.remember()
    world = EverydayWorld(6)
    talk.look([world.thing("spoon", ["cold"])])
    assert talk.say("the spoon is hot now .") == "okay , the spoon is hot ."
    assert talk.say("is the spoon hot ?").startswith("yes")
    talk.say("blick means hot .")
    assert "blick" in talk.lexicon.ids
    talk.forget_since(before)
    assert "blick" not in talk.lexicon.ids


def test_it_imagines_what_it_is_told_and_answers_about_it(talk):
    talk.look([])
    talk.say("the cat pushes the box .")
    assert talk.say("who is pushed ?") == "it is the box ."
    assert talk.say("who is pushing the box ?") == "it is the cat ."


def test_checks_of_answers_about_films():
    world = EverydayWorld(1)
    dog, box = world.thing("dog"), world.thing("box")
    on, push = world.scene(dog, box, place="on"), world.scene(dog, box, verb="push")
    assert true_of(on, "the dog is on the box".split()) and true_of(on, "the box is under the dog".split())
    assert not true_of(on, "the box is on the dog".split()) and not true_of(on, "the dog is pushing the box".split())
    assert true_of(push, "the dog is pushing the box".split()) and not true_of(push, "the box is pushing the dog".split())


def test_every_kind_of_question_can_be_asked_and_wrong_answers_are_wrong():
    asks = Interviewer(EverydayWorld(2), DEV_ASKED, DEV_TALKS)
    for kind in KINDS_ASKED:
        _, sentences, check = asks.ask(kind)
        assert sentences and "{" not in " ".join(sentences)
        assert not check("i do not know .") and not check("")


def test_nothing_breaks_dales_law(talk):
    assert all(m.net.verify_dales_law() for m in talk.ear.wants.members) and all(m.net.verify_dales_law() for m in talk.ear.plays.members)
    assert all(x.net.verify_dales_law() for x in (talk.voice.next, talk.asks_for, talk.takes))
    assert set(ADJECTIVES) >= {q.rstrip("~") for q in talk.doubtful}


def test_who_did_what_that_it_was_told(talk):
    right = []
    for told, asked, name in (
        ("the dog kicks the ball .", "who does the kicking ?", "dog"), ("the ball was kicked by the dog .", "who kicked it ?", "dog"),
        ("the cat gorps the hat .", "who does the gorping ?", "cat"), ("the hat is gorped by the cat .", "which of them is being gorped ?", "hat"),
        ("the dog is on the left , the ball is on the right .", "what is on the right ?", "ball"), ("the cat will push the bus .", "who will be pushed ?", "bus"),
    ):
        talk.start_over()
        talk.say(told)
        right.append(talk.say(asked) == f"it is the {name} .")
    assert np.mean(right) >= 0.8
    talk.start_over()


def test_a_name_used_as_another_word_is_told_apart(talk):
    assert talk.ear.apart("i saw the saw".split()) == ["i", "saw~", "the", "saw"]
    assert talk.ear.apart("the orange dog is orange .".split())[1:] == ["orange~", "dog", "is", "orange~", "."]
    assert talk.ear.apart("the big orange is hot .".split())[2] == "orange"


def test_a_saved_brain_answers_the_same(talk, tmp_path):
    save(talk, tmp_path / "brain.npz")
    again = load(tmp_path / "brain.npz")
    world = EverydayWorld(8)
    films = [world.scene(world.thing("dog"), world.thing("ball"), verb="push"), world.scene(world.thing("cat"), world.thing("box"), place="on")]
    for film in films:
        for t in (talk, again):
            t.watch(film)
        for question in ("what happens ?", "who is pushing the ball ?", "where is the cat ?", "is the dog hot ?", "how does the box feel ?", "which one is red ?",
                         "wug means soft .", "is the cat wug ?", "a dax is hot and big .", "is the dax hot ?", "the cat gorps the dax .", "who is gorped ?"):
            assert talk.say(question) == again.say(question)
            assert talk.understood == again.understood
    talk.start_over()


def test_not_turns_a_question_around_or_does_not(talk):
    thing = EverydayWorld(6).thing("dog", ["hot"])

    def says(*sentences):
        talk.look([thing])
        return [talk.say(x) for x in sentences][-1]

    assert says("is the dog hot ?") == "yes , the dog is hot ."
    assert says("isn't the dog hot ?") == "yes , the dog is hot ."
    assert says("so the dog is not hot ?") == "no , the dog is hot ."
    assert says("is it false that the dog is hot ?") == "no , the dog is hot ."


def test_it_gives_its_own_view_of_what_somebody_claims(talk):
    talk.look([EverydayWorld(6).thing("dog", ["hot"])])
    talk.say("they say the dog is cold .")
    assert talk.say("is that true ?") == "no , the dog is not cold ."
    assert talk.say("is the dog hot ?") == "yes , the dog is hot ."


def test_short_forms_are_spelled_out():
    assert spelled_out("Isn't it hot? It's hot, it can't be cold.") == "is not it hot? it is hot, it can not be cold."
