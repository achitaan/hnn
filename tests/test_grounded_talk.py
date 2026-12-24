"""The grounded brain answers in words."""

import numpy as np
import pytest

from neurogenesis.conversation.lessons import LESSONS
from neurogenesis.grounding.brain import GroundedBrain
from neurogenesis.grounding.senses import MOVE, WHERE
from neurogenesis.grounding.talk import NOT, NUMBER, ORDER, Talk, group_cells
from neurogenesis.grounding.talk_benchmark import KINDS_ASKED, Interviewer, true_of
from neurogenesis.grounding.talking_lessons import ALL_KINDS, ALL_PARTS, ANSWERS, ASKED, DEV_ASKED, FINAL_ASKED, talking_lessons
from neurogenesis.grounding.voice import Voice
from neurogenesis.world.everyday_things import KINDS
from neurogenesis.world.everyday_world import ADJECTIVES, EverydayWorld

# The practice frames of the shared language test (neurogenesis/language_test, on the branch of its own pull request)
SHARED = (
    "which one is {q} ?", "show me the one that is {q} .", "which one is not {q} ?", "find the one that is not {q} .", "which one is {q} and also {q2} ?",
    "the one that is {q} , what is it called ?", "i want the thing that is {q} .", "is it true that {A} is not {q} ?", "which one comes {p} ?",
    "which one does the {doing} ?", "which one gets {done} ?", "are all of them {q} ?", "how many of them are {q} ?", "tell me about {A} .", "what is {A} like ?",
)


@pytest.fixture(scope="module")
def talk():
    brain = GroundedBrain(EverydayWorld(3), 3).grow_up(share=0.3)
    return Talk(brain, 3).learn(1200, 1500, 1500)


def test_test_wordings_are_not_in_the_lessons():
    lessons = {f for group in ASKED.values() for f in group}
    old = {f for group in LESSONS.values() for f in group}
    for forms in (DEV_ASKED, FINAL_ASKED):
        for form in (f for group in forms.values() for f in group):
            assert form not in lessons and form.replace("{A}", "{r}") not in lessons | old
    assert not {f for g in DEV_ASKED.values() for f in g} & {f for g in FINAL_ASKED.values() for f in g}
    assert not lessons & {form.replace("{A}", r) for form in SHARED for r in ("{A}", "{r}")}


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
    asks = Interviewer(EverydayWorld(2), DEV_ASKED)
    for kind in KINDS_ASKED:
        _, sentences, check = asks.ask(kind)
        assert sentences and "{" not in " ".join(sentences)
        assert not check("i do not know .") and not check("")


def test_nothing_breaks_dales_law(talk):
    assert talk.ear.wants.net.verify_dales_law() and talk.ear.plays.net.verify_dales_law()
    assert talk.voice.next.net.verify_dales_law() and talk.asks_for.net.verify_dales_law()
    assert set(ADJECTIVES) >= talk.doubtful
