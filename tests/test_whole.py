"""The grounded brain and the talking brain as one."""

import copy

import pytest

from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.grounding.brain import GroundedBrain
from neurogenesis.grounding.talk import Talk
from neurogenesis.grounding.whole import Whole
from neurogenesis.language.word_store import WordStore
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.everyday_world import EverydayWorld


@pytest.fixture(scope="module")
def raised():
    words = WordStore()
    words.learn([("scarlet", ("red", "colour")), ("honest", ("truth", "person")), ("wet", ("water",))])
    talking = learn_to_converse(SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz"), seed=42, words=words)
    grounded = Talk(GroundedBrain(EverydayWorld(3), 3).grow_up(share=0.3), 3).learn(3000, 1500, 1500)
    return Whole(talking, grounded), grounded.remember()


@pytest.fixture
def whole(raised):
    brain, before = raised
    brain.talk.forget_since(before)
    brain = copy.deepcopy(brain)
    brain.start_over()
    return brain


def test_the_talking_half_answers_about_what_it_knows(whole):
    whole.say("i see a apple and a bell .")
    assert "bell" in whole.say("which one is loud ?")
    assert not whole.everyday


def test_it_hands_over_with_all_that_was_said(whole):
    whole.say("there is a bell .")
    assert not whole.everyday
    whole.say("the rabbit is on the table .")
    assert whole.everyday
    assert whole.say("what is on the table ?") == "it is the rabbit ."
    assert whole.heard == ["there is a bell .", "the rabbit is on the table ."]
    whole.start_over()
    assert not whole.everyday


def test_people_and_other_uses_of_a_word_are_no_reason_to_hand_over(whole):
    whole.say("there is a apple .")
    whole.say("the baby likes the apple .")
    assert not whole.everyday


def test_a_real_word_is_looked_up_and_otherwise_asked_about(whole):
    world = EverydayWorld(5)
    things = [world.thing("box", ["red"]), world.thing("cat", but=["red"]), world.thing("chair", but=["red"])]
    whole.look(things)
    known = whole.say("which one is red ?")
    whole.look(things)
    assert whole.say("which one is scarlet ?") == f"i think scarlet means red . {known}"
    whole.look(things)
    assert whole.say("which one is honest ?") == "what does honest mean ?"


def test_a_copy_goes_its_own_way(whole):
    whole.say("there is a apple .")
    other = copy.deepcopy(whole)
    other.say("there is a bell .")
    assert len(whole.heard) == 1 and len(whole.conversation.scene) == 1 and len(other.conversation.scene) == 2
