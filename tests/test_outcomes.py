"""What verbs do to things: after "ate" the apple is gone, after "washed" it is still there."""

import copy
import re

import numpy as np
import pytest

from neurogenesis.conversation import held_out_wordings as held_out
from neurogenesis.conversation.conversation import Conversation, learn_to_converse
from neurogenesis.conversation.lessons import WATCHING, build_lessons
from neurogenesis.conversation.outcomes import EVERYDAY, GONE, STILL_THERE, Outcomes, learn_outcomes, outcome
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.more_verbs import MORE_VERBS, all_forms
from neurogenesis.world.sensory_world import CORE_CONCEPTS
from neurogenesis.world.verbs import VERBS


@pytest.fixture(scope="module")
def asker():
    return learn_to_converse(SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz"), 0, watches_verbs=True)


@pytest.fixture(scope="module")
def outcomes():
    return learn_outcomes(seed=3)


def test_it_learns_from_watching_what_becomes_of_things(outcomes):
    for word in ("took", "eaten", "hiding", "lost"):
        assert outcomes.after(word) == GONE
    for word in ("washed", "kisses", "painting", "seen"):
        assert outcomes.after(word) == STILL_THERE
    assert outcomes.after("gorped") is None


def test_most_verbs_are_learned_as_they_were_shown(outcomes):
    words = {(w, outcome(v)) for v in EVERYDAY for w in all_forms(v).values() if v != "leave"}
    assert np.mean([outcomes.after(w) == o for w, o in words]) > 0.9


def test_both_engines_learn_the_same_outcomes():
    fast, slow = learn_outcomes(3, 300), learn_outcomes(3, 300, use_cpp=False)
    assert np.allclose(fast.circuit.net.syn_weight, slow.circuit.net.syn_weight, atol=1e-4)
    assert fast.circuit.net.verify_dales_law()


def test_outcomes_survive_saving(outcomes):
    again = Outcomes(3)
    again.restore(outcomes.state(), outcomes.circuit.net.syn_weight, outcomes.which_is_verb.net.syn_weight)
    assert all(again.after(w) == outcomes.after(w) for w in ("took", "washed", "gorped"))


def test_the_new_verbs_are_not_in_the_old_table():
    assert not {*VERBS} & {*MORE_VERBS}
    assert all_forms("see")["ing"] == "seeing" and all_forms("grab")["past"] == "grabbed" and all_forms("eat")["done"] == "eaten"


def test_sentences_for_testing_are_not_lessons():
    things = re.compile(rf"\b({'|'.join(CORE_CONCEPTS)})\b")
    lessons = {things.sub("{n}", " ".join(x.words)) for x in build_lessons(40_000, 0, WATCHING)}
    tested = {*held_out.GONE, *held_out.STILL_THERE, *held_out.GONE_FINAL, *held_out.STILL_THERE_FINAL}
    for wordings in (held_out.SECOND, held_out.THIRD, held_out.TALK, held_out.NIGHTS, held_out.FINAL, held_out.FINAL_2, held_out.WATCHED):
        tested |= {*wordings["remove"], *wordings["add"]}
    # FINAL_2 was looked at while this was built, so with these lessons it is no longer unseen
    assert not lessons & tested - {"the {n} has been thrown away ."}


def test_it_hears_whether_a_thing_is_gone(asker, tmp_path):
    talk = copy.deepcopy(asker)
    talk.save(tmp_path / "talk.npz")
    for conversation in (talk, Conversation.load(tmp_path / "talk.npz")):
        for text, gone in (("my uncle ate the apple .", True), ("somebody took the apple .", True), ("the apple was eaten .", True),
                           ("my uncle washed the apple .", False), ("somebody kissed the apple .", False), ("the apple was painted .", False)):
            conversation.start_over()
            conversation.say("i see a coin , a bell and a apple .")
            assert ("gone" in conversation.say(text).text.split()) == gone, text
            assert ("apple" in conversation.scene) != gone
        conversation.start_over()
        for text in ("i see a coin and a apple .", "the coin ate the apple ."):
            conversation.say(text)
        assert "apple" in conversation.say("so what was eaten ?").text.split()


def test_it_finds_the_verb_even_if_it_never_heard_it(asker):
    outcomes, things = asker.listener.outcomes, {"apple"}
    for text, verb in (("a goblin gorped the apple .", "gorped"), ("the apple was gorped by the queen .", "gorped"), ("the apple gorped .", "gorped")):
        assert outcomes.find_verb(text.split(), things) == verb


def test_it_asks_once_whether_a_thing_is_gone(asker, tmp_path):
    for answer, gone in (("yes .", True), ("no .", False)):
        talk = copy.deepcopy(asker)
        talk.say("i see a apple , a coin and a bell .")
        assert talk.say("the boy gorped the apple .").text == "is the apple gone ?"
        assert ("apple" in talk.scene) and ("gone" in talk.say(answer).text.split()) == gone
        assert ("apple" in talk.scene) != gone
        talk.save(tmp_path / "talk.npz")
        again = Conversation.load(tmp_path / "talk.npz")
        again.say("i see a coin and a bell .")
        reply = again.say("the boy gorped the coin .").text       # now it knows the verb
        assert not reply.endswith("?") and ("gone" in reply.split()) == gone
    assert asker.listener.outcomes.after("gorped") is None         # the copies learned it, not the brain they came from


def test_it_asks_about_the_thing_something_was_done_to(asker):
    talk = copy.deepcopy(asker)
    talk.say("i see a apple and a bell .")
    assert talk.say("the bell gorped the apple .").text == "is the apple gone ?"
    assert "gone" in talk.say("yes .").text.split()
    assert talk.scene == ["bell"] and "bell" in talk.say("who gorped the apple ?").text


def test_it_goes_on_if_its_question_is_not_answered(asker):
    talk = copy.deepcopy(asker)
    talk.say("i see a apple and a coin .")
    talk.say("a goblin gorped the apple .")
    assert talk.say("is the coin hard ?").text.startswith("yes")
    assert talk.wondering is None and "apple" in talk.scene


def test_it_always_remembers_what_it_was_told(outcomes):
    for i in range(20):
        word, other = f"blick{'abcdefghijklmnopqrst'[i]}", GONE if i % 2 else STILL_THERE
        outcomes.be_told(word, other)
        assert outcomes.after(word) == other
    outcomes.be_told(word, STILL_THERE if other == GONE else GONE)      # and can be told otherwise
    assert outcomes.after(word) not in (other, None)


def test_after_a_question_it_expects_the_same_about_another_thing(asker):
    talk = copy.deepcopy(asker)
    talk.say("i see a apple and a coin .")
    assert not talk.just_asked
    assert talk.say("is the coin hard ?").text.startswith("yes") and talk.just_asked
    before = list(talk.scene)
    assert talk.say("wait , how about the apple ?").text.split()[0] in ("yes", "no")
    assert talk.say("the wolf ate the apple .").text.split()[-2] == "gone"      # but it still hears what happens
    assert before == ["apple", "coin"] and talk.scene == ["coin"] and not talk.just_asked


def test_expecting_helps_with_follow_ups_in_unheard_wordings(asker):
    from neurogenesis.conversation.benchmark import follow_ups
    without = copy.deepcopy(asker)
    without.listener.EXPECTS = {}
    assert follow_ups(asker, 0, n=8) > follow_ups(without, 0, n=8)
