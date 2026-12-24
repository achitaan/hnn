"""Who did what to whom, as told in a conversation."""

from pathlib import Path

import numpy as np
import pytest

from neurogenesis.conversation.conversation import PLAN, REPLIES, Conversation, Listener
from neurogenesis.conversation.events import (
    ASKED, ASKS_DOER, ASKS_DONE_TO, DOABLE, EVENT, OTHER, TOLD, EventListener, build_event_lessons, learn_events,
)
from neurogenesis.conversation.events_benchmark import DEV, FINAL, SECOND, THIRD
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import CORE_CONCEPTS
from neurogenesis.world.verbs import VERBS, forms

CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "gpt_latest.npz"


@pytest.fixture(scope="module")
def ear():
    return learn_events(CORE_CONCEPTS, 0)


def test_forms_of_verbs():
    assert forms("eat") == {"plain": "eat", "s": "eats", "ing": "eating", "past": "ate", "done": "eaten"}
    assert (forms("carry")["s"], forms("hug")["ing"], forms("bite")["ing"], forms("gorp")["done"]) == ("carries", "hugging", "biting", "gorped")
    assert all(len(set(forms(v)) & {"s", "ing", "done"}) == 3 for v in VERBS)


def test_who_does_it_in_active_and_passive(ear):
    for text, doer in (
        ("the coin gorps the bell .", "coin"), ("the bell is gorped by the coin .", "coin"),
        ("the bell gorped the coin .", "bell"), ("the coin was eaten by the bell .", "bell"),
    ):
        assert ear.wants_what(text.split()) == EVENT
        assert ear.understand(text.split()).doer == doer
    assert ear.understand("the bell is loud .".split()) is None


def test_which_one_a_question_asks_for(ear):
    told = [ear.understand(t.split()) for t in ("the coin gorps the bell .", "the rock is licked by the lemon .")]
    for text, wanted, one in (
        ("what gorped the bell ?", ASKS_DOER, "coin"), ("what was gorped ?", ASKS_DONE_TO, "bell"),
        ("what did the licking ?", ASKS_DOER, "lemon"), ("what does the lemon lick ?", ASKS_DONE_TO, "rock"),
    ):
        assert ear.wants_what(text.split()) == wanted
        assert ear.answer(text.split(), wanted, told) == one
    assert ear.answer("what was kicked ?".split(), ASKS_DONE_TO, told) is None
    assert ear.wants_what("the apple is red .".split()) == OTHER


def test_a_told_event_reminds_it_of_the_question(ear):
    told = [ear.understand("the coin gorps the bell .".split())]
    for text, wanted in (
        ("name whichever got gorped .", ASKS_DONE_TO), ("the bell was gorped by what ?", ASKS_DOER), ("the coin gorped what ?", ASKS_DONE_TO),
    ):
        assert ear.wants_what(text.split(), told) == wanted
    assert ear.wants_what("the bell is loud .".split(), told) == OTHER


def test_test_wordings_are_not_in_the_lessons():
    lessons = {w for d in (TOLD, ASKED) for ws in d.values() for w in ws}
    sets = [{w for ws in d.values() for w in ws} for d in (DEV, SECOND, THIRD, FINAL)]
    assert not lessons & set.union(*sets)
    assert not sets[3] & (sets[0] | sets[1] | sets[2])


def test_lessons_are_as_seen():
    for x in build_event_lessons(60, 3):
        assert x.looked_at in x.told
        assert {p.word for p in x.seen.who} >= {w for w in x.told if w in CORE_CONCEPTS}
    assert len(DOABLE) > 40


def test_in_conversation_and_after_saving(ear, tmp_path):
    model = SpikingCorticalTransformer.load_checkpoint(CHECKPOINT)
    for name, sentence in REPLIES.items():
        model.learn_reply(sentence, PLAN[name])
    talk = Conversation(model, Listener(model, 0), ear)
    talk.save(tmp_path / "brain.npz")
    for t in (talk, Conversation.load(tmp_path / "brain.npz")):
        t.start_over()
        t.happened = [t.events.understand("the coin gorps the bell .".split())]
        assert "bell" in t._about_events("what was gorped ?".split(), False)[0].split()
        assert "coin" in t._about_events("what did the gorping ?".split(), False)[0].split()
        assert t._about_events("what does the bell feel like ?".split(), False) is None


def test_both_backends_agree():
    lessons, other = build_event_lessons(48, 1), [["the", "bell", "is", "loud", "."]] * 8
    weights = []
    for use_cpp in (True, False):
        learner = EventListener(CORE_CONCEPTS, 1, use_cpp)
        learner.learn(lessons, other)
        weights.append(np.concatenate([learner.wants.net.syn_weight, learner.plays.net.syn_weight]))
        assert learner.wants.net.verify_dales_law()
    assert np.allclose(*weights, atol=1e-3)
