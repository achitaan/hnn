"""Short-lived prompts in multi-skill conversations and the replies benchmarks may supply."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from neurogenesis.conversation.benchmark import WORDINGS, _Bookkeeper, hold
from neurogenesis.conversation.conversation import NEW, REPLIES, Reply, _Question
from neurogenesis.conversation.lessons import ADD, DESCRIBE, REALLY, THING
from neurogenesis.conversation.outcomes import GONE, STILL_THERE
from neurogenesis.mind.mind import Mind


def _turn(kind):
    book = _Bookkeeper(0, *WORDINGS["lesson"])
    book.scene = ["apple", "bell", "coin"]
    book.pick = lambda options: options[0]
    book.new_word = lambda: "glimmy"
    return book.next(kind)


@pytest.mark.parametrize("kind, question, right, wrong", [
    ("remove", "Is the apple gone?", "okay , the apple is gone .",
     ("what does gone mean ?", "is the bell gone ?", "is the apple hot ?", "is the apple gone ? why ?")),
    ("puzzle", "What does glimmy mean?", "yes , the apple is red .",
     ("is the apple gone ?", "what does flimmy mean ?", "what does glimmy do ?", "what does glimmy mean ? why ?")),
])
def test_only_answer_the_clarification_about_the_right_word_or_thing(kind, question, right, wrong):
    turn = _turn(kind)
    for other in wrong:
        say = Mock(side_effect=[other])
        assert hold(say, [turn]) == [(turn.kind, False)]
        say.assert_called_once_with(turn.text)
    say = Mock(side_effect=[question, right])
    assert hold(say, [turn]) == [(turn.kind, True)]
    assert [call.args[0] for call in say.call_args_list] == [turn.text, turn.answer]


@pytest.fixture
def mind():
    # Exercise the real dispatch, correction and scene changes without training a new brain.
    model = SimpleNamespace(notebook=None, consequences=None, sensory_brain=SimpleNamespace(noun_word_to_slot={"apple": 0}))
    listener = SimpleNamespace(own_name=str, plain=list, sort_of=lambda w: None, heard_as=str, little=set(),
                               understand=Mock(return_value=(REALLY, [], [])), compare=Mock(), outcomes=Mock())
    mind = Mind(model, listener)
    mind._speak = lambda kind, thing: REPLIES[kind].format(n=thing)
    mind.scene = ["apple"]
    mind.question = _Question(DESCRIBE)
    mind.just_asked = True
    mind.wondering = ("apple", "gorped")
    return mind


@pytest.mark.parametrize("handler", ["recall", "skill", "settled"])
def test_an_intervening_answer_consumes_the_prompt(mind, handler):
    if handler == "recall":
        mind._remember = lambda words: "okay" if words[0] == "pause" else None
    elif handler == "skill":
        mind._pick_up = lambda words: "okay" if words[0] == "pause" else None
    else:
        mind._settle = lambda words: Reply("okay", "settled") if words[0] == "pause" else None
    assert mind.say("pause .").text == "okay"
    assert not mind.just_asked and mind.wondering is None
    assert mind.question.kind == DESCRIBE
    mind.say("yes .")
    assert mind.listener.understand.call_args.args[2] is None
    mind.listener.outcomes.be_told.assert_not_called()
    assert mind.scene == ["apple"]


def test_a_prompt_is_for_one_sentence_even_in_a_longer_utterance(mind):
    mind._remember = lambda words: "okay" if words[0] == "pause" else None
    mind.say("pause . yes .")
    assert mind.listener.understand.call_args.args[2] is None
    mind.listener.outcomes.be_told.assert_not_called()
    assert mind.scene == ["apple"]


def test_a_prompt_can_be_asked_and_answered_in_the_same_utterance(mind):
    mind.just_asked, mind.wondering = False, None
    mind.listener.understand.side_effect = lambda words, *_: (ADD, [THING], []) if words[0] == "apple" else (REALLY, [], [])
    mind.listener.outcomes.find_verb.return_value = "gorped"
    mind.listener.outcomes.after.return_value = None
    mind.listener._sort = lambda w: NEW
    assert mind.say("apple gorped . yes .").text == "is the apple gone ? okay , the apple is gone ."
    mind.listener.outcomes.be_told.assert_called_once_with("gorped", GONE)
    assert not mind.scene


@pytest.mark.parametrize("answer, outcome", [("yes", GONE), ("no", STILL_THERE)])
@pytest.mark.parametrize("corrected", [False, True])
def test_a_direct_or_corrected_reply_can_still_answer_the_prompt(mind, answer, outcome, corrected):
    if corrected:
        mind._remember = lambda words: "okay" if words[0] == "pause" else None
        mind.say("pause .")
        answer = "in other words , " + answer
    mind.say(answer + " .")
    assert mind.listener.understand.call_args.args[2] == ["apple"]
    mind.listener.outcomes.be_told.assert_called_once_with("gorped", outcome)
    assert mind.scene == ([] if outcome == GONE else ["apple"])
    assert not mind.just_asked and mind.wondering is None
