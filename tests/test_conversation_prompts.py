"""Short-lived prompts in multi-skill conversations and the replies benchmarks may supply."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from neurogenesis.conversation.benchmark import WORDINGS, _Bookkeeper, hold
from neurogenesis.conversation.conversation import NEW, REPLIES, Reply, _Question
from neurogenesis.conversation.lessons import ADD, DESCRIBE, REALLY, THING
from neurogenesis.conversation.outcomes import GONE, STILL_THERE
from neurogenesis.family.talk import Talk
from neurogenesis.library.looking_up import LookingUp
from neurogenesis.mind.mind import Mind
from neurogenesis.photos.asking import OTHER, SAY, PhotoTalk
from neurogenesis.speaking.recount import Telling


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


def _wrapped(mind, handler):
    if handler == "photo":
        photos = mind.photos = object.__new__(PhotoTalk)
        photos.fits, photos._passed_on = True, False
        photos._wants = lambda _, words: (SAY if words[0] == "pause" else OTHER, [])
        photos._may_mean_photo = lambda *_: False
        photos._respond = lambda *_: "okay"
        return mind
    if handler == "recount":
        telling = Telling(mind, None, None)
        telling.asked_for = lambda words: "all"
        telling.recount = lambda *_: ["okay"]
        return telling
    talk = Talk(mind, SimpleNamespace(seed=0))
    talk._about_events = lambda words: "okay" if words[0] == "pause" else None
    if handler == "lookup":
        lookup = LookingUp(talk, SimpleNamespace(is_at_large=lambda _: True), None)
        lookup.find_out = lambda _: None
        return lookup
    return talk


@pytest.mark.parametrize("handler", ["photo", "story", "lookup", "recount"])
@pytest.mark.parametrize("corrected", [False, True])
def test_a_wrapper_can_answer_instead_of_the_conversation(mind, handler, corrected):
    _wrapped(mind, handler).say("pause .")
    assert not mind.just_asked and mind.wondering is None
    mind.say("in other words , yes ." if corrected else "yes .")
    assert mind.scene == ([] if corrected else ["apple"])
    assert mind.listener.outcomes.be_told.call_count == int(corrected)


@pytest.mark.parametrize("handler", ["photo", "story"])
@pytest.mark.parametrize("first", [False, True])
def test_a_wrapper_consumes_the_prompt_in_sentence_order(mind, handler, first):
    _wrapped(mind, handler).say("pause . yes ." if first else "yes . pause .")
    assert mind.scene == (["apple"] if first else [])


@pytest.mark.parametrize("handler", ["photo", "story", "lookup", "recount"])
@pytest.mark.parametrize("corrected", [False, True])
def test_another_skill_consumes_a_guess_but_a_correction_can_restore_it(mind, handler, corrected):
    from neurogenesis.mind.readings import Guess

    mind.just_asked, mind.wondering = False, None
    mind.gist = Mock()
    mind._choose = lambda words: None
    mind._around = lambda words: False
    mind._take_for = Mock(return_value=Reply("that is what you meant", DESCRIBE))
    mind.guess = Guess(["show", "apple"], [DESCRIBE])
    _wrapped(mind, handler).say("pause .")
    assert mind.guess is None
    mind.say("in other words , yes ." if corrected else "yes .")
    if corrected:
        mind._take_for.assert_called_once_with(DESCRIBE, ["show", "apple"])
        mind.gist.be_told.assert_called_once()
    else:
        mind._take_for.assert_not_called()
        mind.gist.be_told.assert_not_called()


def test_a_direct_answer_can_still_confirm_a_guess(mind):
    from neurogenesis.mind.readings import Guess

    mind.gist = Mock()
    mind._around = lambda words: False
    mind._take_for = Mock(return_value=Reply("that is what you meant", DESCRIBE))
    mind.guess = Guess(["show", "apple"], [DESCRIBE])
    assert mind.say("yes .").text == "that is what you meant"
    mind._take_for.assert_called_once_with(DESCRIBE, ["show", "apple"])
    assert mind.guess is None


@pytest.mark.parametrize("first", [True, False])
def test_events_that_also_change_the_scene_hear_answers_in_order(mind, first):
    # Use the actual event forwarding path. The story concerns a thing in sight.
    talk = Talk(mind, SimpleNamespace(seed=0))
    talk._of_others = lambda words: False
    talk._understand = lambda words: SimpleNamespace(form="say")
    talk._tell = lambda event: "someone moved the apple ."
    mind.takes = lambda text: text.startswith("yes")
    mind.listener.understand.side_effect = lambda words, *_: (ADD if "apple" in words else REALLY, [], [])
    mind._remember = lambda words: "okay" if "apple" in words else None
    talk.say("someone moved the apple . yes ." if first else "yes . someone moved the apple .")
    assert mind.scene == (["apple"] if first else [])
    assert mind.listener.outcomes.be_told.call_count == int(not first)


def test_an_event_already_heard_by_the_conversation_can_ask_a_new_question(mind):
    mind.just_asked, mind.wondering = False, None
    talk = _wrapped(mind, "story")

    def ask(words):
        mind.wondering = ("apple", "gorped")
        return "is the apple gone ?"

    mind._remember = ask
    talk._about_events = lambda words: mind.say(" ".join(words)).text
    assert talk.say("the apple gorped .").text == "is the apple gone ?"
    assert mind.wondering == ("apple", "gorped")


def test_considering_a_story_keeps_the_prompt_until_the_story_is_accepted(mind):
    story = _wrapped(mind, "story")
    assert story.consider("yes .")[1] == [None]
    assert mind.just_asked and mind.wondering == ("apple", "gorped")
    assert story.consider("pause .")[1] == ["okay"]
    assert not mind.just_asked and mind.wondering is None
