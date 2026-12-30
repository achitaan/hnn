"""Remembering what it was told, on other days and in other conversations."""

import copy

import numpy as np
import pytest

from neurogenesis.family.talk import Talk, raise_speaker
from neurogenesis.mind import held_out_memory
from neurogenesis.mind.benchmark import workshop
from neurogenesis.mind.memory_benchmark import make_life
from neurogenesis.mind.mind import Mind, learn_everything
from neurogenesis.mind.recalling import LESSONS, ago, time_in
from neurogenesis.shared.experience import Diary, Episode, Hearsay, Moment, N_FELT
from neurogenesis.speaking.account import PEOPLE, build_accounts
from neurogenesis.speaking.recount import Recounter, Request, Telling, _evokes, _other_talk
from neurogenesis.speaking.teller import Teller
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import CORE_CONCEPTS

SEED = 3


@pytest.fixture(scope="module")
def raised():
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    mind = learn_everything(model, SEED, workshop=workshop(SEED), play=1500, talks=60)
    for line in ("the pillow is wet now .", "the lemon is not cold .", "i heat the coin .", "the bell kicked the rock .", "my name is sam ."):
        mind.say(line)
    mind.sleep()
    return mind


@pytest.fixture
def mind(raised):
    return copy.deepcopy(raised)


def test_no_held_out_wording_is_in_the_lessons():
    asked = {w for words in (held_out_memory.DEV, held_out_memory.SECOND, held_out_memory.THIRD, held_out_memory.FOURTH, held_out_memory.FINAL) for kind in ("was", "when", "about", "did", "day") for w in words[kind]}
    same = {w.replace("{r}", "the {n}").replace("{s}", "the {n} is {q}").replace("<when>", x) for ways in LESSONS.values() for w in ways for x in ("{when}", "{day}")}
    assert not asked & same


def test_days_are_understood_and_counted():
    assert time_in("was it wet three days ago ?".split()) == (3, ["was", "it", "wet", "<when>", "?"])
    assert time_in("the day before yesterday it rained".split())[0] == 2
    assert time_in("is it wet ?".split())[0] is None
    assert [ago(d) for d in (0, 1, 2)] == ["today", "yesterday", "two days ago"]


def test_what_was_told_counts_the_next_day(mind):
    assert mind.say("is the pillow wet ?").text == "yes , the pillow is wet . you told me yesterday ."
    assert mind.say("is the coin hot ?").text.startswith("yes")
    assert "heat" in mind.say("why is the coin hot ?").text
    assert mind.say("is the lemon cold ?").text.startswith("no")


def test_another_thing_of_the_kind_is_not_the_one_it_was_told_of(mind):
    never_told = copy.deepcopy(mind)
    never_told.forget_told()
    for line in ("i see a pillow and a coin .", "is the pillow wet ?", "is the coin hot ?", "which one is dry ?", "what does the pillow feel like ?"):
        assert mind.say(line).text == never_told.say(line).text


def test_the_last_word_counts_and_the_day_before_is_remembered(mind):
    mind.say("the pillow is dry .")
    mind.sleep()
    assert mind.say("is the pillow wet ?").text.startswith("no")
    assert mind.say("was the pillow wet yesterday ?").text.startswith("no")
    assert mind.say("was the pillow wet two days ago ?").text.startswith("yes")


def test_dated_confirmation_uses_a_past_state_without_changing_it(mind, tmp_path):
    mind.say("the pillow is dry .")
    mind.sleep()
    path = tmp_path / "dated.npz"
    mind.save(path)
    restored = Mind.load(path)
    for m in (mind, restored):
        before = list(m.diary.told)
        assert m.say("two days ago the pillow was still wet , correct ?").text.startswith("yes")
        assert m.say("was the pillow not wet two days ago ?").text.startswith("no")
        assert m.say("was the pillow not wet yesterday ?").text.startswith("yes")
        assert m.say("is the pillow wet ?").text.startswith("no")
        assert m.diary.told == before


def test_date_question_can_carry_over_to_the_next_clause(mind, monkeypatch):
    mind.say("the pillow is dry .")
    mind.sleep()
    words = "what happened two days ago ? was the pillow still wet then ?".split()
    assert mind._asks_about_then(words)
    assert mind._day_meant is None
    # A loose guess can interpret the whole utterance as an action request.
    monkeypatch.setattr(mind, "_settle", lambda _: pytest.fail("treated a dated state as a request"))
    assert mind.say(" ".join(words)).text.startswith("yes")
    assert mind._day_meant == 2


def test_temporal_route_leaves_other_speech_acts_alone(mind):
    for text in ("the bell was loud yesterday .", "was the bell loud ?", "please soak the pillow .",
                 "what did i tell you yesterday ?", "did i tell you yesterday that the bell is loud ?",
                 "what happened yesterday ? dry the pillow ."):
        assert not mind._asks_about_then(text.split()), text


def test_historical_report_survives_later_changes_but_not_removal(mind):
    mind.say("the pillow is dry .")
    assert [t.what for t in mind._still_so("pillow", when=1)] == [("wet",)]
    assert [t.what for t in mind._still_so("pillow")] == [("dry",)]
    mind.diary.told.append(Hearsay(mind.diary.day, mind.diary.talk, "gone", ("the", "pillow", "left", "."), "pillow"))
    mind.start_over()
    mind.sleep()
    assert mind.say("was the pillow wet yesterday ?").text == "i do not know ."
    assert mind.say("was the pillow wet two days ago ?").text.startswith("yes")


def test_who_did_it_days_ago(mind):
    for _ in range(3):
        mind.sleep()
    assert "bell" in mind.say("who kicked the rock ?").text
    assert mind.say("who kicked the lemon ?").text == "i do not know ."


def test_more_events_than_it_keeps_in_mind(mind):
    for thing in ("apple", "honey", "snow", "bread", "mint", "coffee", "ice", "fire", "wood"):
        mind.say(f"the girl kicked the {thing} .")
    assert "girl" in mind.say("who kicked the apple ?").text


def test_when_and_whether_something_was_said(mind):
    assert "yesterday" in mind.say("when did i say that the pillow is wet ?").text
    assert mind.say("did i tell you that the pillow is wet ?").text.startswith("yes")
    assert mind.say("did i tell you that the pillow is hard ?").text.startswith("no")
    assert "sam" in mind.say("what is my name ?").text


def test_what_is_taken_back_is_forgotten(mind):
    mind.say("the apple is wet .")
    mind.say("in other words , the apple is hard .")
    told = [t for t in mind.diary.told if t.about == "apple"]
    assert [t.what for t in told] == [("hard",)]
    mind.say("they say the snow is hot . is that true ?")
    assert not [t for t in mind.diary.told if t.about == "snow"]


def test_hearsay_is_not_learned_as_experience(mind):
    known, lived = mind.model.consequences, len(mind.diary)
    before = known.net.syn_weight.copy() if hasattr(known, "net") else None
    mind.say("the mint is hot .")
    assert len(mind.diary) == lived and mind._learned_from == lived
    if before is not None:
        assert np.array_equal(before, known.net.syn_weight)


def test_saved_and_loaded_through_talk(mind, tmp_path):
    talk = Talk(mind, raise_speaker(0))
    talk.say("the dog ate the bread .")
    talk.sleep()
    talk.save(tmp_path / "brain.npz")
    again = Talk.load(tmp_path / "brain.npz", Mind.load(tmp_path / "brain.npz"))
    assert again.told == talk.told and again.conversation.diary.told == mind.diary.told and again.conversation.diary.day == mind.diary.day
    assert again.say("is the pillow wet ?").text.startswith("yes") and "dog" in again.say("who ate the bread ?").text
    assert again.say("when did i say that the pillow is wet ?").text.startswith("two days ago")


def test_a_diary_keeps_hearsay_apart(tmp_path):
    moment = Moment(np.zeros(N_FELT, np.float32))
    diary = Diary([Episode(moment, "heat", moment, "bench")], [Hearsay(1, 2, "is", ("the", "ice", "is", "wet", "."), "ice", ("wet",))], day=3, talk=4)
    diary.save(tmp_path / "diary.npz")
    again = Diary.load(tmp_path / "diary.npz")
    assert (again.told, again.day, again.talk, len(again)) == (diary.told, 3, 4, 1)
    assert again.only(lambda e: False).told == diary.told and all(isinstance(e, Episode) for e in again)


def test_the_same_life_is_asked_of_every_brain():
    a, b = make_life(1, "DEV"), make_life(1, "DEV")
    assert a.said == b.said and [x[:2] for x in a.asked] == [x[:2] for x in b.asked]


# -- Telling stories of other days (`speaking.recount.Telling`) -------------------------------------
@pytest.fixture(scope="module")
def storyteller(raised):
    teller, request = Teller(_evokes(raised.model), None, SEED), Request(SEED)
    teller.learn(build_accounts(1500, SEED), {*CORE_CONCEPTS, *PEOPLE})
    request.learn(_other_talk(raised, SEED), CORE_CONCEPTS)
    return Telling(Talk(copy.deepcopy(raised), raise_speaker(SEED, 200)), Recounter(teller, SEED), request)


@pytest.fixture
def telling(storyteller):
    return copy.deepcopy(storyteller)


def test_what_was_said_on_other_days_is_not_hidden_by_stories(telling):
    assert telling.say("what did i tell you about the pillow ?").text == "yesterday you told me : the pillow is wet now ."
    assert "yesterday" in telling.say("what happened yesterday ?").text
    said = telling.say("tell me everything .").text            # nothing is here, but it remembers
    assert "pillow" in said and "yesterday" in said
    telling.say("there is a bell .")
    said = telling.say("tell me everything .").text            # now there is something here to tell of
    assert "bell" in said and "yesterday" not in said


def test_who_did_it_on_another_day_is_not_mixed_up(telling):
    telling.say("is the coin hot ?")
    assert [who for who, deed in telling.did["coin"] if deed == "heat"] == ["you"]


def test_the_same_event_told_again_today_is_of_today(telling):
    telling.say("the girl kicked the bell .")
    telling.sleep()
    assert not [c for a in telling.accounts("happened") for c in a.clauses]
    telling.say("the girl kicked the bell .")
    assert [c.does for a in telling.accounts("happened") for c in a.clauses] == ["kick"]


def test_telling_about_a_thing_that_is_here_needs_no_memory(mind):
    """One raised brain in two took "tell me about the bell" for a question about what it was told."""
    from neurogenesis.mind.recalling import ABOUT
    mind.say("i see a coffee and a chili .")
    mind.recaller.sort = lambda shape, possible: ABOUT if ABOUT in possible else "else"
    assert "told me nothing" not in mind.say("tell me about the chili .").text
    assert "told me nothing" not in mind.say("what do you know about the coffee ?").text
    assert "told me nothing" in mind.say("what did i tell you about the chili ?").text
