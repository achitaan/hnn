"""Understanding what people say in their own words: a second, looser way to listen, and asking when unsure."""

import pytest

from neurogenesis.language.instructions import NOTHING, heard
from neurogenesis.mind import free_talk
from neurogenesis.mind.benchmark import workshop
from neurogenesis.mind.gist import UNHEARD, Hunch, Trust, words_of
from neurogenesis.mind.lessons import HAPPEN, LESSONS, TALK
from neurogenesis.mind.mind import Mind, learn_everything
from neurogenesis.mind.readings import Guess
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer

SEED = 3


@pytest.fixture(scope="module")
def raised():
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    return learn_everything(model, SEED, workshop=workshop(SEED), play=1500, talks=60, listening=250)


@pytest.fixture
def mind(raised):
    raised.start_over()
    raised.say("i see a bell and a pillow .")
    return raised


def forms(wordings):
    return {w.partition("=")[0].strip(" .?!").lower() for group in wordings.values() for w in group}


def test_no_test_wording_is_a_lesson_or_used_twice():
    taught = {t.format(r="the {a}", q="{q}", e="{e}", c="{c}", n="{n}").strip(" .?!") for ways in LESSONS.values() for t in ways}
    sets = [forms(w) for w in (free_talk.DEV, free_talk.FINAL, free_talk.FINAL_2)]
    assert len(set().union(*sets)) == sum(map(len, sets)) and not set().union(*sets) & taught


def test_instructions_for_the_test_are_not_among_those_it_learns_from():
    train = {text for _, text in heard("train")}
    assert not train & {text for _, text in heard("set_aside")}
    assert len(train) > 10_000 and {what for what, _ in heard("valid_unseen")} >= {"heat", "cool", "soak", NOTHING}


def test_words_come_out_as_the_lessons_have_them():
    assert words_of("Let's get that pillow nice and warm!") == ["let", "us", "get", "that", "pillow", "nice", "and", "warm", "."]


def test_trust_goes_by_like_cases_and_then_by_this_very_one():
    trust = Trust()
    assert trust.of(("a", "x")) == (0.5, 0.5)
    for _ in range(20):
        trust.note(("a", "x"), False, True)
        trust.note(("b", "x"), True, False)
    assert trust.of(("a", "x"))[1] > trust.of(("a", "never met"))[1] > 0.5 > trust.of(("b", "x"))[1]


def test_real_instructions_are_carried_out(mind):
    done = 0
    for text, event in (("Put the pillow in the sink and turn the water on.", "soak"), ("Rinse the pillow in the sink.", "soak"),
                        ("Place the pillow in the fridge and close the door.", "cool"), ("Cook the pillow in the microwave.", "heat")):
        mind.start_over()
        mind.say("i see a bell and a pillow .")
        assert mind.say(text).simultaneous_count == 0
        done += mind.calls == [HAPPEN] and mind.story == {"pillow": [event]}
    assert done >= 3


def test_small_talk_goes_on_as_before(mind):
    assert mind.say("is the bell loud ?").text.startswith("yes") and mind.calls == [TALK]
    assert "pillow" in mind.say("which one is soft ?").text


def test_asked_about_a_thing_that_it_was_only_told_of(mind, monkeypatch):
    mind.say("the lutufe is hard and cold .")
    monkeypatch.setattr(mind.gist, "hunch", lambda *_, **__: Hunch("wish", 9.0, "why"))     # it is not there
    monkeypatch.setattr(mind.gist.trust, "of", lambda case: (0.0, 1.0))
    assert mind.say("is the lutufe hard ?").text.startswith("yes , the lutufe is hard")
    assert mind._is_plain("confirm", "wish", ["is", "the", "lutufe", "hard", "?"])
    assert not mind._is_plain("confirm", "wish", ["is", "the", "bell", "loud", "?"])


def test_yes_settles_what_it_asked_and_teaches_it(mind):
    words = words_of("Give the pillow the old deep freeze treatment.")
    mind.guess, before = Guess(words, ["cool"]), mind.gist.hunch(words, frozenset({"cool", NOTHING}))
    mind.say("yes .")
    assert mind.story == {"pillow": ["cool"]} and mind.guess is None
    after = mind.gist.hunch(words, frozenset({"cool", NOTHING}))
    assert after.wants == "cool" and (before.wants != "cool" or after.lead > before.lead)


def test_no_leads_to_the_next_guess_and_then_it_gives_up(mind):
    mind.guess = Guess(words_of("Do that thing with the pillow."), ["cool", "heat"])
    assert mind.say("no .").text == "do you want me to heat the pillow ?"
    assert mind.say("no .").text == "i do not understand ." and mind.guess is None and not mind.story


def test_saying_something_else_drops_the_question(mind):
    mind.guess = Guess(words_of("Do that thing with the pillow."), ["cool"])
    assert mind.say("is the bell loud ?").text.startswith("yes") and mind.guess is None and not mind.story


def test_unheard_words_are_known_for_what_they_are(mind):
    assert UNHEARD in mind.gist.shape(["zorbify", "the", "pillow"])


def test_it_is_kept_when_saved(mind, tmp_path):
    mind.save(tmp_path / "mind.npz")
    again = Mind.load(tmp_path / "mind.npz")
    words = words_of("Let the pillow sit in the fridge for a while.")
    possible = frozenset({"cool", "heat", NOTHING})
    assert again.gist.hunch(words, possible) == mind.gist.hunch(words, possible)
    assert again.gist.trust.tally == mind.gist.trust.tally and again.gist.heard == mind.gist.heard
