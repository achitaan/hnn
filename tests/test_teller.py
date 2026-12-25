"""Longer sentences: saying several things at once, and telling all there is to tell."""

import copy

import numpy as np
import pytest

from neurogenesis.conversation.conversation import Conversation, learn_to_converse
from neurogenesis.family.talk import Talk, raise_speaker
from neurogenesis.speaking.account import CONTRAST, ME, NEW_VERBS, PEOPLE, RESULT, YOU, Account, Clause, Storyteller, build_accounts, make_up_account, withheld
from neurogenesis.speaking.account_judge import judge, read
from neurogenesis.speaking.fuller_benchmark import link_parser
from neurogenesis.speaking.fuller_items import ALL_VERBS, ASKING_DEV, ASKING_FINAL, ASKING_SECOND, NOUNS, items
from neurogenesis.speaking.meaning import BE, DO, GIVEN, HERE, KNOWN, NEW, Thing
from neurogenesis.speaking.recount import ASKING, ELSE, Recounter, Request, Telling, _other_talk
from neurogenesis.speaking.teller import Teller
from neurogenesis.transformer.spiking_transformer import _ATTR_TO_IDX, SpikingCorticalTransformer
from neurogenesis.world.sensory_world import CORE_CONCEPTS

SEED = 3
APPLE, BELL = Thing("apple", 1, KNOWN), Thing("bell", 1, KNOWN)


def evokes(word):
    return word if word in _ATTR_TO_IDX else "hazard" if word == "dangerous" else None


@pytest.fixture(scope="module")
def teller():
    out = Teller(evokes, None, SEED)
    out.learn(build_accounts(2500, SEED, keep_out=True), set(CORE_CONCEPTS) | set(PEOPLE))
    return out


@pytest.fixture(scope="module")
def raised(teller):
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    talk = learn_to_converse(model, SEED)
    request = Request(SEED)
    request.learn(_other_talk(talk, SEED), sorted(model.sensory_brain.noun_word_to_slot))
    return Telling(Talk(talk, raise_speaker(SEED, 400)), Recounter(teller, SEED), request)


@pytest.fixture
def brain(raised):
    fresh = copy.deepcopy(raised)
    fresh.start_over()
    return fresh


# -- Lessons and marking ------------------------------------------------------------------------
def test_the_grown_up_speaks_correctly_by_the_judge():
    rng = np.random.default_rng(5)
    grown_up = Storyteller(rng)
    accounts = [make_up_account(rng, int(rng.integers(1, 7))) for _ in range(300)]
    assert all(judge(grown_up.say(a), a, NOUNS, ALL_VERBS) == (True, True) for a in accounts)


@pytest.mark.parametrize("sentence", [
    "the apple red .", "the apple is red , .", "the apple is red yellow .", "a apple is red .", "the apple are red .", "the apple is red but .",
    "you told me that the apple is red and it is hot .", "the bell and the apple are red and it is hot .",
])
def test_the_judge_rejects_bad_sentences(sentence):
    assert not read(sentence, NOUNS, ALL_VERBS)


def test_the_judge_notices_what_was_not_meant():
    a = Account((APPLE,), (Clause(BE, 0, qualities=("hot",), told=True), Clause(BE, 0, does="feel", qualities=("cold",), link=CONTRAST)))
    assert judge("you told me that the apple is hot , but it feels cold .", a, NOUNS, ALL_VERBS) == (True, True)
    assert judge("the apple is hot , but it feels cold .", a, NOUNS, ALL_VERBS)[1] is False
    assert judge("you told me that the apple is hot and it feels cold .", a, NOUNS, ALL_VERBS)[1] is False


def test_no_lesson_is_longer_than_three_parts_or_of_a_withheld_kind():
    lessons = build_accounts(400, SEED, keep_out=True)
    assert max(len(a.clauses) for a, _ in lessons) == 3
    assert not any(withheld(a, SEED) for a, _ in lessons)
    assert not {c.does for a, _ in lessons for c in a.clauses} & set(NEW_VERBS)
    assert all(withheld(a, SEED) for a in items(SEED, 20)["kept out"])


def test_requests_for_testing_are_in_no_lesson():
    lessons = {x for ways in ASKING.values() for x in ways}
    for wordings in (ASKING_DEV, ASKING_SECOND, ASKING_FINAL):
        assert not lessons & {x for ways in wordings.values() for x in ways}


def test_link_parser_copes_with_long_sentences():
    found = link_parser(["the dog ran .", "dog the ran it .", "you told me that the pillow is red , it is soft , the bell is loud , and the coin is cold , hard and white .", "the cat sat ."])
    if found is None:
        pytest.skip("link-grammar is not installed")
    assert found == [True, False, True, True]


# -- Saying it --------------------------------------------------------------------------------------
def test_says_new_things_of_several_parts(teller):
    marks = {k: np.mean([judge(s, a, NOUNS, ALL_VERBS)[1] for s, a in zip(teller.say_all(x), x)]) for k, x in items(SEED, 40).items()}
    assert marks["heard"] >= 0.8 and marks["longer"] >= 0.6 and marks["new words"] >= 0.7, marks


def test_a_sentence_does_not_depend_on_what_else_is_said_at_the_same_time(teller):
    accounts = items(SEED, 15)["heard"]
    together = teller.say_all(accounts, tired=0.0)
    alone = [teller.say_all([a], tired=0.0)[0] for a in accounts]
    assert np.mean([x == y for x, y in zip(together, alone)]) >= 0.9


def test_nothing_meant_is_left_out(teller):
    a = Account((APPLE, BELL), (Clause(DO, YOU, does="heat", what=0, before=True), Clause(BE, 0, qualities=("hot",), link=RESULT), Clause(BE, 1, qualities=("cold",), no=True)))
    words = teller.say(a).split()
    assert {"you", "heated", "apple", "hot", "bell", "not", "cold"} <= {*words}


def test_does_not_always_say_it_the_same_way(teller):
    accounts = [Account((Thing(n, 1, NEW),), (Clause(HERE, 0), Clause(BE, 0, qualities=("cold",)))) for n in ("apple", "coin", "bell", "lemon")]
    accounts += [Account((Thing(n, 1, KNOWN),), (Clause(DO, ME, does="touch", what=0, before=True, link="setting"), Clause(BE, 0, does="feel", qualities=("cold",), before=True))) for n in ("apple", "coin", "bell", "lemon")]
    ways = {tuple("N" if w in CORE_CONCEPTS else w for w in teller.say(a).replace(" an ", " a ").split()) for a in accounts}
    assert len(ways) > 2


def test_saved_and_loaded_it_says_the_same(teller, tmp_path):
    teller.save(tmp_path / "teller.npz")
    again = Teller.load(tmp_path / "teller.npz", evokes)
    accounts = items(SEED, 12)["longer"]
    assert again.say_all(accounts, tired=0.0) == teller.say_all(accounts, tired=0.0)


def test_picks_up_an_unusual_form(teller):
    a = Account((Thing("girl", 1, KNOWN), BELL), (Clause(DO, 0, does="zib", what=1, before=True),))
    teller.hear_form("zib", "before", "zob")
    assert "zob" in teller.say(a).split()


def test_dales_law_holds(teller, raised):
    assert teller.next.net.verify_dales_law() and teller.form.net.verify_dales_law() and raised.request.sorter.net.verify_dales_law()


# -- Telling everything ---------------------------------------------------------------------------------
def test_tells_what_is_there_what_happened_and_what_it_was_told(brain):
    for text in ("there is an apple and a bell .", "the apple is hot .", "the girl kicked the ball ."):
        brain.say(text)
    accounts = brain.accounts()
    clauses = [(c, a) for a in accounts for c in a.clauses]
    assert any(c.kind == HERE for c, _ in clauses)
    assert any(c.told and c.kind == BE and c.qualities == ("hot",) and a.things[c.who].word == "apple" for c, a in clauses)
    assert any(c.told and c.kind == DO and c.does == "kick" and a.things[c.who].word == "girl" for c, a in clauses)
    said = brain.say("tell me everything .").text
    assert "told me" in said or "said" in said
    assert len(said.split()) > 20


def test_what_it_was_told_is_never_said_as_its_own_view(brain):
    brain.say("there is an apple .")
    brain.say("the apple is hot .")
    assert not any("hot" in c.qualities and not c.told and not c.no for a in brain.accounts() for c in a.clauses)


def test_a_new_beginning_leaves_nothing_to_tell(brain):
    brain.say("there is an apple .")
    brain.say("the boy kicked the ball .")
    brain.start_over()
    assert brain.accounts() == []


def test_ordinary_talk_goes_through_unchanged(brain):
    plain = copy.deepcopy(brain.brain)
    for text in ("there is a bell and a pillow .", "which one is loud ?", "is it soft ?", "how does the pillow feel ?", "the girl found a coin yesterday .", "who found a coin ?"):
        assert brain.say(text).text == plain.say(text).text


def test_hears_when_everything_is_wanted(brain):
    things = brain.conversation._nouns
    asked = [(x.replace("{n}", "the bell"), kind) for kind, ways in ASKING_DEV.items() for x in ways]
    assert np.mean([brain.request.hears(x.split(), things) == kind for x, kind in asked]) >= 0.6
    assert brain.request.hears("is the bell loud ?".split(), things) == ELSE


def test_talk_about_one_thing_only(brain):
    brain.say("there is an apple and a bell .")
    first = brain.accounts(about="bell")
    assert first and all(any(t.word == "bell" for t in a.things) for a in first)


def test_a_brain_with_stories_can_be_kept(brain, tmp_path):
    brain.save_telling(tmp_path / "talk.npz")
    again = Telling.around(brain.brain, tmp_path / "talk.npz")
    things = brain.conversation._nouns
    for ways in ASKING_DEV.values():
        for x in ways[:3]:
            assert again.request.hears(x.split(), things) == brain.request.hears(x.split(), things)
    assert isinstance(again.conversation, Conversation)


def test_things_talked_of_can_be_called_it(brain):
    brain.say("there is a bell .")
    accounts = brain.accounts(about="bell")
    assert any(t.how == GIVEN for a in accounts[1:] for t in a.things) or len(accounts) == 1
