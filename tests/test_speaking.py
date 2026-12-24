"""Building sentences from what is meant."""

import copy

import numpy as np
import pytest

from neurogenesis.speaking.judge import judge, read
from neurogenesis.speaking.lessons import GrownUp, build_lessons, make_up_message, spell, withheld
from neurogenesis.speaking.meaning import BE, DO, HERE, NEW, Fact, Message, Thing
from neurogenesis.speaking.speaker import Speaker
from neurogenesis.transformer.spiking_transformer import _ATTR_TO_IDX
from neurogenesis.world.sensory_world import CORE_CONCEPTS

NOUNS = set(CORE_CONCEPTS)


def evokes(word):
    return word if word in _ATTR_TO_IDX else {"dangerous": "hazard"}.get(word)


@pytest.fixture(scope="module")
def speaker():
    out = Speaker(evokes, seed=1)
    out.learn(build_lessons(2500, 1, keep_out=True), NOUNS)
    return out


def test_the_judge_accepts_the_grown_up_and_nothing_broken():
    rng = np.random.default_rng(0)
    grown_up = GrownUp(rng)
    for _ in range(600):
        m = make_up_message(rng)
        assert judge(grown_up.say(m), m, NOUNS) == (True, True)
    for wrong in (
        "the apples is hot .", "there are three apple .", "there is a snow .", "i touched a apple .", "the coin that i hold it is wet .",
        "the bell feel hard .", "the apple does not feels cold .", "i touch the apple , it is cold .", "the apple is", "it is more hot than the bell .",
    ):
        assert not read(wrong, NOUNS, ("coin", False)), wrong


def test_the_judge_notices_a_wrong_meaning():
    m = Message((Thing("apple", 2),), (Fact(BE, 0, ("cold",), "feel", no=True),))
    assert judge("the apples do not feel cold .", m, NOUNS) == (True, True)
    for other in ("the apples feel cold .", "the apples did not feel cold .", "the apple does not feel cold .", "the apples do not feel hot ."):
        assert judge(other, m, NOUNS) == (True, False)


def test_withheld_kinds_are_never_heard():
    rng = np.random.default_rng(1)
    assert not any(withheld(m, 1) for m, _ in build_lessons(800, 1, keep_out=True))
    assert 0.1 < np.mean([withheld(make_up_message(rng), 1) for _ in range(800)]) < 0.4


def test_spelling():
    assert [spell("strawberry", "s"), spell("hot", "er"), spell("crunchy", "er"), spell("cactus", "s"), spell("white", "er")] == [
        "strawberries", "hotter", "crunchier", "cactuses", "whiter"]


def test_it_finds_endings_by_itself(speaker):
    assert set(speaker.endings) == {"s", "er"}
    assert speaker.word_for["hazard"] == "dangerous"


def test_it_builds_sentences_it_never_heard(speaker):
    rng = np.random.default_rng(2)
    messages = {"heard": [], "unheard": []}
    for _ in range(900):
        m = make_up_message(rng)
        messages["unheard" if withheld(m, 1) else "heard"].append(m)
    marks = {k: np.mean([judge(s, m, NOUNS) for s, m in zip(speaker.say_all(v[:150]), v)], axis=0) for k, v in messages.items()}
    assert marks["heard"][0] > 0.85 and marks["heard"][1] > 0.8
    assert marks["unheard"][0] > 0.65 and marks["unheard"][1] > 0.45
    lessons = {s for _, s in build_lessons(2500, 1, keep_out=True)}
    assert np.mean([s not in lessons for s in speaker.say_all(messages["heard"][:150])]) > 0.5


def test_it_says_new_words_in_every_kind_of_sentence(speaker):
    wugs = Message((Thing("wug", 3, NEW), Thing("bell")), (Fact(HERE, 0, other=1),))
    assert judge(speaker.say(wugs), wugs, NOUNS | {"wug"})[1]
    did = Message((Thing("wug"),), (Fact(DO, 0, (), "touch", before=True),))
    assert speaker.say(did) == "i touched the wug ."


def test_the_circuit_keeps_the_rules(speaker):
    assert speaker.next.net.verify_dales_law()     # and `Sorter` raises on simultaneous spikes
    assert copy.deepcopy(speaker) is speaker


def test_saving(speaker, tmp_path):
    speaker.save(tmp_path / "speech.npz")
    again = Speaker.load(tmp_path / "speech.npz", evokes)
    rng = np.random.default_rng(3)
    messages = [make_up_message(rng) for _ in range(20)]
    assert again.say_all(messages) == speaker.say_all(messages)


def test_conversation_in_its_own_sentences(speaker):
    from neurogenesis.conversation.conversation import Conversation, Listener

    class Brain:      # only what `Conversation` needs in order to speak
        backend = "cpp"
        heard_words = {}
    talk = Conversation(Brain(), Listener(Brain()), speaker=speaker)
    assert talk._speak("yes", "apple", "cold") == "yes , the apple is cold ."
    assert talk._speak("gone", "bell") == "okay , the bell is gone ."
    assert talk._describe("coffee", "touch_feel", ["hot", "wet"]) == "the coffee feels hot and wet ."
    assert talk._describe("fire", "safety_check", ["hazard", "hot"]) == "no , the fire is dangerous and hot ."
