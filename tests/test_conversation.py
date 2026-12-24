"""Tests for a vocabulary that grows and for holding conversations."""

import copy
from itertools import combinations

import numpy as np
import pytest

from neurogenesis.conversation import held_out_wordings as held_out
from neurogenesis.conversation.benchmark import make_up
from neurogenesis.conversation.conversation import Conversation, Listener, learn_to_converse
from neurogenesis.conversation.lessons import LESSONS, REFERENCES, build_lessons
from neurogenesis.conversation.nights_benchmark import understood
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.big_world import BigWorld

PROMPTS = [
    "i see a apple next to a coffee . i bite the cold one .", "i see a bell next to a pillow . i listen to the loud one .",
    "i see a cactus next to a sponge . is the sharp one safe ?", "i see a ice next to a honey . i touch the wet one .",
]


@pytest.fixture(scope="module")
def trained():
    return SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")


@pytest.fixture(scope="module")
def schooled(trained):
    return learn_to_converse(copy.deepcopy(trained), seed=42)


@pytest.fixture
def talk(schooled):
    return copy.deepcopy(schooled)


def answers(model):
    return [(r.generated_text, r.attended_slot) for r in map(model.think_and_generate, PROMPTS)]


def test_growing_leaves_everything_learned_as_it_was(trained):
    model = copy.deepcopy(trained)
    before = answers(model)
    model.sensory_brain.grow_vocabulary(24)
    model.grow(n_nouns=model.sensory_brain.N_NOUN_SLOTS, n_vocab=200, n_heard=300, n_plans=9)
    assert answers(model) == before
    for new, old in ((model.cortex, trained.cortex), (model.sensory_brain.net, trained.sensory_brain.net)):
        assert new.n_neurons > old.n_neurons and new.verify_dales_law()
        for name, grp in old.groups.items():
            kept = new.get_group_weights_matrix(name)[tuple(slice(old.populations[p].size) for p in (grp.pre_pop, grp.post_pop))]
            assert np.array_equal(kept, old.get_group_weights_matrix(name))


def test_it_learns_and_says_more_names_than_it_was_built_for_and_keeps_them_when_saved(trained, tmp_path):
    model, world = copy.deepcopy(trained), BigWorld(16, seed=5)
    for name in world.specs:
        model.teach_concept_online(name, views=[world.sample(name) for _ in range(6)])
    model.save_checkpoint(tmp_path / "brain.npz")
    loaded = SpikingCorticalTransformer.load_checkpoint(tmp_path / "brain.npz")
    assert answers(loaded) == answers(model)
    for name in world.specs:
        res = loaded.think_and_generate(f"i see a {name} . i touch it .")
        assert name in res.generated_text and res.simultaneous_count == 0


def test_the_sorter_learns_from_mistakes_and_both_engines_agree():
    fast, slow = Sorter("ab", seed=1, n_cues=4), Sorter("ab", seed=1, n_cues=4, use_cpp=False)
    for _ in range(20):
        for sorter in (fast, slow):
            sorter.practise([("x", "y", "z"), ("p", "y", "q")], ["a", "b"], 0.1)
    items = [("x", "z", "never heard"), ("p", "q")]
    assert [k for k, _ in fast.sort(items)] == ["a", "b"]
    assert fast.sort(items) == slow.sort(items)
    assert fast.growths == [4, 8] and fast.net.verify_dales_law()


def test_it_follows_a_scene_over_several_turns(talk):
    assert talk.say("i see a apple , a coffee and a bell .").text.count("i see the") == 3
    assert talk.say("is the apple hot ?").text == "no , the apple is cold ."
    assert talk.say("and the coffee ?").text == "yes , the coffee is hot ."
    assert "coffee" in talk.say("what does it taste like ?").text
    assert talk.say("which one is loud ?").text == "it is the bell ."
    talk.say("the bell is gone .")
    assert talk.scene == ["apple", "coffee"]
    talk.say("the apple is hot now .")
    reply = talk.say("is it hot ?")
    assert reply.text == "yes , the apple is hot ." and reply.simultaneous_count == 0


def test_it_asks_about_an_unknown_word_learns_it_and_then_answers(talk):
    talk.say("i see a coffee and a pillow .")
    assert talk.say("is the coffee glimmy ?").text == "what does glimmy mean ?"
    assert talk.say("it means wet .").text.endswith("yes , the coffee is wet .")
    assert talk.say("which one is glimmy ?").text == "it is the coffee ."


def test_it_learns_about_a_thing_from_words_alone(talk):
    talk.say("a blick is cold and hard .")
    assert talk.say("is the blick soft ?").text == "no , the blick is hard ."


def test_what_it_learned_in_conversation_survives_saving(talk, tmp_path):
    talk.say("scorching means hot .")
    talk.save(tmp_path / "talk.npz")
    loaded = Conversation.load(tmp_path / "talk.npz")
    for conversation in (talk, loaded):
        conversation.start_over()
    for text in ("i see a coffee and a ice .", "which one is scorching ?", "and the other one ?", "how does it feel ?"):
        assert loaded.say(text) == talk.say(text)


def test_sentences_it_cannot_make_sense_of_do_not_break_it(talk):
    for text in ("", "?", "is it hot ?", "the other one", "mumble mumble mumble .", "the dax is gone .", "i see a dax ."):
        assert isinstance(talk.say(text).text, str)


def test_test_wordings_are_not_lessons():
    def forms(*tables):
        return {t.strip(" .?!") for table in tables for v in table.values() for t in v} - {"it"}

    sets = {
        "lessons": forms(LESSONS, REFERENCES), "dev": forms(held_out.DEV, held_out.DEV_REFERENCES),
        "second": forms(held_out.SECOND, held_out.SECOND_REFERENCES), "final": forms(held_out.FINAL, held_out.FINAL_REFERENCES),
        "nights": forms(held_out.NIGHTS, held_out.NIGHTS_REFERENCES),
        "talk": forms(held_out.TALK),
    }
    for (a, first), (b, second) in combinations(sets.items(), 2):
        assert not first & second, (a, b)


def test_made_up_conversations_are_repeatable():
    a, b = (make_up(7, held_out.DEV, held_out.DEV_REFERENCES) for _ in range(2))
    assert [(t.kind, t.text) for t in a] == [(t.kind, t.text) for t in b] and len(a) >= 11


def test_a_word_can_be_asked_about_and_explained_in_one_breath(talk):
    talk.say("i see a apple and a snow .")
    assert talk.say("what is blicky ? it means cold .").text == "okay , blicky means cold ."
    assert talk.say("which one is blicky ?").text == "it is the snow ."


def test_whoever_takes_a_thing_is_not_what_leaves(talk):
    talk.say("i see a apple and a bell .")
    assert talk.say("the cat ran away with the bell .").text == "okay , the bell is gone ."
    assert talk.scene == ["apple"]


def test_words_rule_out_some_readings():
    may = Listener._may_want
    assert not {"tell", "remove", "add", "define"} & may([None, None, "quality"], False)
    assert "define" in may([None, None, "quality"], True) and "define" in may(["<new>", None, "quality"], False)


def test_nights_keep_what_earlier_days_taught(trained):
    model = copy.deepcopy(trained)
    days = [build_lessons(120, i, {g: LESSONS[g]}, {"name": REFERENCES["name"]}) for i, g in enumerate(("describe", "remove", "tell", "add"))]
    kept = {}
    for nights in (False, True):
        ear = Listener(model, seed=1)
        for day in days:
            ear.spend_day(day)
            if nights:
                ear.sleep(120)
        kept[nights] = understood(ear, days[0])
        assert len(ear.memories) == ear.ROOM and ear.heard == 480   # dreams are not new memories
        assert ear.wants.net.verify_dales_law() and ear.plays.net.verify_dales_law()
    assert kept[True] > 0.8 and kept[True] > kept[False] + 0.3


def test_memories_for_the_night_survive_saving(talk, tmp_path):
    talk.save(tmp_path / "talk.npz")
    loaded = Conversation.load(tmp_path / "talk.npz").listener
    ear = talk.listener
    assert (loaded.memories, loaded.heard, loaded.content) == (ear.memories, ear.heard, ear.content) and ear.memories


def test_what_is_told_of_a_new_thing_outlasts_the_talk(talk):
    talk.say("a blick is loud and soft .")
    talk.start_over()
    assert talk.say("is the blick hard ?").text == "no , the blick is soft ."
    assert talk.say("is the blick loud ?").text == "yes , the blick is loud ."


def test_it_learns_from_hearing_the_same_in_other_words(talk):
    talk.say("i see a apple and a bell .")
    assert talk.say("a real zadile is loud and wet .").text == "okay , the real is loud ."   # takes "real" for its name
    assert talk.say("in other words , the zadile is loud and wet .").text == "okay , the zadile is loud ."
    talk.sleep()
    assert talk.say("a real wozupi is hot and dry .").text == "okay , the wozupi is hot ."


def test_the_unknown_word_in_the_first_wording_is_explained_by_the_second(talk):
    talk.say("i see a coffee and a ice .")
    assert talk.say("is the coffee warmish ?").text == "what does warmish mean ?"
    assert talk.say("in other words , is the coffee hot ?").text == "yes , the coffee is hot ."
    assert talk.say("which one is warmish ?").text == "it is the coffee ."


def test_an_answer_that_was_wrong_for_other_reasons_teaches_no_wording(talk):
    talk.say("i see a apple and a bell .")
    talk.say("is the apple hot ?")
    talk.say("in other words , is the apple hot ?")
    assert not talk.listener.mistaken
    assert talk.say("in other words").text is not None and talk.say("in other words , .").text is not None
