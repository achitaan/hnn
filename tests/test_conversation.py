"""Tests for a vocabulary that grows and for holding conversations."""

import copy
import hashlib
from itertools import combinations

import numpy as np
import pytest

from neurogenesis.conversation import held_out_wordings as held_out
from neurogenesis.conversation.benchmark import make_up
from neurogenesis.conversation.conversation import Conversation, Listener, learn_to_converse
from neurogenesis.conversation.lessons import LESSONS, REFERENCES
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.language.dictionary import Dictionary
from neurogenesis.language.word_store import WordStore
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


def test_thousands_of_words_to_say_stay_small_and_can_be_used_and_saved(trained, tmp_path):
    model = copy.deepcopy(trained)
    before, small = answers(model), model.cortex.n_synapses
    for i in range(3000):
        model.add_spoken_word(f"word{i}")
    assert model.cortex.n_synapses < 3 * small    # 9 million if every new word were linked to every other
    model.learn_reply("word7 {n} word2999 {q}", 6)
    model.save_checkpoint(tmp_path / "brain.npz")
    loaded = SpikingCorticalTransformer.load_checkpoint(tmp_path / "brain.npz")
    for brain in (model, loaded):
        assert answers(brain) == before and brain.cortex.verify_dales_law()
        words, _, (_, _, ties), _ = brain._speak(6, brain.sensory_brain.noun_word_to_slot["apple"], 0, 0)
        assert words == ["word7", "apple", "word2999", "red"] and ties == 0


def test_brains_saved_with_all_words_linked_still_load(trained, tmp_path):
    model = copy.deepcopy(trained)
    model.sprouts_speech = False
    model.grow(n_vocab=200)
    model.learn_reply("okay the {n} is gone", 6)
    model.save_checkpoint(tmp_path / "brain.npz")
    loaded = SpikingCorticalTransformer.load_checkpoint(tmp_path / "brain.npz")
    assert not loaded.sprouts_speech and np.array_equal(loaded.cortex.syn_weight, model.cortex.syn_weight)
    assert answers(loaded) == answers(model)


def test_brains_that_have_not_grown_are_built_as_before(trained):
    # Delays come from the seed, not from the checkpoint, so one random draw more or less changes every saved brain
    assert hashlib.md5(trained.cortex.syn_delay.tobytes()).hexdigest() == "6f616b935c804341a4d8cfe4ef847ad6"


def test_it_works_out_what_a_new_word_means_and_can_be_corrected(talk, tmp_path):
    talk.words = WordStore(n_words=64)
    talk.words.learn([("scarlet", ["red", "color", "vivid"]), ("golden", ["yellow", "red"]), ("political", ["state"])])
    talk.say("i see a apple and a banana .")
    assert talk.say("is the apple scarlet ?").text == "i think scarlet means red . yes , the apple is red ."
    assert talk.say("is the banana scarlet ?").text.startswith("no ,")        # by now it knows the word
    assert talk.say("is the banana golden ?").text == "what does golden mean ?"      # two qualities come to mind
    assert talk.say("is the banana political ?").text == "what does political mean ?"
    talk.save(tmp_path / "talk.npz")
    again = Conversation.load(tmp_path / "talk.npz")
    assert again.say("scarlet means yellow .").text == "okay , scarlet means yellow ."
    again.say("i see a apple and a banana .")
    assert again.say("is the banana scarlet ?").text == "yes , the banana is yellow ."


def test_it_looks_words_up_before_it_asks_and_then_knows_them(talk):
    talk.dictionary = Dictionary()
    talk.say("i see a apple and a ice .")
    assert not talk.dictionary.opened                    # nothing to look up yet
    assert talk.say("is the apple scarlet ?").text == "i think scarlet means red . yes , the apple is red ."
    assert "scarlet" in talk.dictionary.opened
    assert talk.say("is the ice frigid ?").text.startswith("i think frigid means cold . yes ,")
    assert talk.say("is the ice expensive ?").text == "what does expensive mean ?"
    talk.dictionary = None
    assert talk.say("is the apple scarlet ?").text.startswith("yes ,")
