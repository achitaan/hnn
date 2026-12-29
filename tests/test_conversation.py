"""Tests for a vocabulary that grows and for holding conversations."""

import copy
import hashlib
from itertools import combinations

import numpy as np
import pytest

from neurogenesis.conversation import held_out_wordings as held_out
from neurogenesis.conversation.benchmark import WORDINGS, make_up
from neurogenesis.conversation.conversation import Conversation, Listener, learn_to_converse
from neurogenesis.conversation.lessons import DESCRIBE, LESSONS, REFERENCES, SAME, build_lessons
from neurogenesis.conversation.nights_benchmark import understood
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


@pytest.mark.parametrize("use_cpp", [True, False])
def test_follow_up_requires_evidence_for_the_same_question(trained, use_cpp):
    listener = Listener(trained)
    sorter = listener.wants = Sorter((DESCRIBE, SAME), seed=1, n_cues=42, use_cpp=use_cpp)
    cues = [(str(i),) for i in range(42)]
    sorter.cues = {c: i for i, c in enumerate(cues)}
    assert listener._expected(DESCRIBE, cues[:2]) == SAME  # equally plausible

    # In an older circuit enough cues can fire DESCRIBE before any push to SAME.
    net = sorter.net
    group = net.groups["CUE->KIND"].slice
    net.syn_weight[group] = net.syn_post[group] == net.populations["KIND"].start_idx
    assert listener._expected(DESCRIBE, cues) == DESCRIBE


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


def test_it_uses_other_peoples_names_for_things_it_knows(talk, tmp_path):
    talk.start_over()
    talk.say("i see a coin and a sponge .")
    assert talk.say("is the penny hard ?").text != "yes , the coin is hard ."
    talk.start_over()
    talk.listener.other_names = {"penny": "coin", "hot": "coin"}
    talk.save(tmp_path / "talk.npz")
    for conversation in (talk, Conversation.load(tmp_path / "talk.npz")):
        conversation.start_over()
        conversation.say("i see a coin and a sponge .")
        assert conversation.say("is the penny hard ?").text == "yes , the coin is hard ."
        assert conversation.listener.own_name("hot") == "hot"      # words it understands keep their meaning


def test_the_gist_leaves_out_little_words_and_changes_nothing(talk):
    talk.say("there is a bell and a pillow .")
    before = talk.comes_to("is the bell loud ?".split())
    assert before == talk.comes_to("is a bell loud ?".split()) != talk.comes_to("is the pillow loud ?".split())
    assert talk.last == "pillow" and talk.scene == ["bell", "pillow"] and talk.question is None and talk.puzzle is None


def test_sentences_it_cannot_make_sense_of_do_not_break_it(talk):
    for text in ("", "?", "is it hot ?", "the other one", "mumble mumble mumble .", "the dax is gone .", "i see a dax ."):
        assert isinstance(talk.say(text).text, str)


def test_test_wordings_are_not_lessons():
    def forms(*tables):
        return {t.strip(" .?!") for table in tables for v in table.values() for t in v} - {"it"}

    sets = {
        "lessons": forms(LESSONS, REFERENCES), "dev": forms(held_out.DEV, held_out.DEV_REFERENCES),
        "second": forms(held_out.SECOND, held_out.SECOND_REFERENCES), "third": forms(held_out.THIRD, held_out.THIRD_REFERENCES),
        "final": forms(held_out.FINAL, held_out.FINAL_REFERENCES),
        "nights": forms(held_out.NIGHTS, held_out.NIGHTS_REFERENCES), "nights_said": forms(WORDINGS["nights_said"][0]),
        "talk": forms(held_out.TALK), "final_3": forms(held_out.FINAL_3, held_out.FINAL_3_REFERENCES),
        "watched": forms(held_out.WATCHED, held_out.WATCHED_REFERENCES),
        "final_4": forms(held_out.FINAL_4, held_out.FINAL_4_REFERENCES),
        "final_5": forms(held_out.FINAL_5, held_out.FINAL_5_REFERENCES),
    }
    for (a, first), (b, second) in combinations(sets.items(), 2):
        # NIGHTS, FINAL, FINAL_3, WATCHED, FINAL_4 and FINAL_5 are not for tuning, and share a few by chance. TALK and WATCHED share a way to show a scene
        shared = first & second - {"my pocket holds a {a}"}
        assert not shared or {a, b} <= {"final", "nights", "nights_said", "final_3", "watched", "final_4", "final_5"}, (a, b)


@pytest.mark.parametrize("which", sorted(WORDINGS))
def test_conversations_can_be_made_up_from_all_wordings(which):
    for seed in range(300):
        make_up(seed, *WORDINGS[which])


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


@pytest.mark.parametrize("said, answer", [
    ("which one is not hot ?", "it is the apple ."),
    ("is it true that the coffee is not hot ?", "no , the coffee is hot ."),
    ("is it true that the apple is not hot ?", "yes , the apple is not hot ."),
    ("the apple is not hot , is it ?", "no , the apple is cold ."),
    ("isn't the coffee hot ?", "yes , the coffee is hot ."),
    ("the apple isn't hot , right ?", "yes , the apple is not hot ."),
    ("is it false that the apple is hot ?", "yes , the apple is not hot ."),
    ("is the apple hot or cold ?", "the apple is cold ."),
])
def test_not(talk, said, answer):
    talk.say("i see a apple and a coffee .")
    assert talk.say(said).text == answer


def test_it_counts_what_is_there(talk):
    talk.say("i see a apple , a coffee and a snow .")
    assert talk.say("how many things are hot ?").text == "one of them is hot ."
    assert talk.say("how many things are cold ?").text == "two of them are cold ."
    assert talk.say("are all these things cold ?").text == "no , not all of them are cold ."
    talk.say("the coffee is gone .")
    assert talk.say("are all these things cold ?").text == "yes , all of them are cold ."
    assert talk.say("how many things are hot ?").text == "none of them are hot ."


def test_it_remembers_where_things_were_put(talk):
    talk.say("i see a bell and a coin .")
    talk.say("the coin is on the left and the bell is on the right .")
    assert talk.say("which one is on the left side ?").text == "it is the coin ."
    assert talk.say("where is the bell ?").text == "the bell is on the right ."
    talk.say("the bell is to the left of the coin .")     # moved
    assert talk.say("which one is on the left side ?").text == "it is the bell ."
    assert talk.say("where is the coin ?").text == "the coin is on the right ."
    talk.say("the bell is gone .")
    assert talk.where == {"rel_right": "coin"}


def test_being_told_that_something_is_not_so(talk):
    talk.say("i see a apple and a coffee .")
    assert talk.say("the coffee is not hot now .").text == "okay , the coffee is not hot ."
    assert talk.say("is the coffee hot ?").text == "no , the coffee is cold ."
    talk.say("now the coffee is hot .")
    assert talk.say("is the coffee hot ?").text == "yes , the coffee is hot ."
    assert talk.say("the apple is not red .").text == "okay , the apple is not red ."
    assert talk.say("is the apple red ?").text == "no , the apple is not red ."


def test_nights_keep_what_earlier_days_taught(trained):
    model = copy.deepcopy(trained)
    kept = {False: [], True: []}
    for seed in range(3):       # the sentences of a single life can favour the sleepless one by chance
        days = [build_lessons(120, 10 * seed + i, {g: LESSONS[g]}, {"name": REFERENCES["name"]}) for i, g in enumerate(("describe", "remove", "tell", "add"))]
        for nights in (False, True):
            ear = Listener(model, seed=1 + seed)
            for day in days:
                ear.spend_day(day)
                if nights:
                    ear.sleep(120)
            kept[nights].append(understood(ear, days[0]))
            assert len(ear.memories) == ear.ROOM and ear.heard == 480   # dreams are not new memories
            assert ear.wants.net.verify_dales_law() and ear.plays.net.verify_dales_law()
    assert min(kept[True]) > 0.8 and np.mean(kept[True]) > np.mean(kept[False]) + 0.15


def test_memories_for_the_night_survive_saving(talk, tmp_path):
    talk.save(tmp_path / "talk.npz")
    loaded = Conversation.load(tmp_path / "talk.npz").listener
    ear = talk.listener
    assert (loaded.memories, loaded.heard, loaded.content) == (ear.memories, ear.heard, ear.content) and ear.memories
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


def test_repeated_rephrasings_move_the_current_words_and_answer_from_the_current_scene(talk, tmp_path):
    # The speaker puts the quality before the object. Each correction concerns a different thing.
    for thing, quality in (("bell", "hard"), ("ice", "cold")):
        talk.start_over()
        talk.say(f"i see a {thing} .")
        talk.say(f"{quality} zendu viska {thing} ?")
        talk.say(f"in other words , is the {thing} {quality} ?")
    talk.sleep()
    talk.save(tmp_path / "talk.npz")
    again = Conversation.load(tmp_path / "talk.npz")
    question = "hot zendu viska apple ?"
    assert again.listener.plain(question.split()) == "is the apple hot ?".split()
    again.say("i see a apple .")
    assert again.say(question).text.startswith("no ,")
    again.say("the apple is hot now .")
    assert again.say(question).text.startswith("yes ,")


def test_rephrasing_needs_different_examples_and_agreement(talk):
    ear = talk.listener
    probe = "the coffee zundu kala ?".split()

    def correct(thing, sense):
        ear.compare(f"the {thing} zundu kala ?".split(), f"how does the {thing} {sense} ?".split())

    correct("ice", "taste")
    correct("ice", "taste")
    assert ear.plain(probe) == probe
    correct("bread", "taste")
    assert ear.plain(probe) == "how does the coffee taste ?".split()
    for other in ("the coffee zundu kala .", "the sweet zundu kala ?", "the coffee zundu kala ? what ?",
                  "the coffee zundu kala now ?", "the coffee zundu nala ?"):
        assert ear.plain(other.split()) == other.split()
    corrected = copy.deepcopy(ear)
    corrected.compare("the apple zundu kala ?".split(), "how does the apple look ?".split())
    assert corrected.plain(probe) == probe
    assert ear.plain(probe) == "how does the coffee taste ?".split()


def test_a_change_of_subject_or_polarity_is_not_a_rephrasing(talk):
    for first, second in [
        ("the apple zundu kala ?", "how does the ice taste ?"),
        ("the apple zundu kala ?", "is the apple hot ?"),
        ("hot zundu kala apple ?", "is the apple not hot ?"),
        ("hot zundu kala apple ?", "the apple is hot ."),
        ("the apple zundu kala ?", "how does the apple look ? is it hot ?"),
        ("the apple zundu kala ?", "the apple zundu kala ?"),
        ("is the apple hot ?", "is the apple hot ?"),
    ]:
        ear = copy.deepcopy(talk.listener)
        ear.compare(first.split(), second.split())
        assert not ear.rephrasings


def test_an_answer_that_was_wrong_for_other_reasons_teaches_no_wording(talk):
    talk.say("i see a apple and a bell .")
    talk.say("is the apple hot ?")
    talk.say("in other words , is the apple hot ?")
    assert not talk.listener.mistaken
    assert talk.say("in other words").text is not None and talk.say("in other words , .").text is not None


def test_whether_what_was_said_is_so(talk):
    talk.say("i see a apple and a coffee .")
    assert talk.say("she says the apple is hot . is that true ?").text.endswith("no , the apple is cold .")
    assert talk.say("is the apple hot ?").text == "no , the apple is cold ."     # it did not take their word for it
    talk.say("the apple is hot now .")
    assert talk.say("is the apple hot ?").text == "yes , the apple is hot ."


def test_a_thing_can_be_named_first_and_described_after(talk):
    talk.say("i see a bell .")
    assert talk.say("there is a dax .").text == "what does dax mean ?"
    assert talk.say("it is cold and soft .").text == "okay , the dax is cold ."
    assert talk.say("is the dax hard ?").text == "no , the dax is soft ."


def test_it_is_what_was_just_mentioned(talk):
    talk.say("i see a apple and a coffee .")
    talk.say("i like the apple .")
    assert talk.scene == ["apple", "coffee"]
    assert talk.say("is it hot ?").text == "no , the apple is cold ."
    talk.say("the coffee is gone .")
    assert talk.say("was it hot ?").text == "yes , the coffee is hot ."


def test_mentioning_describing_and_leaving_are_told_apart(talk):
    talk.say("i see a apple and a bell .")
    assert talk.say("let us talk about the apple .").text.startswith("it is the apple , it looks")
    assert talk.say("i carry the bell .").text == "i see the bell ."
    assert talk.scene == ["apple", "bell"]
    assert talk.say("where is the bell ? it is gone .").text.endswith("okay , the bell is gone .")
    assert talk.scene == ["apple"]


def test_familiar_words_are_not_what_gets_explained(talk):
    talk.say("i see a apple and a snow .")
    assert talk.say("let me teach you a word , blicky , it means cold .").text == "okay , blicky means cold ."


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
