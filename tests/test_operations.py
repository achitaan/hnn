"""What "not" and "next to" do can be learned from pointing."""

import copy

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.transformer.curriculum import everything_on, teach_words
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.fair_benchmark import choose_objects
from neurogenesis.transformer.operations import Operations, described_things
from neurogenesis.transformer.operations_benchmark import combined, invented_words
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.word_learning import FIRST_KINDS_MIX, build_word_lessons


@pytest.fixture(scope="module")
def taught():
    train = build_reasoning_datasets(seed=42)["train"]
    model = SpikingCorticalTransformer(
        NeuroGenesisBrain.load("checkpoints/stage_6.npz"), seed=42, learned_attention=True, learned_operations=True)
    lessons = build_word_lessons(train, 6000, 42, FIRST_KINDS_MIX) + build_word_lessons(train, 1500, 43)
    assert teach_words(model, lessons, first_words=6000) == 0
    return model


def test_words_split_at_each_described_thing():
    hot, first = np.array([0.9, 0.1, 0.2]), np.eye(3)[0]
    words = "i touch the one next to the hot one".split()
    out = described_things(words, {"touch": None, "hot": hot, "first": first}, None, 3)
    assert len(out) == 1 and out[0][0] == ["i", "the", "one", "next", "to", "the"]
    (heard, _), = described_things(["the", "hot", "one"], {"hot": hot}, None, 3, lesson=True)
    assert heard == ["the", "one"]
    (waiting, place), = described_things(["the", "other", "one"], {}, 1, 3)
    assert waiting == ["the", "other", "one"] and place.tolist() == [0, 1, 0]


def test_a_new_kind_of_step_is_learned_from_pointing():
    ops, rng = Operations(), np.random.default_rng(0)
    for _ in range(100):
        at = int(rng.integers(2))
        ops.learn([(["blick"], np.eye(4)[at])], at + 2, 0.2)
    assert [int(np.argmax(ops.evidence([(["blick"], np.eye(4)[at])]))) for at in (0, 1)] == [2, 3]


def test_effects_apply_in_turn():
    ops = Operations()
    ops.weights = {"not": np.eye(8)[0] * -2, "after": np.eye(8)[5] - np.eye(8)[4], "the": np.zeros(8)}
    hot = np.array([0.0, 0.9, 0.8])
    assert int(np.argmax(ops.evidence([(["the", "not"], hot)]))) == 0
    assert int(np.argmax(ops.evidence([(["after", "the", "not"], hot)]))) == 1
    assert int(np.argmax(ops.evidence([(["after", "the", "after", "the"], np.eye(3)[0])]))) == 2


def test_one_is_not_learned_as_not(taught):
    weights = taught.operations.weights
    assert np.abs(weights["one"]).max() < 0.3 * np.abs(weights["not"]).max()


def test_operations_are_opt_in():
    assert not everything_on(0).get("learned_operations", False)
    assert everything_on(0)["watches_events"]
    with pytest.raises(ValueError, match="learned_attention"):
        SpikingCorticalTransformer(learned_operations=True)


def test_combinations_that_no_lesson_has(taught):
    for kind, right in combined(taught, 42).items():
        assert right > 0.7, kind


def test_not_and_next_to_come_from_lessons_alone(taught):
    untaught = copy.deepcopy(taught)
    untaught.operations = Operations()
    before, after = choose_objects(untaught, 42, per_kind=40), choose_objects(taught, 42, per_kind=40)
    for kind in ("not", "relation", "other"):
        assert before[kind] < 0.2 and after[kind] > 0.8
    assert "not" not in dict(taught.hear(["not"]))


def test_invented_words_are_learned(taught):
    assert invented_words(taught, 42, n_questions=60) > 0.85


def test_saving_keeps_what_was_learned(taught, tmp_path):
    taught.save_checkpoint(tmp_path / "b.npz")
    again = SpikingCorticalTransformer.load_checkpoint(tmp_path / "b.npz")
    q = "i see a fire , a ice , a rock . i touch the one that is not hard ."
    assert again.think_and_generate(q).generated_text == taught.think_and_generate(q).generated_text
    assert again.operations.weights.keys() == taught.operations.weights.keys()
    for word, weights in taught.operations.weights.items():
        np.testing.assert_array_equal(again.operations.weights[word], weights)


def test_it_means_the_thing_talked_about(taught):
    taught.think_turn("i see a fire , a ice , a rock . i touch the hot one .", reset=True)
    assert taught.think_turn("is it safe ?").attended_slot == 0


def test_relations_can_start_from_a_pronoun(taught):
    model = copy.deepcopy(taught)
    # Isolate the reference from how well this learner acquired the word.
    model.operations.weights["beside"] = np.array([0., 0., 0., 1., -1., 1., 0., 0.])
    for name, target in (("fire", 1), ("rock", 2)):
        for phrase in ("the one beside it", "something beside it", "the one beside that"):
            model.think_turn(f"i see a fire , a ice , a bell , a rock . i touch the {name} .", reset=True)
            res = model.think_turn(f"i touch {phrase} .")
            assert res.attended_slot == target and res.simultaneous_count == 0
    assert model.think_turn("i touch that fire .").attended_slot == 0
    for phrase in ("is it not hot ?", "is that not hot ?"):
        assert model.think_turn(phrase).attended_slot == 0
    assert model.think_turn("i touch the thing that is cold .").attended_slot == 1


def test_causal_question_keeps_the_object_asked_about(taught):
    from neurogenesis.transformer.reasoning import play_with_things

    model = copy.deepcopy(taught)
    play_with_things(model, 42)
    answer = model.think_and_generate("i see a fire , a ice . is the fire hot ?")
    assert answer.attended_slot == 0
    after = model.think_and_generate("i see a water , a bell , a pillow , a fire . i cool the water . i touch it .")
    assert after.imagined_events == ("cool",)
    assert after.attended_slot == 0 and after.simultaneous_count == 0


def test_untold_folds_keep_independent_copies_of_learned_operations(taught, monkeypatch):
    from neurogenesis.transformer import fair_benchmark

    # Isolate the fold construction from the later speaking lessons.
    monkeypatch.setattr(fair_benchmark, "hear_episodes", lambda *args: None)
    monkeypatch.setattr(SpikingCorticalTransformer, "consolidate_sleep", lambda *args, **kwargs: None)
    learner, withheld = next(fair_benchmark.untold_learners(taught, seed=42))
    assert withheld and learner.heard_words == taught.heard_words
    assert learner.operations is not taught.operations
    np.testing.assert_array_equal(learner.operations.weights["not"], taught.operations.weights["not"])
    assert not np.shares_memory(learner.operations.weights["not"], taught.operations.weights["not"])


def test_conversation_reads_the_induced_step_even_when_one_side_is_weaker():
    from neurogenesis.transformer.operations import STEPS

    ops = Operations()
    for label, changes, meaning in (
        ("leftward", {-1: .75}, "rel_left"),
        ("rightward", {1: .75}, "rel_right"),
        ("left_with_tied_alternatives", {-1: .8, 0: -1.2}, "rel_left"),
        ("neighbour", {-1: .8, 0: -1.2, 1: .1}, "rel_adjacent"),
        ("alternative", {0: -1.2}, "rel_other"),
        ("invented", {2: .9}, None),
        ("weak", {1: .01}, None),
    ):
        ops.weights[label] = np.array([0., *(changes.get(k, 0.) for k in STEPS)])
        assert ops.conversation_relation(label) == meaning
    assert ops.conversation_relation("unknown") is None


def test_conversation_keeps_relations_instead_of_relearning_a_fixed_position(taught, tmp_path):
    from neurogenesis.conversation.conversation import Conversation, Listener, revisit_relations
    from neurogenesis.conversation.lessons import IDENTIFY, PHRASE, PICKS, Lesson, tag_reference
    from neurogenesis.transformer.operations import STEPS

    model = copy.deepcopy(taught)
    # A learned effect alone is insufficient. The listener also has to learn
    # which words pick an object and which are only part of the phrase.
    weights = np.array([0., *({-1: .7, 0: -1.2, 1: .6}.get(k, 0.) for k in STEPS)])
    model.operations.weights.update(glim=weights, ziff=weights.copy())
    assert revisit_relations(model, 42) == []
    listener = Listener(model)
    listener.notice([Lesson(IDENTIFY, ("glim", "ziff"), (PICKS, PHRASE))])
    assert listener.meaning("glim") == "rel_adjacent"
    assert listener.meaning("ziff") is None
    path = tmp_path / "conversation.npz"
    Conversation(model, listener).save(path)
    talk = Conversation.load(path)
    assert talk.listener.meaning("glim") == "rel_adjacent"
    assert talk.listener.meaning("ziff") is None
    talk.scene = ["apple", "bell", "ice", "fire"]
    for anchor, target in ((0, 1), (3, 2)):
        tagged = tag_reference("the one beside the {n}", n=talk.scene[anchor])
        words, parts = zip(*tagged)
        reference = ["glim" if w == "beside" else w for w in words]
        pointed = talk._point(reference, parts, "touch_feel")
        result = talk._think(*pointed, 0)
        assert result.attended_slot == target and result.simultaneous_count == 0


def test_learning_the_grammatical_role_of_not_keeps_its_effect_on_a_map(taught):
    from neurogenesis.conversation.conversation import Listener
    from neurogenesis.conversation.lessons import CONFIRM, TURNS, Lesson
    from neurogenesis.transformer.word_learning import NOT

    model = copy.deepcopy(taught)
    slots = model.encode_scene_to_working_memory(["fire", "ice"])

    def scores():
        described = model._described(["not", "hot"], slots, None)
        return model.operations.evidence(described)

    before = scores()
    listener = Listener(model)
    listener.notice([Lesson(CONFIRM, ("not",), (TURNS,))])
    assert listener.meaning("not") == NOT
    np.testing.assert_array_equal(scores(), before)
    assert np.argmax(before) == 1
