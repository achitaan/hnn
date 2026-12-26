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


def test_it_means_the_thing_talked_about(taught):
    taught.think_turn("i see a fire , a ice , a rock . i touch the hot one .", reset=True)
    assert taught.think_turn("is it safe ?").attended_slot == 0


def test_causal_question_keeps_the_object_asked_about(taught):
    from neurogenesis.transformer.reasoning import play_with_things

    model = copy.deepcopy(taught)
    play_with_things(model, 42)
    answer = model.think_and_generate("i see a fire , a ice . is the fire hot ?")
    assert answer.attended_slot == 0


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
