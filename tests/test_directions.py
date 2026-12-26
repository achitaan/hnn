"""Controls that distinguish following a reference from picking a fixed endpoint."""

import itertools
from collections import Counter

import numpy as np
import pytest

from neurogenesis.transformer.direction_benchmark import PHRASES, Scene, blocks, endpoint_rule, paired_outcomes, scenes, score, summarize, two_steps
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.word_learning import WordLesson, training_pairs

ITEMS = [Scene(("apple", "coffee"), ("fire", "ice"), ("hot", "cold"))]


def test_original_counts_distinguish_the_reference_from_the_answer(monkeypatch):
    from neurogenesis.transformer import direction_benchmark as experiment

    scene = ("fire", "apple", "coffee")
    questions = [("a", 0), ("b", 1), ("c", 2)]
    monkeypatch.setattr(experiment, "combined_questions", lambda seed: {"group": [(scene, *q) for q in questions]})
    monkeypatch.setattr(experiment, "training_pairs", lambda train: {frozenset(("fire", "coffee"))})
    assert experiment.original_question_counts(1)["group"] == {
        "n": 3, "second_position": 1, "target_paired_in_training": 2,
    }


def test_held_out_targets_never_occurred_with_any_of_the_other_three():
    pairs = training_pairs(build_reasoning_datasets(seed=1)["train"])
    items = scenes(1)
    assert items == scenes(1)
    for targets, refs, qualities in items:
        assert len(set(targets + refs)) == 4
        assert qualities[0] != qualities[1]
        for a, b in itertools.combinations(targets + refs, 2):
            if a in targets:
                assert frozenset((a, b)) not in pairs


@pytest.mark.parametrize("kind", tuple(PHRASES))
def test_counterbalancing_keeps_both_candidate_answers_fixed(kind):
    seen = Counter()
    for group in blocks(ITEMS, kind):
        a, b, c, d = group
        assert a[0] == b[0] and c[0] == d[0] and a[0] != c[0]
        assert a[1] == c[1] and b[1] == d[1] and a[1] != b[1]
        assert a[2] == d[2] != b[2] == c[2]
        for scene, question, slot in group:
            ref = scene.index("fire" if "hot" in question else "ice")
            assert abs(ref - slot) == (0 if kind == "direct" else 2)
            seen[slot] += 1
            if kind != "direct":
                assert scene[slot] in ITEMS[0].targets and a[0][slot] == c[0][slot]
    assert seen == dict.fromkeys(range(4), 4)


def test_endpoint_shortcut_learns_only_from_the_demonstrations():
    # Deliberately reverse the directions, so hard-coding either meaning fails.
    names = ("apple", "coffee", "fire")
    choose = endpoint_rule([WordLesson("relation", "blick", names, 0, "touch_feel"),
                            WordLesson("relation", "wug", names, 2, "touch_feel")])
    assert choose(names, "blick") == 0 and choose(names, "wug") == 2
    assert choose(names, "after") == 2 and choose(names, "left of") == 0
    assert score(choose, ITEMS, "twice") == {
        "accuracy": 0.5, "endpoint": 1., "interior": 0., "both_qualities": 0., "both_orders": 0., "all_four": 0.,
    }
    with pytest.raises(ValueError, match="infer"):
        endpoint_rule([])


def test_completing_a_block_requires_both_the_reference_and_its_position():
    def reference(scene, question):
        return scene.index("fire" if "hot" in question else "ice")

    def two_steps(scene, question):
        return reference(scene, question) + (-2 if "left" in question else 2)

    assert set(score(reference, ITEMS, "direct").values()) == {1.}
    assert set(score(two_steps, ITEMS, "twice").values()) == {1.}
    assert score(reference, ITEMS, "twice")["accuracy"] == 0.


def test_two_steps_stop_at_edges_without_wrapping_or_using_the_target():
    direct = np.tile(np.arange(4, dtype=np.uint8), 2)
    endpoints = np.repeat([0, 3], 4)
    selected, outside = two_steps(direct, endpoints)
    np.testing.assert_array_equal(selected, [0, 0, 0, 1, 2, 3, 3, 3])
    np.testing.assert_array_equal(outside, [True, True, False, False, False, False, True, True])
    with pytest.raises(ValueError, match="each question"):
        two_steps(direct, endpoints[1:])
    with pytest.raises(ValueError, match="four-object"):
        two_steps(direct, np.ones_like(endpoints))


def test_reference_control_uses_the_model_answer_even_if_wrong():
    answers = {}
    score(lambda scene, q: scene.index("fire"), ITEMS, "direct", answers=answers)
    score(lambda scene, q: 0 if "left" in q else 3, ITEMS, "twice", answers=answers)
    moved, outside = two_steps(answers["direct"], answers["twice"])
    targets = [t for group in blocks(ITEMS, "twice") for _, _, t in group]
    assert not outside.any()
    assert (moved == targets).sum() == 8


def test_equal_group_scores_can_come_from_different_groups():
    # Each condition passes one group and misses one question in the other.
    direct = np.array([[[True, True], [True, True]], [[False, True], [True, True]]])
    shifted = direct[::-1]
    pairs = paired_outcomes(direct, shifted)
    assert pairs["questions"] == {"both": 6, "direct_only": 1, "shifted_only": 1, "neither": 0}
    assert pairs["groups"] == {"both": 0, "direct_only": 1, "shifted_only": 1, "neither": 0}
    with pytest.raises(ValueError, match="matching groups"):
        paired_outcomes(direct, shifted[:1])


def test_trial_pairing_preserves_the_scene_and_quality():
    answers = {}

    def choose(scene, question):
        # Get every question about fire right and every question about ice wrong.
        ref = scene.index("fire")
        return ref + (-2 if "left" in question else 2 if "right" in question else 0)

    for kind in ("direct", "twice"):
        score(choose, ITEMS, kind, outcomes=answers)
    result = paired_outcomes(answers["direct"], answers["twice"])
    assert result["questions"] == {"both": 8, "direct_only": 0, "shifted_only": 0, "neither": 8}
    assert result["groups"]["neither"] == 4


def test_the_object_choice_is_invalid_if_two_spikes_share_a_time():
    from types import SimpleNamespace
    from neurogenesis.transformer.operations_benchmark import attended_slot

    model = SimpleNamespace(think_and_generate=lambda *a, **kw: SimpleNamespace(attended_slot=0, simultaneous_count=1))
    with pytest.raises(AssertionError, match="simultaneous spikes"):
        attended_slot(model, "i see a fire , a ice . i touch the hot one .")


def test_comparison_uses_seed_means_and_fails_on_duplicate_brains():
    def row(seed, value):
        return {"seed": seed, "scores": {k: {"twice": {"accuracy": v}} for k, v in
                                         (("listed", .1), ("learned", value), ("endpoint", .5))}}

    summary = summarize([row(2, .5), row(1, 1.)])["twice"]["accuracy"]
    assert summary["learned_minus_endpoint"]["mean"] == pytest.approx(0.25)
    rows = [row(2, .5), row(1, 1.)]
    rows[0]["scores"]["reference_steps"] = {"twice": {"accuracy": .8}}
    with pytest.raises(ValueError, match="missing reference steps"):
        summarize(rows)
    rows[1]["scores"]["reference_steps"] = {"twice": {"accuracy": 1.}}
    assert summarize(rows)["twice"]["accuracy"]["learned_minus_reference_steps"]["mean"] == pytest.approx(-.15)
    with pytest.raises(ValueError, match="distinct"):
        summarize([row(1, 1.), row(1, .5)])
