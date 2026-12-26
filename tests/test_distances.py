"""Controls for teaching different distances with exactly the same words."""

from collections import Counter
from itertools import combinations

import pytest

from neurogenesis.transformer import distance_benchmark as study
from neurogenesis.transformer.direction_benchmark import Scene
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.word_learning import training_pairs


def test_points_change_but_lesson_wording_order_and_pairs_stay_fixed():
    lessons = study.training(1)
    assert lessons == study.training(1)
    assert Counter(t.word for t in lessons) == {w: 75 for w in ("wug", "blick", "zup", "dax")}
    pairs = training_pairs(build_reasoning_datasets(seed=1)["train"])
    for trial in lessons:
        a, b = trial.lesson(False), trial.lesson(True)
        assert a.prompt == b.prompt and a.action == b.action
        assert a.action in ("touch_feel", "listen_hear", "look_see")
        assert abs(a.target_slot - b.target_slot) == 1
        assert 0 <= b.target_slot < len(a.scene)
        assert all(frozenset(p) in pairs for p in combinations(a.scene, 2))
    for trial in study.questions(1):
        for swap in (False, True):
            q = trial.lesson(swap)
            obj = q.scene[q.target_slot]
            assert all(frozenset((obj, r)) not in pairs for r in q.scene if r != obj)


def _examples(monkeypatch):
    scene = Scene(("coin", "rock"), ("fire", "ice"), ("hot", "cold"))
    monkeypatch.setattr(study, "scenes", lambda seed: [scene])
    return study.questions(1)


def test_both_word_assignments_and_both_directions(monkeypatch):
    test = _examples(monkeypatch)
    assert len({t.first.prompt for t in test}) == len(test) == 32
    refs = []
    for trial in test:
        def direct(scene, question):
            assert question in ("i touch the hot one", "i touch the cold one")
            return scene.index("fire" if "hot" in question else "ice")

        refs.append(trial.reference(direct))
        assert {trial.first.scene[i] for i in (trial.first.target_slot, trial.alternate_slot)} == {"coin", "rock"}
    assert study.offsets(test, refs, False) == {"wug": -2, "zup": -1, "blick": 2, "dax": 1}
    assert study.offsets(test, refs, True) == {"wug": -1, "zup": -2, "blick": 1, "dax": 2}
    # With a constant prediction the most frequent shift cannot use a true reference.
    assert study.offsets(test, [0] * len(test), False)["wug"] >= 0


def test_constant_word_meanings_fail_the_paired_measure(monkeypatch):
    test = _examples(monkeypatch)
    original = [t.first.target_slot for t in test]
    changed = [t.alternate_slot for t in test]
    assert set(study.rates([original, changed], test).values()) == {1.}
    assert study.rates([original, original], test) == {
        "accuracy": 0.5, "one": 0.5, "two": 0.5, "switched": 0., "both_correct": 0., "both_placements": 0.,
    }
    far = [t.alternate_slot if t.word in ("dax", "zup") else t.first.target_slot for t in test]
    assert study.rates([far, far], test) == {
        "accuracy": 0.5, "one": 0., "two": 1., "switched": 0., "both_correct": 0., "both_placements": 0.,
    }
    # Always choose the positions that would be right for the first of the two rows.
    positions = [[a for a in row[::2] for _ in range(2)] for row in (original, changed)]
    result = study.rates(positions, test)
    assert result["both_correct"] == .5 and result["both_placements"] == 0.
    with pytest.raises(ValueError, match="both placements"):
        study.rates([original[:-1], changed[:-1]], test[:-1])
    with pytest.raises(ValueError, match="both copies"):
        study.rates([original], test)


def test_compare_the_same_seeds_and_keep_the_sign():
    def score(x):
        return dict.fromkeys(("one", "two", "accuracy", "switched", "both_correct", "both_placements"), x)

    rows = [dict(seed=i, scores=dict(operations=score(i / 8), offset=score(i / 8 + .25), together=score(.25), position=score(0.)))
            for i in range(1, 5)]
    result = study.summarize(rows)["both_correct"]
    assert result["operations_minus_offset"] == dict.fromkeys(("mean", "low", "high"), -.25)
    assert result["operations_minus_together"]["mean"] == .0625
    with pytest.raises(ValueError, match="each development seed"):
        study.summarize(rows[:3] + rows[:1])
