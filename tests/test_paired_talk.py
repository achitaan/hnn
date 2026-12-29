import pytest

from neurogenesis.against_llm.paired_talk import compare


def trial(seed, x, y):
    return {"seed": seed, "marks": {"a": x, "b": y}}


def test_score_questions_and_kinds_separately():
    rows = [trial(1, {"x": "111", "y": "0"}, {"y": "1", "x": "010"}),
            trial(2, {"x": "110", "y": "0"}, {"x": "010", "y": "0"})]
    r = compare(rows, "a", "b")
    assert r["total"] == {"asked": 8, "both": 2, "left_only": 3, "right_only": 1, "neither": 2}
    assert r["by_kind"]["y"]["right_only"] == 1
    assert r["equal_questions"]["difference"]["mean"] == .25
    assert r["equal_kinds"]["difference"]["mean"] == pytest.approx(0)


def test_require_distinct_lives_and_matching_questions():
    a = {"x": "011"}
    first = trial(1, a, a)
    for second in (first, {"seed": 2, "marks": {"a": a}},
                   trial(2, a, {"y": "011"}), trial(2, a, {"x": "01"}),
                   trial(2, a, {"x": "01?"}), trial(2, {"x": ""}, {"x": ""})):
        with pytest.raises(ValueError):
            compare([first, second], "a", "b")
