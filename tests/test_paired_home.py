import json
from pathlib import Path

import pytest

from neurogenesis.against_llm.paired_home import compare, report


def test_home_archive_pairs_only_matching_tasks():
    runs = json.loads(Path("results/against_qwen_new_world.json").read_text())["runs"]
    results = report(runs)
    thinking = results["thinking"]
    assert thinking["brain minus model"]["right"] == [216, 197]
    assert thinking["measuring only"]["right"] == [44, 20]
    other = thinking["other errands"]
    assert other["right"] == [172, 177] and other["asked"] == 192
    assert other["difference"]["low"] < 0 < other["difference"]["high"]
    journal = thinking["whole minus last three days"]
    assert journal["missing"] == [("1003", "reach")]
    assert journal["asked"] == 79 and journal["right"] == [64, 51]
    assert journal["difference"]["mean"] == pytest.approx((1 / 9 + 1.2) / 8)
    assert results["no thinking"]["brain minus model"]["right"] == [216, 85]


def test_unmatched_or_truncated_home_runs_are_not_paired():
    run = {"part": "home", "words_of": "v1", "marks": {"1": {"a": "11"}, "2": {"a": "01"}}}
    for changed in ({"part": "talk"}, {"words_of": "v2"}, {"marks": {"2": {"a": "11"}}},
                    {"marks": {"1": {"a": "1"}, "2": {"a": "01"}}}):
        with pytest.raises(ValueError):
            compare(run, {**run, **changed}, {"a"}, 2)
