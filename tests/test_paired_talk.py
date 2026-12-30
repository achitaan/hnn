import hashlib
import json
from collections import Counter
from io import BytesIO

import pytest

from benchmarks.talk import replay
from neurogenesis.against_llm import days_of_talk as talk
from neurogenesis.against_llm.paired_talk import compare


def trial(seed, x, y):
    return {"seed": seed, "marks": {"a": x, "b": y}}


def test_score_questions_and_kinds_separately():
    rows = [
        trial(1, {"x": "111", "y": "0"}, {"y": "1", "x": "010"}),
        trial(2, {"x": "110", "y": "0"}, {"x": "010", "y": "0"}),
    ]
    r = compare(rows, "a", "b")
    assert r["total"] == {"asked": 8, "both": 2, "left_only": 3, "right_only": 1, "neither": 2}
    assert r["by_kind"]["y"]["right_only"] == 1
    assert r["equal_questions"]["difference"]["mean"] == 0.25
    assert r["equal_kinds"]["difference"]["mean"] == pytest.approx(0)


def test_require_distinct_lives_and_matching_questions():
    a = {"x": "011"}
    first = trial(1, a, a)
    for second in (
        first,
        {"seed": 2, "marks": {"a": a}},
        trial(2, a, {"y": "011"}),
        trial(2, a, {"x": "01"}),
        trial(2, a, {"x": "01?"}),
        trial(2, {"x": ""}, {"x": ""}),
    ):
        with pytest.raises(ValueError):
            compare([first, second], "a", "b")


def test_archive_covers_the_same_questions_and_histories():
    data = json.loads(replay.RESULTS.read_text())
    assert not data["final"] and data["history"] == "all"
    assert list(data["sets"]) == ["SECOND", "THIRD"]
    prompts = {}
    for wording, rows in data["sets"].items():
        settings = {"original", "updated", *replay.MODELS}
        if wording == "SECOND":
            settings.update({"phrasing", "recall"})
        assert [r["seed"] for r in rows] == [1, 2, 3, 4]
        for row in rows:
            seed = row["seed"]
            days = talk.make_days(seed, wording)
            prompts[f"{wording}-{seed}"] = [
                talk.written_down(days, "all"),
                [replay.user_message(q) for q in days.asked],
            ]
            assert hashlib.sha256(json.dumps(days.talks).encode()).hexdigest() == row["history_sha256"]
            assert set(row["marks"]) == settings
            lengths = Counter(q.kind for q in days.asked)
            assert len(days.asked) == 121
            for marks in row["marks"].values():
                assert {k: len(x) for k, x in marks.items()} == lengths
        for setting in settings:
            assert compare(rows, "updated", setting)["total"]["asked"] == 484
    packed = json.dumps(prompts, separators=(",", ":")).encode()
    assert hashlib.sha256(packed).hexdigest() == data["system_and_user_sha256"]


@pytest.mark.parametrize("mode", replay.MODELS)
def test_replay_sends_the_history_and_keeps_only_the_answer(mode, monkeypatch):
    days = talk.make_days(1, "SECOND")
    days.asked = days.asked[-2:]
    messages = []

    def reply(req, timeout):
        body = json.loads(req.data)
        assert body["max_tokens"] == (4416 if mode.endswith("thinking") else 320)
        assert body.get("presence_penalty", 0) == (1.5 if mode == "small_thinking" else 0)
        system, user = body["messages"]
        assert system == {"role": "system", "content": talk.written_down(days, "all")}
        messages.append(user["content"])
        message = {"content": "[source]\nyes .\nextra", "reasoning": "unused"}
        choice = {"message": message, "finish_reason": "stop"}
        return BytesIO(json.dumps({"choices": [choice]}).encode())

    monkeypatch.setattr(replay, "urlopen", reply)
    assert replay.model_answers(days, mode) == ["yes .", "yes ."]
    assert sorted(messages) == sorted(replay.user_message(q) for q in days.asked)
