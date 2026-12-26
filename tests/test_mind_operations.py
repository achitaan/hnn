"""Controls for comparing learned operations after training the other skills."""

from types import SimpleNamespace

import pytest

from neurogenesis.conversation.conversation import Listener
from neurogenesis.mind import added_benchmark, operations_benchmark as benchmark


def test_shared_word_kinds_appear_only_after_training(tmp_path, monkeypatch):
    from neurogenesis.conversation import benchmark as conversation

    final = tmp_path / "1" / "word_kinds.npz"
    events = []

    class TinyKinds:
        def __init__(self, seed):
            events.append(seed)

        def listen(self, words):
            events.append(words)

        def save(self, path):
            path.write_bytes(b"first part")
            assert not final.exists()
            path.write_bytes(b"finished")

        @staticmethod
        def load(path):
            return path.read_bytes()

    monkeypatch.setattr(conversation, "WordKinds", TinyKinds)
    monkeypatch.setattr(conversation, "heard_speech", lambda: "lessons")
    for _ in range(2):
        assert conversation.kinds_heard(1, tmp_path) == b"finished"
    assert events == [1, "lessons"]


def trials():
    return [
        {"way": way, "seed": seed, "scores": {"talk": {"right": value}}}
        for way, seed, value in (
            ("together", 1, 0.25), ("together", 2, 0.5),
            ("operations", 2, 0.75), ("operations", 1, 0.5),
        )
    ]


def test_operations_comparison_pairs_by_seed():
    change = benchmark.summarize(trials(), (1, 2))["talk"]["right"]["operations_minus_together"]
    assert change == {"mean": 0.25, "low": 0.25, "high": 0.25}


def test_operations_comparison_requires_all_observations_once():
    rows = trials()
    for invalid in [rows[:-1], rows + rows[:1]]:
        with pytest.raises(ValueError, match="one score"):
            benchmark.summarize(invalid, (1, 2))
    rows[0]["scores"]["talk"].clear()
    with pytest.raises(ValueError, match="measurements"):
        benchmark.summarize(rows, (1, 2))


def test_operations_comparison_rejects_a_misplaced_checkpoint():
    brain = SimpleNamespace(seed=1, learned_attention=True, operations=None)
    for seed, way in [(1, "operations"), (2, "together")]:
        with pytest.raises(ValueError, match="checkpoint"):
            benchmark._check(brain, seed, way)


def test_ablation_is_local_to_one_listener(monkeypatch, tmp_path):
    original = Listener.EXPECTS
    monkeypatch.setattr(added_benchmark, "get_mind", lambda *args: SimpleNamespace(listener=object.__new__(Listener)))
    monkeypatch.setattr(added_benchmark, "only_talk", lambda mind: mind)
    monkeypatch.setattr(added_benchmark, "follow_ups", lambda mind, *args, **kwargs: float(bool(mind.listener.EXPECTS)))
    for way, score in [("without", 0.0), ("follow_ups", 1.0)]:
        row = added_benchmark.run_job((1, way, "asked again", tmp_path, False, 5))
        assert row["scores"]["asked again"] == score
        assert Listener.EXPECTS is original and original


@pytest.mark.parametrize("args", [["--seeds", "1", "1"], ["--conversations", "0"], ["--workers", "0"]])
def test_ablation_rejects_invalid_runs_before_training(args):
    with pytest.raises(SystemExit) as exc:
        added_benchmark.main(args)
    assert exc.value.code == 2
