"""Controls for comparing learned operations after training the other skills."""

from types import SimpleNamespace

import numpy as np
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


def test_mixed_trials_count_answers_and_skip_inapplicable_skill(tmp_path, monkeypatch):
    from neurogenesis.mind import benchmark as mixed

    asks = "mixed: asks what a new thing is"
    fetched = "mixed: fetched, then asked"
    changed = "mixed: fetched, then happens"
    # The examiner records asking about a new object directly, outside its log.
    marks = {asks: [(True, False)], fetched: [(True, True)], changed: [(True, True), (False, True)]}
    entries = [(fetched, True, "is it hot ?", "yes .")]
    examiner = SimpleNamespace(marks=marks, log=entries, events=lambda told: None,
                               plans=lambda: None, real_things=lambda new: None)
    mind = SimpleNamespace(model=object())
    monkeypatch.setattr(mixed, "Examiner", lambda *args: examiner)
    monkeypatch.setattr(mixed, "_wishes", lambda *args: [])
    monkeypatch.setattr(mixed, "evaluate", lambda *args: {})
    log = []
    original = mixed.test_one_talk(mind, 1, False, log)
    assert log == entries
    assert original["one_talk: right skill"][asks] == 1

    monkeypatch.setattr(benchmark, "prepare", lambda *args: None)
    monkeypatch.setattr(benchmark, "get_mind", lambda *args: mind)
    monkeypatch.setattr(benchmark, "_check", lambda *args: None)
    for name in ("choose_objects", "combined", "evaluate"):
        monkeypatch.setattr(benchmark, name, lambda *args: {})
    monkeypatch.setattr(benchmark, "follow_ups", lambda *args, **kwargs: 0.5)
    row = benchmark.run_job((tmp_path, 1, "operations"))
    assert row["one_talk_trials"] == {asks: 1, fetched: 1, changed: 2}
    assert row["scores"]["one_talk: right skill"] == {fetched: 1, changed: 0.5}
    assert row["scores"]["one_talk: right answer"] == original["one_talk: right answer"] == {
        asks: 0, fetched: 1, changed: 1,
    }


@pytest.mark.parametrize("way", ["together", "operations"])
def test_direction_comparison_keeps_changed_wrong_choices(tmp_path, monkeypatch, way):
    # The two checkpoints have equal scores but never pick the same object.
    # Both copies learn to give the same answer for the invented words.
    scene = benchmark.directions.Scene(("apple", "coffee"), ("fire", "ice"), ("hot", "cold"))
    monkeypatch.setattr(benchmark.directions, "scenes", lambda seed: [scene])
    monkeypatch.setattr(benchmark, "build_reasoning_datasets", lambda seed: {"train": []})
    monkeypatch.setattr(benchmark, "build_word_lessons", lambda *a, **kw: [None] * 300)
    monkeypatch.setattr(benchmark, "prepare", lambda *args: None)
    monkeypatch.setattr(benchmark, "_check", lambda *args: None)
    before, after = (SimpleNamespace(choice=i, rng=np.random.default_rng(i)) for i in (0, 1))
    monkeypatch.setattr(benchmark.SpikingCorticalTransformer, "load_checkpoint", lambda path: before)
    monkeypatch.setattr(benchmark, "get_mind", lambda *args: SimpleNamespace(model=after))
    monkeypatch.setattr(benchmark.directions, "ask", lambda model: lambda scene, question: model.choice)
    taught = []

    def teach(model, lessons, *, rng):
        if way == "together":
            assert rng.bit_generator.state == np.random.default_rng(0).bit_generator.state
        else:
            assert rng is None
        taught.append((model.choice, len(lessons)))
        return SimpleNamespace(choice=2)

    monkeypatch.setattr(benchmark, "teach_invented", teach)
    row = benchmark.directions_job((tmp_path, 1, way))
    assert taught == [(0, 300), (1, 300)]
    assert row["trials_per_condition"] == 16
    for kind in ("direct", "twice"):
        assert row["scores"][kind]["before"] == row["scores"][kind]["after"] == .25
        assert row["matched"][kind]["changed_choices"] == 16
        assert row["matched"][kind]["questions"] == {"both": 0, "before_only": 4, "after_only": 4, "neither": 8}
        assert row["matched"][kind]["groups"]["neither"] == 4
    assert row["matched"]["invented"]["changed_choices"] == 0
    assert row["matched"]["invented"]["questions"]["both"] == 4


def test_paired_lessons_leave_both_generators_untouched():
    model = SimpleNamespace(operations=None, heard_words=[], hear=lambda _: [], WORD_LR=.1, WORD_LR_END=.01,
                            rng=np.random.default_rng(1))
    stream = np.random.default_rng(2)
    learner = benchmark.teach_invented(model, [], rng=stream)
    assert learner.rng.random() == np.random.default_rng(2).random()
    assert model.rng.random() == np.random.default_rng(1).random()
    assert stream.random() == np.random.default_rng(2).random()


def test_invented_lessons_reject_simultaneous_spikes():
    model = SimpleNamespace(operations=None, heard_words=[], hear=lambda _: [], WORD_LR=.1, WORD_LR_END=.01,
                            learn_words=lambda *args: 1)
    with pytest.raises(AssertionError, match="simultaneous"):
        benchmark.teach_invented(model, [object()])


@pytest.mark.parametrize("ties, signs, error", [(1, True, "simultaneous"), (0, False, "Dale")])
def test_joint_pretraining_rejects_invalid_models(monkeypatch, ties, signs, error):
    from neurogenesis.transformer import whole_brain_benchmark as whole

    net = SimpleNamespace(verify_dales_law=lambda: signs)
    model = SimpleNamespace(cortex=net, sensory_brain=SimpleNamespace(net=net))
    run = {"model": model, "summary": {"pretrain_simultaneous_ties": ties}}
    monkeypatch.setattr(whole, "pretrain_neurogenesis_gpt", lambda **kw: run)
    with pytest.raises(AssertionError, match=error):
        whole.raise_brain("words", 1)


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
