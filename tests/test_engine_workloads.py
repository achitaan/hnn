"""Check that the application comparison actually runs the native learning path."""
import pytest

from benchmarks.engine import summarize, workloads
from neurogenesis.engine import network


def test_comparing_the_same_kernel_preserves_all_sorting_updates(tmp_path):
    lib = network._load_cpp_kernel()
    assert lib is not None
    report = workloads.compare("sort_1", tmp_path, 1, (lib, lib), repeats=2)
    assert report["calls"] == 2
    assert report["spikes"] > 0 and report["synaptic_ops"] > 0
    assert report["changed_weights"] > 0
    assert all(t > 0 for t in report["baseline_cpu_ns"] + report["candidate_cpu_ns"])
    assert network._LIB_CACHE is lib


def test_reducer_checks_paired_ratios_and_rejects_different_worker_outputs():
    def measurement(a, b, c):
        return dict(wall_ns=[a, b, c], cpu_ns=[a, b, c])

    row = dict(neurons=128, fanout=8, activity=.5, weak=0., pattern="sorted", learning=True,
               batch=2, reuse=False, workers=1, external_events=32, final_spikes=44,
               final_synaptic_ops=90, changed_weights=5, digest="same", wall_speedup=2., cpu_speedup=2.,
               baseline=measurement(2000, 4000, 8000), candidate=measurement(1000, 3000, 2000))
    threaded = dict(row, workers=2, baseline=measurement(1000, 2000, 4000),
                    candidate=measurement(500, 1500, 1000))
    report = dict(libraries={"baseline": "a", "candidate": "b"}, seed=2, bursts=1,
                  iterations=2, repeats=3, rows=[threaded, row])
    summary = summarize.reduce_reports([report])
    result = dict(zip(summary["columns"], summary["runs"][0]["cases"][0]))
    assert result["baseline_wall_us"] == .5 and result["candidate_wall_us"] == .25
    assert result["candidate_vs_one_worker"] == 2.
    threaded["digest"] = "changed"
    with pytest.raises(ValueError, match="Different result"):
        summarize.reduce_reports([report])
    threaded["digest"] = "same"
    # Median of the ratios differs from the ratio of medians here.
    row.update(baseline=measurement(2000, 3000, 8000))
    with pytest.raises(ValueError, match="Reported speedup"):
        row["wall_speedup"] = 1.5
        summarize.reduce_reports([report])


def test_scale_summary_uses_individual_calls_and_checks_cross_host_results():
    row = dict(mode="cap", neurons=128, fan_in=64, zeros=.8, layout="regular", calls=4,
               digest="weights and thresholds", changed_weights=250,
               baseline=dict(wall_ns=[4000, 8000], cpu_ns=[8000, 16000]),
               candidate=dict(wall_ns=[2000, 4000], cpu_ns=[4000, 8000]),
               wall_speedup=2., cpu_speedup=2.)
    report = dict(libraries={"baseline": "a", "candidate": "b"}, seed=2, repeats=2, rows=[row])
    summary = summarize.reduce_scaling([report, dict(report, host="another")])
    result = dict(zip(summary["columns"], summary["runs"][1]["cases"][0]))
    assert result["baseline_wall_us"] == 1.5 and result["candidate_cpu_us"] == 1.5
    other = dict(report, rows=[dict(row, digest="changed")])
    with pytest.raises(ValueError, match="thresholds"):
        summarize.reduce_scaling([report, other])


def test_public_runner_checks_independent_learning_after_each_round():
    from benchmarks.engine.batches import measure
    row = measure(128, 8, .5, True, size=3, workers=[1, 2], repeats=3, seed=2)
    assert row["changed_weights"] > 0 and row["speedup"][1] == 1.
    assert len(row["wall_ns"][2]) == 3 and len(row["history_sha256"]) == 64


@pytest.mark.parametrize(("name", "learning"), [("sort_1", False), ("experience", True), ("speak", False)])
def test_recorded_batches_preserve_serial_result_and_history(name, learning):
    from pathlib import Path
    from benchmarks.engine.replay_batches import measure

    examples = Path(__file__).resolve().parents[1] / "checkpoints"
    a = measure(name, examples, 4, [1, 2], 3)
    b = measure(name, examples, 4, [2, 1], 3)
    assert len(a["input_sha256"]) == (2 if name == "speak" else 4)
    assert a["spikes"] > 0 and a["synaptic_ops"] > 0
    assert a["learning"] is learning and bool(a["changed_weights"]) is learning
    for key in ("spikes", "synaptic_ops", "changed_weights", "history_sha256", "input_sha256"):
        assert a[key] == b[key]


def test_recorded_batches_reject_mismatched_original_and_incomplete_groups(tmp_path):
    from benchmarks.engine.batches import measure_copies
    from benchmarks.engine.replay_batches import capture, measure

    base, trains, settings, _, _ = capture("sort_1", tmp_path)
    with pytest.raises(AssertionError, match="original call"):
        measure_copies(base, trains, settings, [1, 2], 2, rotate=True, first=("other",))
    with pytest.raises(ValueError, match="multiple"):
        measure("sort_1", tmp_path, 5, [1, 2], 2)
    with pytest.raises(ValueError, match="distinct worker"):
        measure_copies(base, trains, settings, [2, 2], 2)
