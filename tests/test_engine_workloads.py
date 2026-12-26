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
