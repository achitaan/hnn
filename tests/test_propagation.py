"""Sparse propagation experiments and the boundary between sums and firing."""
import json
import sys

import numpy as np
import pytest
from scipy import sparse

from benchmarks.propagation import reduce, run
from neurogenesis.engine.network import EventDrivenSpikingNetwork


@pytest.fixture(scope="module")
def kernels():
    return run.build(cuda=False)


@pytest.mark.parametrize("pattern", ["blocked", "random"])
def test_layouts_and_cpu_methods_on_the_same_spikes(kernels, pattern):
    n = 384  # partial last tile
    weights = run.projection(n, 24, pattern, seed=1)
    np.testing.assert_array_equal(np.diff(weights.indptr), 24)
    dense = weights.toarray()
    assert np.all((dense >= 0).all(axis=0) | (dense <= 0).all(axis=0))
    matrices, costs = run.prepare(weights, cuda=True)  # GPU layout only
    assert (matrices["bsr"].nnz == weights.nnz) == (pattern == "blocked")
    np.testing.assert_array_equal(matrices["bsr"].toarray(), dense)
    assert costs["active"]["gpu_bytes"] > costs["active"]["bytes"]

    offsets = matrices["tiles"]
    outgoing = matrices["active"]
    np.testing.assert_array_equal(offsets[::2], outgoing.indptr)
    for i in range(n):
        first, middle, last = offsets[2 * i:2 * i + 3]
        assert (outgoing.indices[first:middle] < run.TILE).all()
        assert (outgoing.indices[middle:last] >= run.TILE).all()

    for batch, active in ((1, 1), (4, 96)):
        ids = run.spike_ids(n, batch, active, seed=1)
        np.testing.assert_array_equal(run.pack(ids, n).sum(axis=1), active)
        record = run.run_case(kernels, matrices, ids, samples=1, cuda=False)
        assert record["active_edges"] == sum(int(outgoing.indptr[s + 1] - outgoing.indptr[s])
                                             for s in ids.ravel())
        assert set(record["results"]) == {f"cpu_{method}" for method in run.METHODS}
        for method in ("cpu_active", "cpu_active_dense"):
            assert record["results"][method]["changed_vs_ordered_fp32"] == 0


def test_roundoff_is_distinct_from_wrong_sums_or_wrong_order(kernels):
    w = np.zeros((8, 8), np.float32)
    w[4, :3] = [0.25, -0.25, 0.01234567]
    matrices, _ = run.prepare(sparse.csr_matrix(w), cuda=False)
    ids = np.array([[0, 1, 2], [0, 2, 1]], np.int32)
    ref = run.reference(matrices["active"], ids)
    assert ref.high[0, 4] == ref.high[1, 4] == w[4, 2]
    assert ref.ordered[0, 4] != ref.ordered[1, 4]
    for method in ("active", "active_dense"):
        result, _ = run.cpu(kernels, method, matrices[method], ids, None, samples=1)
        np.testing.assert_array_equal(result, ref.ordered)
    reversed_rows = ref.ordered[::-1]
    assert run.check(reversed_rows, ref, require_order=False)["changed_vs_ordered_fp32"] == 2
    with pytest.raises(AssertionError, match="ordered"):
        run.check(reversed_rows, ref, require_order=True)
    with pytest.raises(AssertionError, match="bound"):
        run.check(np.zeros_like(ref.ordered), ref, require_order=False)
    with pytest.raises(AssertionError, match="nonfinite"):
        run.check(np.full_like(ref.ordered, np.nan), ref, require_order=False)


def _impulses(backend, inhibitory_delay, learning):
    net = EventDrivenSpikingNetwork(seed=1)
    for name in ("exc", "inh", "target"):
        net.add_population(name, "test", 1, is_input=name != "target",
                           is_inhibitory=name == "inh", heterogeneity=0)
    net.add_projection("plus", "exc", "target", w_init_range=(1.125, 1.125),
                       delay_range=(1, 1), w_max=1.5)
    net.add_projection("minus", "inh", "target", w_init_range=(-0.625, -0.625),
                       delay_range=(inhibitory_delay,) * 2, w_min=-1, w_max=0)
    net.compile()
    assert backend == "python" or net._lib is not None
    assert net.syn_weight.sum() == 0.5
    result = net.run(np.array([0.25, 0.375]), np.array([0, 1]), np.full(2, 1.5),
                     backend=backend, enable_learning=learning, group_lr={"plus": 0.25})
    assert result.is_strictly_sequential() and result.simultaneous_count == 0
    assert net.verify_dales_law()
    return result, net.syn_weight


@pytest.mark.parametrize("learning", [False, True])
@pytest.mark.parametrize("inhibitory_delay", [1, 0.5])
def test_same_matrix_sum_different_spikes_and_learning(learning, inhibitory_delay):
    """The two networks differ only in when the inhibitory current arrives."""
    native, weights = _impulses("cpp", inhibitory_delay, learning)
    python, reference = _impulses("python", inhibitory_delay, learning)
    for key in ("spike_times", "spike_neurons", "spike_sources", "spike_v", "spike_theta"):
        np.testing.assert_array_equal(getattr(native, key), getattr(python, key))
    np.testing.assert_array_equal(weights, reference)
    fires = inhibitory_delay == 1
    assert native.spike_times.tolist() == ([0.25, 0.375, 1.25] if fires else [0.25, 0.375])
    assert native.spike_neurons.tolist() == ([0, 1, 2] if fires else [0, 1])
    assert weights[0] == (1.21875 if fires and learning else 1.125)


def test_report_keeps_resident_host_and_ordered_comparisons_separate(tmp_path, monkeypatch):
    measurements = {
        "cpu_active": (3, 3), "gpu_active": (4, 9), "cpu_csr": (6, 7),
        "cpu_bsr": (7, 8), "gpu_csr": (2, 8), "gpu_bsr": (1, 7),
    }
    records = {m: {"median_us": r, "estimated_host_us": h, "setup_us": 100,
                   "changed_vs_ordered_fp32": 0, "max_abs_vs_fp64": 0,
                   "threshold_1_flips": 0, "max_abs_vs_ordered_fp32": 0}
               for m, (r, h) in measurements.items()}
    case = {"batch": 8, "active": 1, "active_edges": 7, "results": records}
    raw = {"graphs": [{"n": 16, "density": 0.5, "fan_in": 8, "pattern": "blocked", "cases": [case]}]}
    source, out = tmp_path / "raw.json", tmp_path / "reduced.json"
    source.write_text(json.dumps(raw))
    monkeypatch.setattr(sys, "argv", ["reduce.py", str(source), "--output", str(out)])
    reduce.main()
    reduced = json.loads(out.read_text())
    assert reduced["outputs_per_method"] == 128
    assert reduced["summary"]["all"]["resident_winners"] == {"gpu_bsr": 1}
    assert reduced["summary"]["all"]["resident_ordered_winners"] == {"cpu_active": 1}
    assert reduced["summary"]["all"]["host_winners"] == {"cpu_active": 1}
    assert reduced["summary"]["blocked"]["gpu_bsr_wins"] == 1
    assert reduced["cases"][0]["resident_us"] == [measurements[m][0] for m in reduced["methods"]]
    records["gpu_active"]["changed_vs_ordered_fp32"] = 1
    with pytest.raises(ValueError, match="ordered"):
        reduce.reduce_report(raw)
