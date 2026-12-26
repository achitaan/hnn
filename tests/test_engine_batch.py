"""Independent native batches keep the history of each network in input order."""
import copy
from threading import Event

import numpy as np
import pytest

from neurogenesis.engine import EventDrivenSpikingNetwork, NetworkBatch


def template():
    net = EventDrivenSpikingNetwork(seed=5)
    net.add_population("in", "test", 4, is_input=True, heterogeneity=0)
    net.add_population("out", "test", 5, heterogeneity=0)
    net.add_projection("forward", "in", "out", w_init_range=(.55, .95),
                       delay_range=(.4, 1.4), w_max=1.5)
    net.compile()
    assert net._lib is not None
    return net


def trains():
    for i in range(5):
        yield (np.array([0., 0., .5, 17., 17., 180.]), np.array([0, 1, 2, 3, 2, i % 4]),
               np.array([1.75, 1.75, .4 * i, .4 * i, 1.5, 1.5]))


@pytest.mark.parametrize("workers", [1, 2, 8])
def test_batch_matches_serial_spikes_and_every_learning_round(workers):
    original = template()
    # Populate the template's native pointer caches before making any copies.
    original.run(*next(trains()), t_max=200)
    initial = original.syn_weight.copy()
    serial = [copy.deepcopy(original) for _ in range(5)]
    with NetworkBatch(original, 5, workers=workers) as batch:
        assert batch.workers == min(workers, 5)
        for learn, gain in [(False, 1.), (True, .9), (True, 1.25), (False, 0.)]:
            options = {"t_max": 200, "enable_learning": learn, "group_lr": {"forward": .05},
                       "group_tx_gain": {"forward": gain}}
            results = batch.run(trains(), **options)
            assert len(results) == len(serial)
            for net, sample, result, member in zip(serial, trains(), results, batch.members):
                expected = net.run(*sample, **options)
                assert result.simultaneous_count == 0 and result.is_strictly_sequential()
                assert result.synaptic_ops == expected.synaptic_ops
                assert member.verify_dales_law()
                for attr in ("spike_times", "spike_neurons", "spike_sources", "spike_counts",
                             "spike_v", "spike_theta", "first_spike_times"):
                    assert getattr(expected, attr).tobytes() == getattr(result, attr).tobytes()
                for attr in ("syn_weight", "v", "theta", "t_last", "t_last_spike", "t_ref_end",
                             "x_trace", "y_trace"):
                    assert getattr(net, attr).tobytes() == getattr(member, attr).tobytes()
        assert any(not np.array_equal(initial, m.syn_weight) for m in batch.members)
        assert len({m.syn_weight.tobytes() for m in batch.members}) > 1
    np.testing.assert_array_equal(initial, original.syn_weight)
    with pytest.raises(RuntimeError, match="closed"):
        batch.run(trains())


def test_bad_input_is_rejected_before_a_round_starts():
    base = template()
    with pytest.raises(ValueError, match="compile"):
        NetworkBatch(EventDrivenSpikingNetwork(), 1, workers=1)
    for count, workers in [(0, 1), (2, 0)]:
        with pytest.raises(ValueError, match="positive"):
            NetworkBatch(base, count, workers=workers)
    with NetworkBatch(base, 5, workers=2) as batch:
        with pytest.raises(ValueError, match="one spike train"):
            batch.run([])
        with pytest.raises(ValueError, match="reuse_edge_cache"):
            batch.run(trains(), reuse_edge_cache=True)
        bad = list(trains())
        bad[-1] = (bad[-1][0][1:], *bad[-1][1:])
        with pytest.raises(ValueError, match="matching"):
            batch.run(bad, enable_learning=True, group_lr={"forward": .1})
        assert all(np.array_equal(m.syn_weight, base.syn_weight) for m in batch.members)


def test_failed_round_waits_for_other_workers(monkeypatch):
    finished = Event()

    def fail(*args):
        raise ValueError("failed member")

    def finish(*args):
        finished.set()

    with NetworkBatch(template(), 2, workers=2) as batch:
        monkeypatch.setattr(batch.members[0], "run", fail)
        monkeypatch.setattr(batch.members[1], "run", finish)
        with pytest.raises(ValueError, match="failed member"):
            batch.run(list(trains())[:2])
        assert finished.is_set()


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_continued_windows_keep_independent_state_and_result_storage(backend):
    original = template()
    members = [copy.deepcopy(original) for _ in range(3)]
    lr = np.array([.05], dtype=np.float32)
    lr.setflags(write=False)
    with NetworkBatch(original, 3, workers=2) as batch:
        earlier = []
        for offset in (0., 200., 400.):
            options = {"t_max": offset + 200., "reset_state": not offset,
                       "enable_learning": True, "group_lr": lr, "backend": backend}
            inputs = [(times + offset, neurons, currents)
                      for times, neurons, currents in list(trains())[:3]]
            results = batch.run(inputs, **options)
            for i, (serial, train, got) in enumerate(zip(members, inputs, results)):
                want = serial.run(*train, **options)
                assert got.spike_times.tobytes() == want.spike_times.tobytes()
                assert got.spike_neurons.tobytes() == want.spike_neurons.tobytes()
                state = batch.members[i]
                assert not np.shares_memory(state.syn_weight, original.syn_weight)
                for attr in ("v", "x_trace", "y_trace", "syn_weight"):
                    assert getattr(state, attr).tobytes() == getattr(serial, attr).tobytes()
                earlier.append((got, want))
        for got, want in earlier:
            assert got.spike_times.tobytes() == want.spike_times.tobytes()
            assert got.spike_neurons.tobytes() == want.spike_neurons.tobytes()
