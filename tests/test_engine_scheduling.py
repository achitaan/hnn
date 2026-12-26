"""Regression tests for native event ordering and per-worker scratch storage."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from neurogenesis.engine.network import EventDrivenSpikingNetwork


def _fanout(count):
    net = EventDrivenSpikingNetwork(seed=count)
    net.add_population("source", "test", 1, is_input=True)
    net.add_population("targets", "test", count, heterogeneity=0.)
    net.add_population("interneuron", "test", 1, is_inhibitory=True, heterogeneity=0.)
    # The stable outgoing order is deliberately unrelated to neuron ID.
    order = net.rng.permutation(count)
    net.add_projection("forward", "source", "targets", w_init_range=(1.25, 1.25), w_max=1.5,
                       delay_range=(.5, .5), pairs=(np.zeros(count, np.int32), order))
    net.add_projection("feedback", "targets", "interneuron", w_init_range=(.3, .3),
                       delay_range=(.25, .25))
    net.add_projection("inhibit", "interneuron", "targets", w_init_range=(-.4, -.4),
                       w_min=-1., w_max=0., delay_range=(.25, .25))
    net.compile()
    assert net._lib is not None
    return net


def _snapshot(net, result):
    assert result.simultaneous_count == 0 and result.is_strictly_sequential()
    assert net.verify_dales_law()
    return (
        result.synaptic_ops, result.spike_times, result.spike_neurons, result.spike_sources,
        result.spike_v, result.spike_theta, result.spike_counts, result.first_spike_times,
        net.v.copy(), net.theta.copy(), net.t_last.copy(), net.t_ref_end.copy(),
        net.x_trace.copy(), net.y_trace.copy(), net.t_last_spike.copy(), net.syn_weight.copy(),
    )


@pytest.mark.parametrize("learning", [False, True])
@pytest.mark.parametrize("arrival", [.5, 16., 32., 1e12])
def test_external_tie_precedes_same_time_fanout_in_row_order(arrival, learning):
    # An external impulse and 73 synapses arrive on the same tick. Even
    # above the wheel's time limit, external inputs win ties and edges
    # follow the order in which the source scheduled them.
    snapshots = []
    for backend in ("cpp", "python"):
        net = _fanout(73)
        targets = net.syn_post[net.groups["forward"].slice]
        first = targets[17]
        result = net.run(
            np.array([arrival, arrival - .5]), np.array([first, 0]), np.full(2, 1.5),
            t_max=arrival + .1, min_spike_dt_epsilon=1e-24,
            enable_learning=learning, group_lr={"forward": .125}, backend=backend,
        )
        np.testing.assert_array_equal(result.spike_neurons, np.r_[0, first, targets[targets != first]])
        np.testing.assert_array_equal(result.spike_sources, [-1, -1] + [0] * 72)
        snapshots.append(_snapshot(net, result))
    for left, right in zip(*snapshots):
        np.testing.assert_array_equal(left, right)


def _history(net, backend):
    # Alternate sorted and shuffled arrivals across several empty windows.
    # Late out-of-order inputs compete with one another and delayed synapses.
    net.syn_delay[net.groups["forward"].slice] = np.resize(
        [.0001, .5, 16., 31.875, 32., 65.], net.populations["targets"].size)
    net.is_lesioned[3] = 1
    times = np.array([0., 48., 16., np.nan, 32., np.nextafter(16., 0.), -1e30, 15.5, 96.,
                      np.nextafter(16., np.inf), 3000., np.inf, 3000.5, 1e12, 1e12 - .5, 1e12 + 1.])
    cells = np.array([0, 0, 2, 0, 0, 1, 0, 0, 0, 3, 0, 0, 1, 2, 0, -1])
    history = []
    # Stop with events still queued. Reuse only for consecutive unchanged
    # inference calls within the same task, never across a learning update.
    for i, (learning, reuse) in enumerate([(False, False), (False, True), (True, False),
                                          (False, False), (False, True), (True, False)]):
        order = np.argsort(times, kind="stable") if i % 2 else np.arange(len(times))
        result = net.run(times[order], cells[order], np.full(len(times), 1.75), t_max=1e12 + 4.,
                         max_spikes=3 if i == 0 else 4096, enable_learning=learning,
                         group_lr={"forward": .125}, group_tx_gain={"feedback": .9},
                         reuse_edge_cache=reuse, backend=backend)
        history.append(_snapshot(net, result))
    assert not np.array_equal(history[0][-1], history[-1][-1])
    return history


def test_independent_workers_match_serial_and_python_through_cache_and_learning():
    sizes = (73, 5, 17, 97, 33, 7)
    expected = [_history(_fanout(n), "python") for n in sizes]
    for workers in (1, 3):
        networks = [_fanout(n) for n in sizes]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            actual = list(pool.map(_history, networks, ["cpp"] * len(networks)))
        for reference, native in zip(expected, actual):
            for want, got in zip(reference, native):
                for left, right in zip(want, got):
                    np.testing.assert_array_equal(left, right)


def test_learning_reads_the_weight_after_an_earlier_in_flight_arrival():
    # Both edges are scheduled before the post fires. The first arrival
    # during refractoriness depresses the link enough that the second cannot
    # fire it, even though the weight exceeded threshold at emission.
    snapshots = []
    for backend in ("cpp", "python"):
        net = EventDrivenSpikingNetwork(seed=1)
        for name in ("pre", "post"):
            net.add_population(name, "test", 1, tau_ref=1., theta_adapt_inc=0.,
                               v_reset=0., heterogeneity=0.)
        net.add_projection("link", "pre", "post", w_init_range=(1.125, 1.125),
                           w_max=1.5, delay_range=(2., 2.))
        net.compile()
        assert net._lib is not None
        result = net.run(np.array([0., 1., 1.5]), np.array([0, 0, 1]), np.full(3, 1.5),
                         enable_learning=True, group_lr={"link": .5}, a_minus=1.,
                         ltd_inactive=0., backend=backend)
        np.testing.assert_array_equal(result.spike_times, [0., 1., 1.5])
        assert result.synaptic_ops == 2
        assert 0. < net.syn_weight[0] < net.v[1] < 1.
        snapshots.append(_snapshot(net, result))
    for left, right in zip(*snapshots):
        np.testing.assert_array_equal(left, right)


def test_unsorted_external_bursts_preserve_input_order_including_slot_zero():
    net = _fanout(257)
    cells = net.rng.permutation(np.arange(1, 258))
    times = np.resize([0., 64., 16., .001, 32., 16., 0.], len(cells))
    order = np.argsort(times, kind="stable")
    for cap in (7, 512):
        result = net.run(times, cells, np.full(len(cells), 1.25), group_tx_gain={"feedback": 0.},
                         max_spikes=cap, min_spike_dt_epsilon=1e-24)
        assert result.is_strictly_sequential() and result.simultaneous_count == 0
        np.testing.assert_array_equal(result.spike_neurons, cells[order][:cap])
        assert np.all(result.spike_sources == -1)
