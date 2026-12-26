"""Unit tests for the continuous-time event-driven spiking engine and encoders."""

from __future__ import annotations

import numpy as np
import pytest

from neurogenesis.engine.encoders import (
    SOUND_DIMS,
    TASTE_DIMS,
    TOUCH_DIMS,
    PopulationEncoder,
    VisualRetinaEncoder,
    encode_to_asynchronous_spikes,
)
from neurogenesis.engine.network import EventDrivenSpikingNetwork
from neurogenesis.world.sensory_world import ALL_CONCEPTS, EmbodiedWorld


def _make_small_network(seed: int = 7) -> EventDrivenSpikingNetwork:
    net = EventDrivenSpikingNetwork(seed=seed)
    net.add_population("in_pop", "sensory", 12, is_input=True, tau_m=10.0, theta_base=1.0, tau_ref=2.0, theta_adapt_inc=0.0, heterogeneity=0.0)
    net.add_population("exc_pop", "cortex", 16, tau_m=15.0, tau_theta=10.0, tau_ref=5.0, theta_base=1.0, theta_adapt_inc=0.6, target_rate=0.15, heterogeneity=0.03)
    net.add_population("inh_pop", "cortex", 4, is_inhibitory=True, tau_m=6.0, tau_theta=8.0, tau_ref=2.0, theta_base=0.6, theta_adapt_inc=0.1, heterogeneity=0.0)

    net.add_projection("in->exc", "in_pop", "exc_pop", connectivity=0.8, w_init_range=(0.15, 0.35), w_min=0.0, w_max=0.7, delay_range=(1.0, 2.5), symmetric_stdp=False, target_weight_sum=3.0)
    net.add_projection("exc->inh", "exc_pop", "inh_pop", connectivity=1.0, w_init_range=(0.3, 0.4), w_min=0.0, w_max=1.0, delay_range=(0.08, 0.15))
    net.add_projection("inh->exc", "inh_pop", "exc_pop", connectivity=1.0, w_init_range=(-0.6, -0.4), w_min=-1.5, w_max=0.0, delay_range=(0.08, 0.15))
    net.compile()
    return net


def test_cpp_python_exact_parity_and_strict_sequentiality() -> None:
    net_cpp = _make_small_network(seed=11)
    assert net_cpp._lib is not None, "C++ kernel missing; parity would compare Python with itself"
    net_py = _make_small_network(seed=11)

    acts = np.linspace(0.2, 1.0, 12, dtype=np.float32)
    ext_t, ext_n, ext_c = encode_to_asynchronous_spikes(acts, 0, t_start=0.5, latency_span=10.0, n_volleys=2)

    r_cpp = net_cpp.run(ext_t, ext_n, ext_c, t_max=60.0, enable_learning=True, group_lr={"in->exc": 0.08}, backend="cpp")
    r_py = net_py.run(ext_t, ext_n, ext_c, t_max=60.0, enable_learning=True, group_lr={"in->exc": 0.08}, backend="python")

    assert r_cpp.total_spikes > 0
    assert r_cpp.is_strictly_sequential()
    assert r_py.is_strictly_sequential()
    assert r_cpp.simultaneous_count == 0
    assert np.array_equal(r_cpp.spike_neurons, r_py.spike_neurons)
    assert np.allclose(r_cpp.spike_times, r_py.spike_times, atol=1e-5)
    assert np.allclose(net_cpp.syn_weight, net_py.syn_weight, atol=1e-4)


def test_dales_law_preserved_under_all_plasticity_rules() -> None:
    net = _make_small_network(seed=19)
    assert net.verify_dales_law()

    acts = np.ones(12, dtype=np.float32) * 0.9
    ext_t, ext_n, ext_c = encode_to_asynchronous_spikes(acts, 0, t_start=0.5, latency_span=8.0, n_volleys=2)

    for _ in range(5):
        net.run(ext_t, ext_n, ext_c, t_max=50.0, enable_learning=True, group_lr={"in->exc": 0.12})
        net.apply_calcium_covariance_ltd({"in->exc": 0.05})
        net.apply_homeostasis(["in->exc"], homeo_pops=("exc_pop",), theta_adapt_lr=0.03)
        net.apply_sleep_downscaling(["in->exc"], downscale_factor=0.95, prune_threshold=0.05)
        assert net.verify_dales_law()


def test_causal_stdp_directionality() -> None:
    net = EventDrivenSpikingNetwork(seed=1)
    net.add_population("pre", "s", 1, is_input=True, tau_m=10.0, theta_base=1.0, tau_ref=2.0, theta_adapt_inc=0.0, heterogeneity=0.0)
    net.add_population("post", "c", 1, tau_m=15.0, theta_base=1.0, tau_ref=3.0, theta_adapt_inc=0.0, heterogeneity=0.0)
    net.add_projection("pre->post", "pre", "post", weights_matrix=np.array([[0.30]], dtype=np.float32), w_min=0.0, w_max=1.0, delay_range=(1.0, 1.0), symmetric_stdp=False)
    net.compile()

    w0 = float(net.syn_weight[0])
    # Causal: pre fires at t=2.0 (arrives at t=3.0), post forced to fire at t=4.5 (pre before post -> LTP)
    ext_t = np.array([2.0, 4.5], dtype=np.float64)
    ext_n = np.array([0, 1], dtype=np.int32)
    ext_c = np.array([1.5, 1.5], dtype=np.float32)
    net.run(ext_t, ext_n, ext_c, t_max=20.0, enable_learning=True, group_lr={"pre->post": 0.2}, ltd_inactive=0.0)
    w_causal = float(net.syn_weight[0])
    assert w_causal > w0

    # Anti-causal: post fires at t=2.0, pre fires at t=3.5 (arrives at t=4.5 after post -> LTD)
    net.syn_weight[0] = w0
    ext_t2 = np.array([2.0, 3.5], dtype=np.float64)
    ext_n2 = np.array([1, 0], dtype=np.int32)
    ext_c2 = np.array([1.5, 1.5], dtype=np.float32)
    net.run(ext_t2, ext_n2, ext_c2, t_max=20.0, enable_learning=True, group_lr={"pre->post": 0.2}, ltd_inactive=0.0)
    w_anti = float(net.syn_weight[0])
    assert w_anti < w0


def test_encoders_and_embodied_world_all_30_concepts() -> None:
    world = EmbodiedWorld(seed=42)
    vis_enc = VisualRetinaEncoder()
    touch_enc = PopulationEncoder(len(TOUCH_DIMS))
    taste_enc = PopulationEncoder(len(TASTE_DIMS))
    sound_enc = PopulationEncoder(len(SOUND_DIMS))

    assert len(ALL_CONCEPTS) == 30
    for c in ALL_CONCEPTS:
        s = world.sample(c, variation=1.0, sensory_noise=0.04)
        assert s.image.shape == (24, 24, 3)
        v = vis_enc.encode(s.image)
        t = touch_enc.encode(s.touch)
        g = taste_enc.encode(s.taste)
        a = sound_enc.encode(s.sound)
        for arr in (v, t, g, a):
            assert not np.any(np.isnan(arr))
            assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0 + 1e-5


def test_missing_compiler_leaves_reference_engine_available(tmp_path, monkeypatch):
    from neurogenesis.engine import network

    monkeypatch.setattr(network, "_LIB_CACHE", None)
    monkeypatch.setattr(network, "_SO_PATH", tmp_path / "libspiking_core.so")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert network._load_cpp_kernel() is None
    assert not list(tmp_path.iterdir())


def test_unloadable_library_is_rebuilt_once_or_falls_back(tmp_path, monkeypatch):
    from neurogenesis.engine import network

    path = tmp_path / "libspiking_core.so"
    path.write_bytes(b"incompatible binary")
    monkeypatch.setattr(network, "_SO_PATH", path)
    monkeypatch.setattr(network, "_LIB_CACHE", None)
    with monkeypatch.context() as unavailable:
        unavailable.setenv("PATH", str(tmp_path))
        assert network._load_cpp_kernel() is None
        assert path.read_bytes() == b"incompatible binary"
    lib = network._load_cpp_kernel()
    assert lib is not None and lib is network._load_cpp_kernel()


@pytest.mark.parametrize("version", [
    b"", b'extern "C" int neurogenesis_kernel_revision() { return 1; }',
    b'extern "C" int neurogenesis_kernel_revision() { return 2; }',
])
def test_older_native_kernel_cannot_win_on_timestamp_alone(tmp_path, monkeypatch, version):
    import os
    import subprocess
    from neurogenesis.engine import network

    path = tmp_path / "libspiking_core.so"
    # A loadable binary can predate either the timing fix or the faster scheduler.
    subprocess.run(["g++", "-shared", "-fPIC", "-x", "c++", "-", "-o", str(path)],
                   input=version + b'extern "C" int run_event_driven_sim() { return 0; }', check=True)
    newer = network._CPP_SRC.stat().st_mtime_ns + 1_000_000_000
    os.utime(path, ns=(newer, newer))
    monkeypatch.setattr(network, "_SO_PATH", path)
    monkeypatch.setattr(network, "_LIB_CACHE", None)
    with monkeypatch.context() as unavailable:
        unavailable.setenv("PATH", str(tmp_path))
        assert network._load_cpp_kernel() is None
    assert network._load_cpp_kernel().neurogenesis_kernel_revision() == 3
    net = _one_link()
    result = net.run(np.ones(2), np.arange(2), np.ones(2) * 1.5, min_spike_dt_epsilon=1e-24)
    assert result.is_strictly_sequential() and result.simultaneous_count == 0


def test_learning_matches_spike_for_spike_across_seeds():
    """Check native execution, event order and float32 weight drift separately."""
    spikes = identical_weights = 0
    largest_difference = 0.0
    for seed in range(1, 1001):
        cpp, reference = _make_small_network(seed), _make_small_network(seed)
        assert cpp._lib is not None
        acts = np.random.default_rng(seed).uniform(0.2, 1.0, 12).astype(np.float32)
        inputs = encode_to_asynchronous_spikes(acts, 0, t_start=0.5, latency_span=10.0, n_volleys=2)
        options = dict(t_max=60.0, enable_learning=True, group_lr={"in->exc": 0.08})
        native = cpp.run(*inputs, backend="cpp", **options)
        python = reference.run(*inputs, backend="python", **options)
        assert cpp.verify_dales_law() and reference.verify_dales_law(), seed
        assert native.is_strictly_sequential() and python.is_strictly_sequential(), seed
        assert native.simultaneous_count == python.simultaneous_count == 0, seed
        assert np.array_equal(native.spike_neurons, python.spike_neurons), seed
        assert np.array_equal(native.spike_times, python.spike_times), seed
        difference = float(np.max(np.abs(cpp.syn_weight - reference.syn_weight)))
        assert difference <= np.finfo(np.float32).eps, (seed, difference)
        identical_weights += int(difference == 0)
        largest_difference = max(largest_difference, difference)
        spikes += native.total_spikes
    print(f"{spikes} matching spikes, {identical_weights} identical weight arrays, max difference {largest_difference:g}")


@pytest.mark.parametrize("learning, rate", [(False, 0.0), (True, 0.0), (True, 0.1)])
def test_weak_link_cutoff_uses_the_transmitted_float32_current(learning, rate):
    net = _one_link()
    # A tiny link can make the difference between spiking and staying silent.
    inputs = np.array([0.0, 1.0]), np.array([0, 1]), np.array([1.5, 0.998])
    cutoff = np.float32(0.003)
    for weight, gain, above in (
        (cutoff, 1.0, False),
        (np.float32(0.03), 0.1, False),
        (np.nextafter(cutoff, np.float32(1)), 1.0, True),
    ):
        fires = above or rate > 0  # even faint arrivals can train a plastic link
        for backend in ("cpp", "python"):
            net.syn_weight[:] = weight
            result = net.run(*inputs, backend=backend, enable_learning=learning,
                             group_lr={"link": rate}, group_tx_gain={"link": gain})
            assert result.synaptic_ops == int(fires), (backend, weight, gain)
            assert result.spike_neurons.tolist() == ([0, 1] if fires else [0])
            assert result.is_strictly_sequential() and result.simultaneous_count == 0


def _one_link(weight=1.0, target=0.0):
    net = EventDrivenSpikingNetwork(seed=9)
    for name in ("pre", "post"):
        net.add_population(name, "test", 1, is_input=name == "pre", tau_m=10.0,
                           theta_base=1.0, heterogeneity=0.0)
    net.add_projection("link", "pre", "post", w_init_range=(weight, weight), target_weight_sum=target,
                       w_min=0.0, w_max=1.5, delay_range=(1.0, 1.0))
    net.compile()
    assert net._lib is not None
    return net


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_group_vectors_use_one_float_per_group(backend):
    net = _one_link()
    inputs = np.array([1.0]), np.array([0]), np.array([1.25])
    result = net.run(*inputs, group_tx_gain=np.ones(1), group_lr=np.array([0.2]),
                     group_mod=np.ones(1), enable_learning=True, backend=backend)
    assert result.spike_times.tolist() == [1.0, 2.0]
    assert net.syn_weight[0] > 1.0
    with pytest.raises(ValueError, match="matching vectors"):
        net.run(*[x.reshape(1, 1) for x in inputs], backend=backend)
    for name in ("group_tx_gain", "group_lr", "group_mod"):
        for bad in (np.zeros(0), np.ones((1, 1)), np.ones(2)):
            with pytest.raises(ValueError, match=name):
                net.run(*inputs, backend=backend, **{name: bad})


def test_strided_vectors_match_named_groups():
    net = _make_small_network()
    inputs = np.array([1.0, 2.0]), np.array([0, 1]), np.array([1.5, 1.5])
    strided = np.array([1, 0, 1, 0, 1, 0], dtype=np.float32)[::2]
    got = net._build_group_arrays(strided, strided, strided)
    for vector in got:
        assert vector.flags.c_contiguous and vector.dtype == np.float32
        np.testing.assert_array_equal(vector, np.ones(3))
    direct = net.run(*inputs, group_tx_gain=strided)
    named = net.run(*inputs, group_tx_gain={name: 1.0 for name in net.group_order})
    np.testing.assert_array_equal(direct.spike_times, named.spike_times)


def test_decay_and_gain_rounding_at_spike_threshold():
    net = _one_link(weight=0.65)
    for backend in ("cpp", "python"):
        result = net.run(np.array([1.0, 2.0]), np.array([1, 1]), np.array([0.8, 0.27613]), backend=backend)
        assert result.spike_times.tolist() == [2.0]
        result = net.run(np.array([1.0, 2.0]), np.array([0, 1]), np.array([1.2, 0.415]),
                         group_tx_gain={"link": 0.9}, backend=backend)
        assert result.spike_times.tolist() == [1.0, 2.0]
        # With plasticity active, the weight is multiplied at arrival. The
        # fused multiply-add lands just below threshold on all architectures.
        result = net.run(np.array([1.0, 2.0]), np.array([0, 1]), np.array([1.2, 0.415]),
                         group_tx_gain={"link": 0.9}, backend=backend, enable_learning=True)
        assert result.spike_times.tolist() == [1.0]


def test_fused_rounding_just_below_a_halfway_value():
    from neurogenesis.engine import network

    if network._FMAF is None:
        pytest.skip("system libm has no fmaf")
    net = _one_link(31 / 32)
    for backend in ("cpp", "python"):
        result = net.run(np.array([1.0, 2.0]), np.array([0, 1]), np.array([1.2, -1e-17]),
                         group_tx_gain={"link": 1082401 / 1048576}, backend=backend, enable_learning=True)
        assert result.spike_times.tolist() == [1.0]


@pytest.mark.parametrize("gap", [np.float32(1e-4), 1e-24])
def test_time_arguments_preserve_strict_order_and_horizon(gap):
    net = _one_link(0.1)
    times = []
    for backend in ("cpp", "python"):
        result = net.run(np.array([2100., 2100.]), np.array([0, 1]), np.array([1.5, 1.5]),
                         t_max=2110., backend=backend, min_spike_dt_epsilon=gap)
        assert result.total_spikes == 2 and result.spike_times[1] > 2100. and result.simultaneous_count == 0
        times.append(result.spike_times.copy())
        after = net.run(np.array([5.0000001]), np.array([0]), np.array([1.5]), backend=backend, t_max=np.float32(5))
        assert after.total_spikes == 0
    np.testing.assert_array_equal(*times)
    for invalid in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="min_spike_dt_epsilon"):
            net.run(np.array([1.0]), np.array([0]), np.array([1.5]), min_spike_dt_epsilon=invalid)


def test_sleep_pruning_and_homeostasis_match_fallback():
    native, fallback = _one_link(target=1.0), _one_link(target=1.0)
    fallback._lib = None
    threshold = np.float32(0.04)
    for weight in (threshold, np.nextafter(threshold, np.float32(0))):
        for net in (native, fallback):
            net.syn_weight[:] = weight
            net.apply_sleep_downscaling(["link"])
        np.testing.assert_array_equal(native.syn_weight, fallback.syn_weight)
    for net in (native, fallback):
        net.syn_weight[:] = 0.15
        net.apply_homeostasis(["link", "link"])
        assert net.syn_weight[0] == pytest.approx(0.575)
    np.testing.assert_array_equal(native.syn_weight, fallback.syn_weight)


def test_reference_decay_without_system_expf(monkeypatch):
    from neurogenesis.engine import network

    monkeypatch.setattr(network, "_EXPF", None)
    monkeypatch.setattr(network, "_FMAF", None)
    net = _one_link()
    net._lib = None
    result = net.run(np.array([1.0, 2.0]), np.array([1, 1]), np.array([0.8, 0.27613]))
    assert result.spike_times.tolist() == [2.0]


def test_rebuilding_after_time_constant_edits_refreshes_both_engines():
    net = _one_link()
    net.tau_m[1] = 0.5
    net.rebuild_csr()
    for backend in ("cpp", "python"):
        result = net.run(np.array([1.0, 2.0]), np.array([1, 1]), np.array([0.8, 0.4]), backend=backend)
        assert result.total_spikes == 0


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_replacing_delays_refreshes_native_pointers(backend):
    net = _one_link()
    for dtype in (np.float64, np.float32):
        net.syn_delay = np.array([4.0], dtype=dtype)
        net.syn_weight = np.array([1.0], dtype=dtype)
        result = net.run(np.array([1.0]), np.array([0]), np.array([1.5]), backend=backend)
        assert result.spike_times.tolist() == [1.0, 5.0]
    net = _make_small_network()
    net.syn_delay = np.repeat(net.syn_delay, 2)[::2]
    assert not net.syn_delay.flags.c_contiguous
    net.run(np.array([1.0]), np.array([0]), np.array([1.5]), backend=backend)
    assert net.syn_delay.flags.c_contiguous
    net.syn_delay = net.syn_delay[:-1]
    with pytest.raises(ValueError, match="syn_delay"):
        net.run(np.array([1.0]), np.array([0]), np.array([1.5]), backend=backend)


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_new_neurons_do_not_inherit_refractory_state(backend):
    net = _one_link()
    net.run(np.array([1.0]), np.array([0]), np.array([1.5]), backend=backend)
    net.grow_populations(["post"], 1, [])
    assert net.spike_count.tolist() == [1, 1, 0]
    assert net.first_spike_time[2] == -1
    assert net.x_trace[2] == net.y_trace[2] == 0
    assert net.theta[2] == net.theta_base[2] and net.v[2] == net.v_rest[2]
    again = net.run(np.array([3.0, 3.0]), np.array([1, 2]), np.ones(2) * 1.5, reset_state=False, backend=backend)
    assert again.spike_neurons.tolist() == [2]  # the old cell is still refractory


@pytest.mark.parametrize("rule", ["inference", "learning", "consolidation"])
def test_repeated_rounds_with_transmission_gains(rule):
    """Compare trajectories, including fallback updates between learning rounds."""
    spikes = identical = 0
    for seed in range(1, 101):
        native, reference = _make_small_network(seed), _make_small_network(seed)
        assert native._lib is not None
        reference._lib = None  # also use Python for homeostasis and sleep
        rng = np.random.default_rng(seed)
        for _ in range(10):
            acts = rng.uniform(0.2, 1.0, 12).astype(np.float32)
            inputs = encode_to_asynchronous_spikes(acts, 0, t_start=0.5, latency_span=10.0, n_volleys=2)
            results = []
            for net in (native, reference):
                result = net.run(
                    *inputs, t_max=60.0, enable_learning=rule != "inference",
                    group_lr={"in->exc": 0.065}, group_mod={"in->exc": 1.1},
                    group_tx_gain={"in->exc": 0.9, "exc->inh": 0.76, "inh->exc": 1.1},
                )
                if rule == "consolidation":
                    net.apply_calcium_covariance_ltd({"in->exc": 0.05})
                    net.apply_homeostasis(["in->exc"], homeo_pops=("exc_pop",), theta_adapt_lr=0.03)
                    net.apply_sleep_downscaling(["in->exc"], downscale_factor=0.95, prune_threshold=0.05)
                assert net.verify_dales_law() and result.is_strictly_sequential() and not result.simultaneous_count
                results.append(result)
            left, right = results
            assert np.array_equal(left.spike_neurons, right.spike_neurons), seed
            assert np.array_equal(left.spike_times, right.spike_times), seed
            for a, b in ((left.spike_v, right.spike_v), (left.spike_theta, right.spike_theta),
                         (native.theta_base, reference.theta_base), (native.syn_weight, reference.syn_weight)):
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=5e-7, err_msg=f"seed {seed}")
            spikes += left.total_spikes
            identical += int(np.array_equal(native.syn_weight, reference.syn_weight))
    print(f"{rule}: {spikes} matching spikes and {identical} identical weight arrays")


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_replacing_neuron_parameters_rebinds_contiguous_arrays(backend):
    net = _one_link()
    inputs = (np.array([0.1, 3, 6, 9]), np.zeros(4), np.array([.6, 1.2, 1.2, 1.2]))
    original = net.run(*inputs, backend=backend)
    np.testing.assert_array_equal(original.spike_times, [3, 4, 9])

    net.theta_base = np.array([1., 5., 1., 5.])[::2]
    np.testing.assert_array_equal(net.run(*inputs, backend=backend).spike_times, original.spike_times)
    assert net.theta_base.dtype == np.float32 and net.theta_base.flags.c_contiguous
    net.is_lesioned = np.array([0, 1])
    np.testing.assert_array_equal(net.run(*inputs, backend=backend).spike_times, [3, 9])
    net.is_lesioned[:] = 0
    net.v_rest = np.full(2, .5, dtype=np.float32)
    np.testing.assert_array_equal(net.run(*inputs, backend=backend).spike_times, [.1, 1.1, 9])

    net.x_trace = np.empty(1)
    with pytest.raises(ValueError, match="x_trace"):
        net.run(*inputs, backend=backend)


@pytest.mark.parametrize("rule", ["sleep", "ltd", "homeostasis"])
def test_plasticity_checks_replacement_arrays_even_before_run(rule):
    native, reference = _one_link(target=1.0), _one_link(target=1.0)
    reference._lib = None
    for net in (native, reference):
        net.syn_weight = np.array([.5])
        net.spike_count = np.array([1, 0])
        if rule == "sleep":
            net.apply_sleep_downscaling(["link"])
        elif rule == "ltd":
            net.apply_calcium_covariance_ltd({"link": .2})
        else:
            net.apply_homeostasis(["link"])
        assert net.syn_weight.dtype == np.float32 and net.syn_weight[0] != .5
    np.testing.assert_array_equal(native.syn_weight, reference.syn_weight)


def test_external_event_outside_the_time_window_is_ignored_by_both_engines():
    net = _one_link()
    for backend in ("cpp", "python"):
        result = net.run(np.array([np.nan, -1., 1., np.inf]), np.zeros(4), np.ones(4) * 1.5,
                         backend=backend, t_max=5.)
        np.testing.assert_array_equal(result.spike_times, [1., 2.])


@pytest.mark.parametrize("backend", ["cpp", "python"])
@pytest.mark.parametrize("gap", [1e-4, 1e-24])
def test_separating_coincident_spikes_respects_the_end_of_the_run(backend, gap):
    net = _one_link(0.5)
    weight = net.syn_weight.copy()
    times = np.full(2, 5.0)
    inputs = times, np.arange(2), np.full(2, 1.5)
    options = dict(backend=backend, min_spike_dt_epsilon=gap, enable_learning=True, group_lr={"link": 0.1})
    # The second current arrives on time but its spike would be emitted too
    # late. It must not trigger a reset, a refractory period or potentiation.
    result = net.run(*inputs, t_max=5.0, **options)
    assert result.is_strictly_sequential() and result.simultaneous_count == 0
    np.testing.assert_array_equal(result.spike_times, [5.0])
    np.testing.assert_array_equal(result.spike_counts, [1, 0])
    np.testing.assert_array_equal(result.first_spike_times, [5.0, -1.0])
    assert net.v[1] == 1.5 and net.t_ref_end[1] < 0 and net.x_trace[1] == 0
    np.testing.assert_array_equal(net.syn_weight, weight)

    # An emission exactly on the boundary still counts.
    end = max(5.0 + gap, np.nextafter(5.0, np.inf))
    longer = net.run(*inputs, t_max=end, **options)
    np.testing.assert_array_equal(longer.spike_times, [5.0, end])
    assert longer.is_strictly_sequential() and longer.simultaneous_count == 0


@pytest.mark.parametrize("learning", [False, True], ids=["inference", "learning"])
def test_bursts_across_the_event_queue_window(learning):
    """Compare a heap against the native queue as it crosses 16 ms boundaries."""
    native, reference = _make_small_network(11), _make_small_network(11)
    assert native._lib is not None
    options = dict(
        t_max=64., max_spikes=1024, enable_learning=learning,
        group_lr={"in->exc": .065}, group_mod={"in->exc": 1.1},
        group_tx_gain={"in->exc": .9, "exc->inh": .76, "inh->exc": 1.1},
    )
    # Each burst has 12 currents. The second and third bursts overlap,
    # arriving out of order. The last 12 currents all arrive at the horizon.
    starts = np.repeat([0., 16. - 8 / 256, 16., 24., 32., 48., 64.], 12)
    j = np.arange(len(starts))
    spikes = deliveries = identical = 0
    for i in range(512):
        phase = (31 * i + 11 * j + 5 * (j // 12)) % 17
        times = starts + np.where(phase % 4 == 0, 0., phase / 256)
        times[-12:] = 64.
        neurons = ((i + 7 * j) % 12).astype(np.int32)
        currents = (1.3125 - ((3 * i + 5 * j) % 16) / 32).astype(np.float32)
        left = native.run(times, neurons, currents, backend="cpp", **options)
        right = reference.run(times, neurons, currents, backend="python", **options)
        for net, result in ((native, left), (reference, right)):
            assert net.verify_dales_law() and result.is_strictly_sequential(), i
            assert 0 < result.total_spikes < options["max_spikes"], i
            assert 0 <= result.spike_times[0] <= result.spike_times[-1] <= options["t_max"], i
        for key in ("spike_times", "spike_neurons", "spike_sources", "spike_counts", "first_spike_times"):
            np.testing.assert_array_equal(getattr(left, key), getattr(right, key), err_msg=f"{i} {key}")
        for a, b in ((native.syn_weight, reference.syn_weight), (left.spike_v, right.spike_v),
                     (left.spike_theta, right.spike_theta)):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=5e-7, err_msg=f"episode {i}")
        assert left.synaptic_ops == right.synaptic_ops, i
        spikes += left.total_spikes
        deliveries += left.synaptic_ops
        identical += int(np.array_equal(native.syn_weight, reference.syn_weight))
    print(f"{spikes} matching spikes, {deliveries} deliveries, {identical} identical weight arrays")
