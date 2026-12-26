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
