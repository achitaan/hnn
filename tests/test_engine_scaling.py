"""Exact homeostasis and sleep checks for scalar tails and packed updates."""

import copy

import numpy as np
import pytest

from neurogenesis.engine.network import EventDrivenSpikingNetwork


def _projection(fan_in, target):
    net = EventDrivenSpikingNetwork(seed=1)
    net.add_population("inputs", "test", fan_in, is_input=True)
    post = net.add_population("post", "test", 13, target_rate=.125, heterogeneity=0.)
    net.add_population("inh", "test", 3, is_inhibitory=True)
    net.add_projection("group", "inputs", "post", w_init_range=(.01, .5),
                       w_max=.5, target_weight_sum=target)
    net.add_projection("blocked", "inputs", "inh", target_weight_sum=.02)
    net.add_projection("negative", "inh", "post", w_init_range=(-.3, -.01),
                       w_min=-1., w_max=0., target_weight_sum=.25)
    net.compile()
    assert net._lib is not None
    net.spike_count[:] = np.arange(net.n_neurons) % 4
    net.is_lesioned[post.start_idx + 7] = 1
    w = net.syn_weight[net.groups["group"].slice].reshape(fan_in, post.size)
    # Equal bounds (including signed zero), strict cutoffs and neighbours
    # one float32 step away. Keep the order of accumulation observable.
    w[0, 0] = np.float32(-0.)
    w[:, 1:5] = 0.
    for i, value in [(1, np.float32(1e-6)), (3, np.float32(.25))]:
        w[0, i:i + 2] = value, np.nextafter(value, np.float32(1.))
    threshold = np.float32(.04)
    w[0, 5:8] = np.nextafter(threshold, np.float32(0.)), threshold, np.nextafter(threshold, np.float32(1.))
    w[:, 8] = np.nextafter(np.float32(0.), np.float32(1.))
    w[:, 9] = np.float32(2. ** -26)
    w[0, 9] = .25
    net.syn_w_min[10] = w[0, 10]
    net.syn_w_max[11] = w[0, 11]
    return net


def _compare(native, rule):
    fallback = copy.deepcopy(native)
    fallback._lib = None
    for _ in range(3):
        for net in (native, fallback):
            if rule == "sleep":
                net.apply_sleep_downscaling(["group", "negative"], downscale_factor=.95, prune_threshold=.04)
            else:
                net.apply_homeostasis(["group", "blocked", "negative"], theta_adapt_lr=.4)
        for attribute in ("syn_weight", "theta_base"):
            # Compare bits so a sign change at a zero endpoint is visible.
            lhs = getattr(native, attribute).view(np.uint32)
            rhs = getattr(fallback, attribute).view(np.uint32)
            np.testing.assert_array_equal(lhs, rhs)


@pytest.mark.parametrize("fan_in", [1, 2, 3, 5, 8, 17])
@pytest.mark.parametrize("rule,target", [("normalize", .25), ("cap", -.25), ("sleep", 0.)])
def test_post_scaling_matches_sequential_float32_reference(fan_in, rule, target):
    net = _projection(fan_in, target)
    _compare(net, rule)
    assert net.verify_dales_law() and np.signbit(net.syn_weight[0])


@pytest.mark.parametrize("rule,target", [("normalize", .25), ("cap", -.25), ("sleep", 0.)])
def test_nonfinite_values_cannot_change_a_neighbouring_lane(rule, target):
    # Diagnostic inputs only. No simulation runs with these weights.
    net = _projection(5, target)
    net.syn_weight[14:17] = np.nan, np.inf, np.finfo(np.float32).max
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        _compare(net, rule)
