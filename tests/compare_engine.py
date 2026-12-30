"""Opt-in bitwise comparisons of one or more native builds and the Python engine.

From the repository root run
PYTHONPATH=. python tests/compare_engine.py baseline.so candidate.so
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_engine_scaling import _projection
from test_engine_scheduling import _fanout, _snapshot

from benchmarks.engine.workloads import load
from neurogenesis.engine import network


def copies(template, builds):
    for lib in (*builds, None):
        net = copy.deepcopy(template)
        net._lib = lib
        yield net


def check(outputs, seed, step, history):
    expected = None
    for i, values in enumerate(outputs):
        raw = tuple(np.asarray(value).tobytes() for value in values)
        if expected is None:
            expected = raw
            for value in raw:
                history.update(value)
        elif raw != expected:
            fields = [j for j, (a, b) in enumerate(zip(expected, raw, strict=True)) if a != b]
            raise AssertionError(f"Seed {seed}, step {step}, implementation {i}, fields {fields}")


def scheduling(builds, seeds):
    # Hit wheel boundaries, ties, delayed slots, out-of-range inputs and the
    # two representable neighbours of each timestamp.
    times = np.array([0., -0., 1e-24, .001, 1/256, .249999, .25, .5, 1.25, 15.999, 16., 16.001,
                      31., 32., 48., 64., 95., 96., 128., 3000., 1e12 - 1., 1e12, 1e12 + 8.])
    corners = np.r_[times, np.nextafter(times, np.inf), np.nextafter(times, -np.inf),
                    np.nan, np.inf, -np.inf, -1e6]
    delays = [1e-5, 1/512, 1/256, .125, .2499, .25, .375, .5, 2., 15.999, 16., 32., 95., 3000., 1e12]
    weights = [.003, np.nextafter(np.float32(.003), np.float32(1)), .1, .5, 1., 1.25]
    spikes = deliveries = 0
    history = hashlib.sha256()
    for seed in range(1, seeds + 1):
        rng = np.random.default_rng(seed)
        m = int(rng.choice([5, 8, 17, 73, 96]))
        net = _fanout(m)
        net.syn_delay[:] = rng.choice(delays, size=net.n_synapses)
        net.syn_weight[:m] = rng.choice(weights, size=m)
        net.is_lesioned[1:m + 1] = rng.random(m) < .05
        networks = list(copies(net, builds))
        for i in range(5):
            n = 1 + int(rng.integers(15, 128))
            t = np.r_[rng.choice(corners, size=n), np.zeros(seed % 64), 0., 16., 32., 3000.]
            if seed % 2 == 0:
                t[:n // 2] = rng.uniform(0., 80., size=n // 2)
            if i % 2 == 0:
                t.sort()
            cell = rng.integers(-1, m + 4, len(t), dtype=np.int32)
            cell[::7] = 0
            current = rng.uniform(.125, 1.95, size=len(t)).astype(np.float32)
            opts = {
                "t_max": float(rng.choice([0., .001, .25, 16., 48., 64., 4096., 1e12 + 8.])),
                "max_spikes": int(rng.integers(1, 32)) if i == 0 else 4096,
                "enable_learning": i in (2, 3), "min_spike_dt_epsilon": 1e-24 if seed % 2 else .0001,
                "group_lr": {"forward": .0625, "feedback": .03125},
                "group_tx_gain": {"forward": .95, "feedback": 1.1}, "reuse_edge_cache": i == 1,
            }
            results = [model.run(t, cell, current, **opts) for model in networks]
            check((_snapshot(model, out) for model, out in zip(networks, results, strict=True)),
                  seed, i, history)
            spikes += results[0].total_spikes
            deliveries += results[0].synaptic_ops
    return {"seeds": seeds, "episodes": seeds * 5, "spikes": spikes,
            "deliveries": deliveries, "trace_state_sha256": history.hexdigest()}


def scaling(builds, seeds):
    tiny = np.nextafter(np.float32(0.), np.float32(1.))
    targets = np.array([.25, -.25, 1e-6, -1e-6, np.inf, -np.inf, np.nan, -0., 0., tiny, .047, -.39],
                       dtype=np.float32)
    values = np.array([-0., 0., .04, .5, .25, 1e-6, tiny, np.finfo("f4").tiny,
                       np.nextafter(np.float32(.25), np.float32(1)),
                       np.nextafter(np.float32(.25), np.float32(0))], dtype=np.float32)
    extremes = np.array([np.nan, np.inf, np.finfo("f4").max], dtype=np.float32)
    history = hashlib.sha256()
    count = 0
    for seed in range(1, seeds + 1):
        rng = np.random.default_rng(seed)
        net = _projection(int(rng.integers(1, 33)), float(targets[seed % len(targets)]))
        choices = np.r_[values, extremes] if seed % 5 == 1 else values
        w = net.syn_weight[net.groups["group"].slice]
        w[::2] = rng.choice(choices, size=len(w[::2]))
        net.is_lesioned[:] = rng.random(net.n_neurons) < .05
        net.spike_count[:] = rng.integers(0, 8, size=net.n_neurons)
        networks = list(copies(net, builds))
        factor = [-0., 0., 1., 1.1, .96, .47][seed % 6]
        prune = [0., 1e-6, .04, .25, np.inf, np.nan][seed // 3 % 6]
        for step in range(4):
            for model in networks:
                if step % 2:
                    model.apply_sleep_downscaling(["group", "negative"], downscale_factor=factor,
                                                  prune_threshold=prune)
                else:
                    model.apply_homeostasis(["group", "blocked", "negative"], theta_adapt_lr=.1)
            check(((m.syn_weight, m.theta_base) for m in networks), seed, step, history)
            count += net.n_synapses
    return {"seeds": seeds, "weights_checked": count, "weight_threshold_sha256": history.hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("libraries", nargs="+", type=Path)
    p.add_argument("--queue-seeds", type=int, default=300)
    p.add_argument("--scale-seeds", type=int, default=512)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if min(args.queue_seeds, args.scale_seeds) < 1 or not __debug__:
        p.error("Use positive seed counts and enable Python assertions")
    builds = [load(path) for path in args.libraries]
    result = {"numpy": np.__version__, "python_reference": True,
              "libraries": [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.libraries]}
    with patch.object(network, "_LIB_CACHE", builds[0]):
        result["scheduling"] = scheduling(builds, args.queue_seeds)
        # Exercise exceptional inputs only for isolated weight scaling.
        with np.errstate(all="ignore"):
            result["scaling"] = scaling(builds, args.scale_seeds)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
