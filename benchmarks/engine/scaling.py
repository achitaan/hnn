"""Paired homeostasis and sleep timings using generated projections."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import time

import numpy as np

if __package__:
    from .bench import describe_host
else:
    from bench import describe_host


def measure(libs, mode, n, fan_in, zeros, layout, seed, repeats):
    rng = np.random.default_rng(seed)
    m = n * fan_in
    # Separate mutable arrays per call, restored outside the timer. This
    # avoids measuring repeated downscaling of already-converged weights.
    calls = max(1, min(128, 131072 // m))
    post = np.tile(np.arange(n, dtype=np.int32), fan_in)
    initial = rng.uniform(.005, .24, m).astype(np.float32)
    initial[rng.random(m) < zeros] = 0.
    weights = np.empty((calls, m), np.float32)
    thresholds = np.empty((calls, n), np.float32)
    inhibitory = np.zeros(n, np.uint8)
    lesioned = np.zeros(n, np.uint8)
    if layout == "mixed":
        rng.shuffle(post)
        inhibitory[:] = rng.random(n) < .2
        lesioned[:] = rng.random(n) < .02
    spikes = rng.integers(0, 6, n, dtype=np.int32)
    rate = np.full(n, .2, np.float32)
    start, count, active = np.array([0], np.int32), np.array([m], np.int32), np.ones(1, np.uint8)
    lo, hi = np.zeros(m, np.float32), np.full(m, .25, np.float32)
    target = np.array([(.15 if mode == "normalize" else -.1) * fan_in * (1. - zeros)], np.float32)
    jobs = []
    for w, theta in zip(weights, thresholds):
        if mode == "sleep":
            args = [1, start, count, active, lo, hi, w, ct.c_float(.96), ct.c_float(.04)]
        else:
            args = [n, 1, inhibitory, lesioned, spikes, post, start, count, lo, hi, w, target,
                    active, rate, ct.c_float(.008), ct.c_float(.7), ct.c_float(1.55), theta]
        jobs.append([ct.c_void_p(a.ctypes.data) if isinstance(a, np.ndarray) else a for a in args])

    times = {name: dict(wall_ns=[], cpu_ns=[]) for name in libs}
    expected = None
    for i in range(-1, repeats):
        for name in (reversed(libs) if i % 2 else libs):
            lib = libs[name]
            func = lib.apply_sleep_downscaling if mode == "sleep" else lib.apply_homeostasis
            func.restype = None
            weights[:] = initial
            thresholds.fill(1.)
            cpu = time.process_time_ns()
            wall = time.perf_counter_ns()
            for job in jobs:
                func(*job)
            wall = time.perf_counter_ns() - wall
            cpu = time.process_time_ns() - cpu
            digest = hashlib.sha256(weights)
            digest.update(thresholds)
            if expected is None:
                expected = digest.hexdigest()
            elif digest.hexdigest() != expected:
                raise AssertionError(f"{name} {mode} changed weights or thresholds")
            if i >= 0:
                times[name]["wall_ns"].append(wall)
                times[name]["cpu_ns"].append(cpu)
    for entry in times.values():
        entry["weights_per_s"] = m * calls * 1e9 / statistics.median(entry["wall_ns"])
    ratios = {clock[:-3] + "_speedup": statistics.median(
        a / b for a, b in zip(times["baseline"][clock], times["candidate"][clock])
    ) for clock in ("wall_ns", "cpu_ns")}
    return dict(mode=mode, neurons=n, fan_in=fan_in, zeros=zeros, layout=layout, calls=calls,
                changed_weights=int(np.count_nonzero(initial != weights[0])), digest=expected,
                **times, **ratios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--neurons", nargs="+", type=int, default=[128, 1024, 4096])
    parser.add_argument("--fan-in", nargs="+", type=int, default=[1, 64])
    parser.add_argument("--zeros", nargs="+", type=float, default=[0., .8])
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(*args.neurons, *args.fan_in, args.repeats) <= 0 or not 0 <= min(args.zeros) <= max(args.zeros) < 1:
        parser.error("Use positive sizes and repeats, with 0 <= zeros < 1")
    paths = dict(baseline=args.baseline, candidate=args.candidate)
    libs = {name: ct.CDLL(str(path.resolve())) for name, path in paths.items()}
    if any(lib.neurogenesis_kernel_revision() not in (2, 3) for lib in libs.values()):
        raise ValueError("Incompatible kernel revision")
    report = dict(host=describe_host(), seed=args.seed, repeats=args.repeats, rows=[],
                  libraries={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()})
    for n, k, zeros in itertools.product(args.neurons, args.fan_in, args.zeros):
        for mode, layout in [("normalize", "regular"), ("normalize", "mixed"),
                             ("cap", "regular"), ("cap", "mixed"), ("sleep", "regular")]:
            row = measure(libs, mode, n, k, zeros, layout, args.seed, args.repeats)
            print(json.dumps(row), flush=True)
            report["rows"].append(row)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
