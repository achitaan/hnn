"""Paired CPU trials for two libspiking_core builds with the shared revision-2/3 ABI.

Only Python, NumPy and the two libraries are needed. No checkpoints, package
import, evaluation examples or learning across independent batch members.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np


def load(path):
    lib = ct.CDLL(str(path.resolve()))
    if lib.neurogenesis_kernel_revision() not in (2, 3):
        raise ValueError(f"Incompatible native kernel at {path}")
    return lib.run_event_driven_sim


def describe_host():
    cpu = Path("/proc/cpuinfo")
    quota = Path("/sys/fs/cgroup/cpu.max")
    model = next((line.split(":", 1)[1].strip() for line in cpu.read_text().splitlines()
                  if line.startswith("model name")), "") if cpu.exists() else platform.processor()
    return dict(cpu=model, platform=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, cpu_count=os.cpu_count(),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                cpu_max=quota.read_text().strip() if quota.exists() else None)


def csr(rows, groups, n):
    """Stable CSR, split into consecutive runs of a single plasticity group."""
    indices = np.argsort(rows, kind="stable").astype(np.int32)
    counts = np.bincount(rows, minlength=n)
    ptr = np.cumsum(np.r_[0, counts], dtype=np.int32)
    order = groups[indices]
    starts = np.flatnonzero(np.r_[True, (np.diff(order) != 0) | (np.diff(rows[indices]) != 0)]).astype(np.int32)
    ends = np.r_[starts[1:], np.int32(len(rows))]
    return [ptr, indices, np.searchsorted(starts, ptr).astype(np.int32), order[starts], starts, ends]


class Trial:
    """Independent E/I network. Keep every native pointer alive for the trial."""

    def __init__(self, n, fanout, activity, weak, bursts, pattern, learning, seed):
        rng = np.random.default_rng(seed)
        inh = (np.arange(n) >= n - n // 4).astype(np.uint8)
        pre = np.repeat(np.arange(n, dtype=np.int32), fanout)
        # Unique targets per source without allocating a dense n by n matrix.
        targets = np.empty((n, fanout), dtype=np.int32)
        for i, row in enumerate(targets):
            row[:] = rng.choice(n - 1, fanout, replace=False)
            row += row >= i
            row.sort()
        post = targets.ravel()
        group = inh[pre].astype(np.int32)
        delay = rng.uniform(.15, 2.5, len(pre)).astype(np.float32)
        mag = rng.uniform(.5, 1.5, len(pre)) * min(.26, 3.2 / fanout)
        mag[rng.random(len(pre)) < weak] = .001
        self.initial = np.where(group, -2 * mag, mag).astype(np.float32)
        self.weight = self.initial.copy()
        low = np.where(group, -1., 0.).astype(np.float32)
        high = np.where(group, 0., 1.).astype(np.float32)
        self.split = (n - n // 4) * fanout

        count = max(1, round(n * activity))
        spacing = 3000 if pattern in ("gapped", "probes") else 16
        cells = rng.integers(0, n, size=(bursts, count), dtype=np.int32)
        times = spacing * np.arange(bursts)[:, None] + rng.uniform(.25, 10., cells.shape)
        stride = 1 if pattern == "coincident" else 8
        times[:, ::stride] = spacing * np.arange(bursts)[:, None]  # exact ties at boundaries
        current = rng.uniform(1.2, 1.8, cells.shape).astype(np.float32)
        if pattern in ("gapped", "probes"):
            # Spread the same total subthreshold current over 4 or 64 probes.
            # The latter creates many more inputs than synaptic deliveries,
            # as in the conversation sorter's decision phase.
            repeats = 64 if pattern == "probes" else 4
            steps = count * repeats
            probe = spacing * np.arange(bursts)[:, None] + 11. + np.arange(steps) * (4. / steps)
            times = np.c_[times, probe]
            cells = np.c_[cells, np.tile(cells, (1, repeats))]
            current = np.c_[current, np.full(probe.shape, .5 / repeats, np.float32)]
        order = np.argsort(times.ravel(), kind="stable") if pattern != "shuffled" else rng.permutation(times.size)
        self.ext_count = len(order)
        self.horizon = float((bursts - 1) * spacing + 16)
        self.limit = n * bursts * 10

        def vec(value):
            return np.full(n, value, np.float32)

        tau_m, tau_theta, tau_pre, tau_post = map(vec, (13., 20., 15., 18.))
        inverse = [1. / tau.astype(np.float64) for tau in (tau_m, tau_theta, tau_pre, tau_post)]
        self.state = [np.empty(n, dtype) for dtype in ("f4", "f4", "f8", "f8", "f4", "f4", "f8", "i4", "f8")]
        self.trace = [np.empty(self.limit, dtype) for dtype in ("f8", "i4", "i4", "f4", "f4")]
        self.spikes, self.ops, self.ties = [np.empty(1, dtype) for dtype in ("i4", "i8", "i4")]
        # Same layout and independent arrays as EventDrivenSpikingNetwork.run.
        self.reuse = ct.c_int(0)
        self.args = [
            n, len(pre), 2, inh, np.zeros(n, np.uint8), tau_m, tau_theta, vec(2.), vec(0.), vec(0.),
            vec(1.), vec(.35), tau_pre, tau_post, *inverse, *self.state,
            pre, post, self.weight, delay, group, low, high, *csr(pre, group, n), *csr(post, group, n),
            len(order), times.ravel()[order], cells.ravel()[order], current.ravel()[order],
            ct.c_double(self.horizon), self.limit, 1, int(learning), self.reuse,
            np.array([.003, 0.], np.float32), np.array([1.1, 1.], np.float32),
            np.array([.9, 1.1], np.float32), np.zeros(2, np.uint8),
            ct.c_float(1.), ct.c_float(.55), ct.c_float(.14), ct.c_double(.0001),
            *self.trace, self.spikes, self.ops, self.ties,
        ]
        self.native = [ct.c_void_p(a.ctypes.data) if isinstance(a, np.ndarray) else a for a in self.args]

    def run(self, func):
        if func(*self.native) != 0:
            raise RuntimeError("Native simulation failed")

    def check(self, learning):
        """Check the entire emitted trace, neuron state, counts and learned weights."""
        k = int(self.spikes[0])
        times = self.trace[0][:k]
        if not (0 < k < self.limit and self.ties[0] == 0 and np.all(np.diff(times) > 0)
                and times[0] >= 0 and times[-1] <= self.horizon):
            raise AssertionError("Invalid spike order, horizon or cap reached")
        w = self.weight
        if not (np.all(w[:self.split] >= 0) and np.all(w[self.split:] <= 0)):
            raise AssertionError("Dale violation")
        changed = int(np.count_nonzero(w != self.initial))
        if changed and not learning:
            raise AssertionError("Inference changed weights")
        digest = hashlib.sha256()
        for array in [w, *self.state, *(a[:k] for a in self.trace), self.spikes, self.ops, self.ties]:
            digest.update(array)
        return (digest.hexdigest(), k, int(self.ops[0]), changed)


def measure(trials, func, pool, iterations, learning, *, reuse=False, verify=False):
    for trial in trials:
        np.copyto(trial.weight, trial.initial)
        if reuse:
            # The cache is thread local. Start a new immutable sequence on
            # the calling thread before measuring steady-state inference.
            trial.reuse.value = 0
            trial.run(func)
            trial.reuse.value = 1
    history = []
    cpu = time.process_time_ns()
    wall = time.perf_counter_ns()
    for _ in range(iterations):
        if pool is None:
            for trial in trials:
                trial.run(func)
        else:
            list(pool.map(Trial.run, trials, itertools.repeat(func)))
        if verify:
            history.append([trial.check(learning) for trial in trials])
    wall = time.perf_counter_ns() - wall
    cpu = time.process_time_ns() - cpu
    return wall, cpu, history if verify else [trial.check(learning) for trial in trials]


def compare(trials, funcs, workers, iterations, repeats, learning, reuse):
    times = {key: {"wall_ns": [], "cpu_ns": []} for key in funcs}
    expected = None
    with ThreadPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        # Check every episode in an untimed warmup. Alternate AB/BA after that.
        for i in range(-1, repeats):
            for key in (reversed(funcs) if i % 2 else funcs):
                wall, cpu, result = measure(trials, funcs[key], pool, iterations, learning,
                                            reuse=reuse, verify=i < 0)
                if expected is None:
                    expected = result
                elif result != (expected if i < 0 else expected[-1]):
                    raise AssertionError(f"Trace, state or weights differ for {key}, repetition {i}")
                if i >= 0:
                    times[key]["wall_ns"].append(wall)
                    times[key]["cpu_ns"].append(cpu)
    expected = expected[-1]
    for entry in times.values():
        entry["networks_per_s"] = iterations * len(trials) * 1e9 / statistics.median(entry["wall_ns"])
    ratios = {clock[:-3] + "_speedup": statistics.median(
        a / b for a, b in zip(times["baseline"][clock], times["candidate"][clock])
    ) for clock in ("wall_ns", "cpu_ns")}
    return dict(workers=workers, **times, **ratios, final_spikes=sum(r[1] for r in expected),
                final_synaptic_ops=sum(r[2] for r in expected), changed_weights=sum(r[3] for r in expected),
                digest=hashlib.sha256("".join(r[0] for r in expected).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    for name, dtype, default in [
        ("neurons", int, [256, 1024]), ("fanout", int, [8, 64]), ("activity", float, [.125]),
        ("weak", float, [0.]), ("batch", int, None), ("workers", int, None),
    ]:
        parser.add_argument("--" + name, type=dtype, nargs="+", default=default)
    parser.add_argument("--learning", nargs="+", type=int, choices=[0, 1])
    parser.add_argument("--reuse", action="store_true", help="Warm the inference edge cache on one thread")
    parser.add_argument("--pattern", nargs="+", choices=["sorted", "shuffled", "gapped", "probes", "coincident"], default=["sorted"])
    parser.add_argument("--bursts", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.batch = args.batch or ([1] if args.reuse else [1, 4])
    args.workers = args.workers or ([1] if args.reuse else [1, 4])
    args.learning = args.learning or ([0] if args.reuse else [0, 1])
    if args.reuse and (args.batch != [1] or args.workers != [1] or args.learning != [0]):
        parser.error("--reuse requires --batch 1 --workers 1 --learning 0")
    if not (min(args.neurons) >= 4 and 0 < min(args.fanout) <= max(args.fanout) < min(args.neurons)
            and min(args.activity) > 0 and 0 <= min(args.weak) <= max(args.weak) <= 1
            and min(args.workers + args.batch + [args.bursts, args.iterations, args.repeats]) > 0
            and min(args.batch) >= min(args.workers)):
        parser.error("Check sizes, fanout < neurons, weak in [0,1], and workers <= batch")
    paths = dict(baseline=args.baseline, candidate=args.candidate)
    funcs = {name: load(path) for name, path in paths.items()}
    report = dict(host=describe_host(), iterations=args.iterations, repeats=args.repeats, seed=args.seed,
                  bursts=args.bursts, libraries={k: hashlib.sha256(p.read_bytes()).hexdigest()
                                               for k, p in paths.items()}, rows=[])
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)
    for n, k, activity, weak, pattern, learning in itertools.product(
            args.neurons, args.fanout, args.activity, args.weak, args.pattern, args.learning):
        trials = [Trial(n, k, activity, weak, args.bursts, pattern, learning, args.seed + i)
                  for i in range(max(args.batch))]
        for batch in args.batch:
            verified = None
            for workers in args.workers:
                if workers > batch:
                    continue
                result = compare(trials[:batch], funcs, workers, args.iterations, args.repeats, learning, args.reuse)
                if verified is not None and verified != result["digest"]:
                    raise AssertionError("Worker count changed outputs")
                verified = result["digest"]
                row = dict(neurons=n, fanout=k, density=k / (n - 1), activity=activity, weak=weak,
                           pattern=pattern, external_events=trials[0].ext_count, learning=bool(learning),
                           batch=batch, reuse=args.reuse, **result)
                report["rows"].append(row)
                print(json.dumps(row), flush=True)
                if args.output:
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
        del trials


if __name__ == "__main__":
    main()
