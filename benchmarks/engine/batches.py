"""Time independent network copies through the public API.

Run from the repository root with python -m benchmarks.engine.batches.
Each pass gives every network in the batch a different train. A series of
learning passes changes each copy's weights in place, including the warmup.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median
import time

import numpy as np

from benchmarks.engine.bench import describe_host
from benchmarks.engine.workloads import digest, state
from neurogenesis.engine import EventDrivenSpikingNetwork, NetworkBatch


def template(n, fanout, seed):
    rng = np.random.default_rng(seed)
    net = EventDrivenSpikingNetwork(seed=seed)
    sources = n // 2
    net.add_population("in", "bench", sources, is_input=True)
    net.add_population("out", "bench", n - sources)
    pre = np.repeat(np.arange(sources), fanout)
    post = np.concatenate([rng.choice(n - sources, fanout, replace=False) for _ in range(sources)])
    net.add_projection("forward", "in", "out", pairs=(pre, post), w_init_range=(.15, .4))
    net.compile()
    return net


def trains(n, activity, batch, seed):
    rng = np.random.default_rng(seed)
    sources = n // 2
    count = max(1, round(activity * sources))
    for _ in range(batch):
        times = np.sort(rng.uniform(0., 16., count))
        times[:count // 8] = 0.
        cells = rng.choice(sources, count, replace=False).astype(np.int32)
        yield times, cells, rng.uniform(1.25, 1.75, count).astype(np.float32)


def check(net, got):
    if not net.verify_dales_law() or not got.is_strictly_sequential() or got.simultaneous_count:
        raise AssertionError("Invalid spike order or Dale violation")
    trace = digest(got.spike_times, got.spike_sources, got.spike_neurons, got.spike_counts,
                   got.spike_v, got.spike_theta, got.first_spike_times)
    return trace, state(net), got.synaptic_ops


def measure(n, fanout, activity, learning, size, workers, repeats, seed):
    base = template(n, fanout, seed)
    inputs = list(trains(n, activity, size, seed))
    options = {"t_max": 24., "max_spikes": 2 * n, "enable_learning": learning,
               "group_lr": {"forward": .01}}
    result = measure_copies(base, inputs, options, workers, repeats)
    return {"neurons": n, "fanout": fanout, "activity": activity, "learning": learning, **result}


def measure_copies(base, inputs, options, workers, repeats, *, rotate=False, first=None):
    """Compare persistent copies after each round. Optionally rotate trains between slots.

    The first slot of round zero can be checked against an original application call.
    Construction and verification are separate from the wall time of batch.run.
    """
    size = len(inputs)
    if (not workers or min(workers) != 1 or max(workers) > size
            or len(set(workers)) != len(workers) or repeats < 1):
        raise ValueError("Use distinct worker counts including 1, at most one per slot, and positive repeats")
    if base._lib is None or options.get("backend", "cpp") != "cpp":
        raise RuntimeError("The public API comparison requires the native engine")
    initial = base.syn_weight.copy()
    wall = {w: [] for w in workers}
    spikes, operations = 0, 0
    with ExitStack() as stack:
        pools, setup = {}, {}
        for w in workers:
            start = time.perf_counter_ns()
            pools[w] = stack.enter_context(NetworkBatch(base, size, workers=w))
            setup[w] = time.perf_counter_ns() - start
        history = hashlib.sha256()
        for i in range(repeats + 1):
            order = workers[i % len(workers):] + workers[:i % len(workers)]
            if rotate and i:
                inputs = inputs[1:] + inputs[:1]
            outputs = {}
            for w in order:
                start = time.perf_counter_ns()
                outputs[w] = pools[w].run(inputs, **options)
                duration = time.perf_counter_ns() - start
                if i:
                    wall[w].append(duration)
            # Check after timing every worker count, including the untimed warmup.
            reference = None
            for w in sorted(workers):
                results = outputs[w]
                if any(got.total_spikes >= options["max_spikes"] or
                       (got.total_spikes and got.spike_times[-1] > options["t_max"]) for got in results):
                    raise AssertionError("Reached the spike cap or exceeded the time horizon")
                signature = [check(net, got) for net, got in zip(pools[w].members, results, strict=True)]
                if w == 1:
                    reference = signature
                    if not i and first is not None and reference[0] != first:
                        raise AssertionError("First batch member differs from the original call")
                    spikes += sum(int(r.total_spikes) for r in results)
                    operations += sum(int(r.synaptic_ops) for r in results)
                elif reference != signature:
                    raise AssertionError(f"Round {i} changed at {w} workers")
            history.update(json.dumps(reference).encode())
        if base.syn_weight.tobytes() != initial.tobytes():
            raise AssertionError("Batch changed the template")
        changed = sum(int(np.count_nonzero(net.syn_weight != initial))
                      for net in pools[1].members)
        if not options.get("enable_learning") and changed:
            raise AssertionError("Inference changed weights")
    scale = {w: median(a / b for a, b in zip(wall[1], wall[w], strict=True)) for w in workers}
    return {"batch": size, "spikes": spikes, "synaptic_ops": operations, "changed_weights": changed,
            "setup_ns": setup, "wall_ns": wall,
            "speedup": scale, "history_sha256": history.hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--neurons", type=int, nargs="+", default=[128, 1024, 4096])
    p.add_argument("--fanout", type=int, nargs="+", default=[8, 64])
    p.add_argument("--activity", type=float, nargs="+", default=[.05, .5])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if (min(args.neurons) < 2 or min(args.fanout) < 1 or max(args.fanout) > min(args.neurons) // 2
            or not all(0 < v <= 1 for v in args.activity) or args.repeats < 1):
        p.error("Check network sizes, fanout, activity and repeat count")
    if (min(args.workers) != 1 or max(args.workers) > args.batch
            or len(set(args.workers)) != len(args.workers)):
        p.error("Use unique worker counts from 1 to the batch size and include 1")
    rows = []
    for params in itertools.product(args.neurons, args.fanout, args.activity, (False, True)):
        row = measure(*params, args.batch, args.workers, args.repeats, args.seed)
        rows.append(row)
        print(*params, row["speedup"], flush=True)
    report = {"host": describe_host(), "seed": args.seed, "repeats": args.repeats, "rows": rows}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
