"""Time recorded HNN simulation calls through independent NetworkBatch copies.

Run from the repository root with python -m benchmarks.engine.replay_batches.
This measures the public simulation API. Encoding, subsequent calls in a task,
learning outside the simulator, and decoding are outside the measurement.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.engine import workloads
from benchmarks.engine.batches import check, measure_copies
from benchmarks.engine.bench import describe_host
from neurogenesis.engine import network


def capture(name, checkpoints):
    """Capture the template before the first call and make independent input trains.

    The sensory workloads make one call for each of four objects. Other workloads
    contribute the first call of each run. Speech prompts 0 and 3 give distinct
    inputs at the same 650 ms horizon. The third prompt requires a longer window.
    """
    sensory = name in ("perceive", "experience")
    run = network.EventDrivenSpikingNetwork.run
    signature = inspect.signature(run)
    template, first = None, None
    recorded = False
    trains, settings = [], []

    def record(net, *args, **kwargs):
        nonlocal template, first, recorded
        if sensory or not recorded:
            params = signature.bind(net, *args, **kwargs).arguments
            params.pop("self")
            trains.append(tuple(params.pop("ext_" + k).copy() for k in ("times", "neurons", "currents")))
            settings.append(deepcopy(params))
            if template is None:
                template = deepcopy(net)
            recorded = True
        result = run(net, *args, **kwargs)
        if first is None:
            first = check(net, result)
        return result

    if name == "speak":
        prompts = [(workloads.PROMPTS[i],) for i in (0, 3)]
    else:
        prompts = [workloads.PROMPTS] * (1 if sensory else 4)
    for seed, group in enumerate(prompts, start=1):
        recorded = False
        with patch.object(workloads, "PROMPTS", group):
            _, work = workloads.setup(name, checkpoints, seed)
            with patch.object(network.EventDrivenSpikingNetwork, "run", record):
                work()
    if len(trains) != (2 if name == "speak" else 4):
        raise AssertionError("Unexpected number of captured calls")
    for params in settings[1:]:
        np.testing.assert_equal(params, settings[0])
    hashes = [workloads.digest(*inputs) for inputs in trains]
    if len(set(hashes)) != len(trains):
        raise AssertionError("Workload must provide distinct input trains")
    return template, trains, settings[0], first, hashes


def measure(name, checkpoints, size, workers, repeats):
    template, trains, options, original, hashes = capture(name, checkpoints)
    if size % len(trains):
        raise ValueError("Use a multiple of the number of captured trains")
    inputs = trains * (size // len(trains))
    row = measure_copies(template, inputs, options, workers, repeats, rotate=True, first=original)
    learning = bool(options.get("enable_learning"))
    if learning and not row["changed_weights"]:
        raise AssertionError("Learning case made no weight updates")
    return {"workload": name, "neurons": template.n_neurons, "synapses": template.n_synapses,
            "learning": learning, "input_lengths": [len(t[0]) for t in trains],
            "input_sha256": hashes, **row}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--cases", nargs="+", choices=workloads.CASES, default=workloads.CASES)
    p.add_argument("--batches", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--reverse", action="store_true", help="reverse case order and worker rotation")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if (args.repeats < 1 or min(args.workers) != 1 or max(args.workers) > min(args.batches)
            or len(set(args.workers)) != len(args.workers)):
        p.error("Use positive repeats and distinct worker counts from 1 to the smallest batch, including 1")
    if any(size % 4 for size in args.batches):
        p.error("Use batches divisible by four for a balanced mix of input trains")
    cases = [(name, size) for name in args.cases for size in args.batches]
    if args.reverse:
        args.workers.reverse()
        cases.reverse()
    rows = []
    for name, size in cases:
        row = measure(name, args.checkpoints, size, args.workers, args.repeats)
        rows.append(row)
        print(name, size, row["speedup"], flush=True)
    report = {"host": describe_host(), "repeats": args.repeats, "reverse": args.reverse,
              "kernel": hashlib.sha256(network._SO_PATH.read_bytes()).hexdigest(), "rows": rows}
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
