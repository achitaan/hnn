"""Paired end-to-end checks for two ABI-compatible HNN kernel builds.

From the repository root with single-threaded BLAS, run
python -m benchmarks.engine.workloads old.so new.so --output workloads.json
Construction, checkpoint loading, logging and parity checks are outside the timers.
"""
import argparse
import ctypes
import gc
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.engine import network
from neurogenesis.reading.reader import Reader
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import EmbodiedWorld


CASES = ("sort_1", "sort_16", "sort_32", "reader", "perceive", "experience", "speak")
PROMPTS = (
    "I see a red apple next to hot coffee. I bite the cold one.",
    "I see hot coffee next to a red apple. I bite the cold one.",
    "I see a bell next to snow. I listen to the first one.",
    "I see soup next to ice. I taste the hot one.",
)


def setup(name, root, seed):
    """Return the networks to check and one deterministic unit of work."""
    rng = np.random.default_rng(seed)
    if name.startswith("sort_"):
        batch = int(name.split("_")[1])
        kinds = {1: 8, 16: 24, 32: 64}[batch]
        model = Sorter([str(i) for i in range(kinds)], seed, n_cues=512)
        model.cues = {i: i for i in range(512)}
        items = [rng.choice(512, size=11, replace=False) for _ in range(batch)]
        right = [str(i % kinds) for i in range(batch)]
        return [model.net], lambda: model.practise(items, right, 0.05)
    if name == "reader":
        reader = Reader(128, seed=seed)
        stories = rng.integers(2, 128, size=(4, 17)).tolist()
        return [reader.net], lambda: reader.read(stories, 0.05, batch=32)
    if name == "speak":
        cortex = SpikingCorticalTransformer.load_checkpoint(root / "gpt_latest.npz")

        def speak():
            answers = []
            for prompt in PROMPTS:
                answer = cortex.think_and_generate(prompt)
                if not answer.strictly_sequential or answer.simultaneous_count:
                    raise AssertionError("non-sequential speech")
                answers.append((answer.generated_text, answer.attended_slot, answer.total_spikes))
            return answers

        return [cortex.sensory_brain.net, cortex.cortex], speak

    brain = NeuroGenesisBrain.load(root / "stage_6.npz")
    world = EmbodiedWorld(seed=seed)
    objects = [world.canonical(word) for word in ("apple", "coffee", "ice", "bell")]
    if name == "experience":
        return [brain.net], lambda: [brain.experience(obj, stage_id=5).total_spikes for obj in objects]
    if name == "perceive":
        return [brain.net], lambda: [
            brain.perceive(image=o.image, touch=o.touch, taste=o.taste, sound=o.sound).predicted_nouns
            for o in objects]
    raise ValueError(name)


def digest(*arrays):
    out = hashlib.sha256()
    for array in arrays:
        out.update(str((array.dtype.str, array.shape)).encode())
        out.update(np.ascontiguousarray(array))
    return out.hexdigest()


def state(net):
    return digest(net.syn_weight, net.theta_base, net.v, net.theta, net.x_trace,
                  net.y_trace, net.t_last, net.t_last_spike, net.t_ref_end)


def run_once(name, root, seed, lib, audit=False):
    calls = []
    original = network.EventDrivenSpikingNetwork.run

    def traced(net, *args, **kwargs):
        if net._lib is not lib or kwargs.get("backend") == "python":
            raise AssertionError("wrong kernel")
        result = original(net, *args, **kwargs)
        if not result.is_strictly_sequential() or result.simultaneous_count or not net.verify_dales_law():
            raise AssertionError("invalid trace")
        trace = digest(result.spike_neurons, result.spike_sources, result.spike_times, result.spike_v,
                       result.spike_theta, result.spike_counts, result.first_spike_times)
        calls.append((trace, state(net), result.total_spikes, result.synaptic_ops))
        return result

    with patch.object(network, "_LIB_CACHE", lib):
        nets, work = setup(name, root, seed)
        before = [net.syn_weight.copy() for net in nets]
        if audit:
            with patch.object(network.EventDrivenSpikingNetwork, "run", traced):
                result = work()
            elapsed = None
            if not calls or not sum(c[2] for c in calls):
                raise AssertionError("no spikes recorded")
        else:
            enabled = gc.isenabled()
            try:
                gc.disable()
                start = time.thread_time_ns()
                result = work()
                elapsed = time.thread_time_ns() - start
            finally:
                if enabled:
                    gc.enable()
        if not all(net.verify_dales_law() for net in nets):
            raise AssertionError("invalid final weights")
        changed = sum(int(np.count_nonzero(a != n.syn_weight)) for a, n in zip(before, nets))
        outcome = dict(reply=result, states=[state(net) for net in nets], changed_weights=changed)
        sizes = [(int(n.n_neurons), int(n.n_synapses)) for n in nets]
    return outcome, calls, sizes, elapsed


def compare(name, root, seed, libraries, repeats):
    first, second = [run_once(name, root, seed, lib, audit=True) for lib in libraries]
    if first != second:
        raise AssertionError(f"{name} changed its spikes, state or replies")
    outcome, calls, sizes, _ = first
    times = [[], []]
    for i in range(repeats):
        for j in (range(2) if i % 2 == 0 else (1, 0)):
            gc.collect()
            got, _, _, elapsed = run_once(name, root, seed, libraries[j])
            if got != outcome:
                raise AssertionError(f"{name} changed during the timed run")
            times[j].append(elapsed)
    return {
        "workload": name, "neurons_synapses": sizes, "calls": len(calls),
        "spikes": sum(c[2] for c in calls), "synaptic_ops": sum(c[3] for c in calls),
        "changed_weights": outcome["changed_weights"],
        "trace_state_sha256": hashlib.sha256(json.dumps(calls).encode()).hexdigest(),
        "baseline_cpu_ns": times[0], "candidate_cpu_ns": times[1],
        "median_paired_speedup": median(a / b for a, b in zip(*times)),
    }


def load(path):
    # Use the production ctypes signatures without triggering a rebuild.
    lib = ctypes.CDLL(str(path.resolve()))
    if lib.neurogenesis_kernel_revision() not in (2, 3):
        raise ValueError(f"{path} is not a compatible kernel")
    with patch.object(network, "_LIB_CACHE", None), patch.object(network, "_open_cpp_kernel", return_value=lib):
        return network._load_cpp_kernel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0:
        parser.error("use positive repeats and a nonnegative seed")
    paths = [args.baseline, args.candidate]
    libraries = [load(p) for p in paths]
    cpuinfo = Path("/proc/cpuinfo")
    cpu = next((line.split(":", 1)[-1].strip() for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")), "") if cpuinfo.is_file() else platform.processor()
    report = {
        "cpu": cpu, "python": platform.python_version(), "numpy": np.__version__,
        "seed": args.seed, "repeats": args.repeats,
        "libraries": [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths], "cases": [],
    }
    for name in args.cases:
        result = compare(name, args.checkpoints, args.seed, libraries, args.repeats)
        print(name, result["spikes"], result["changed_weights"], round(result["median_paired_speedup"], 3))
        report["cases"].append(result)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
