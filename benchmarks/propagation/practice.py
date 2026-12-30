"""Time the isolated Ear practice update and a synthetic batch including evidence."""
import argparse
import json
import platform
from pathlib import Path
from statistics import median
import time

import numpy as np
import scipy
from scipy.sparse import csr_matrix

if __package__:
    from neurogenesis.hearing.sound_update import active_words, all_words, separate_rounding, update
else:  # standalone with sound_update.py beside this file
    from sound_update import active_words, all_words, separate_rounding, update


def lesson_batch(sound, spikes, right, lr, apply, seed):
    """One synthetic practice batch including lapses, evidence, ranking and update."""
    heard = spikes.copy()
    heard.data = (np.random.default_rng(seed).random(heard.nnz) >= 0.6).astype(np.float32)
    heard.eliminate_zeros()
    evidence = heard @ sound
    rows = np.arange(len(right))
    own = evidence[rows, right]
    evidence[rows, right] = -np.inf
    rivals = np.argpartition(-evidence, 8, axis=1)[:, :8]
    lead = own[:, None] - np.take_along_axis(evidence, rivals, axis=1)
    change = np.zeros_like(evidence)
    np.put_along_axis(change, rivals, -(lead < 10).astype(np.float32), axis=1)
    change[rows, right] = (lead < 10).sum(axis=1)
    learns = np.flatnonzero(change.any(axis=1))
    apply(sound, heard[learns], change[learns], lr)
    return int((lead.min(axis=1) <= 0).sum())


def measure(seed, samples, cues, words, batch, active, rivals):
    rng = np.random.default_rng(seed)
    initial = rng.random((cues, words), dtype=np.float32)
    initial -= 0.5
    initial *= 0.05
    lengths = rng.integers(active * 3 // 4, min(cues, active * 5 // 4) + 1, size=batch)
    ids = np.concatenate([np.sort(rng.choice(cues, length, replace=False)) for length in lengths])
    spikes = csr_matrix((np.ones(len(ids), np.float32), ids, np.r_[0, lengths.cumsum()]), (batch, cues))
    if rivals is None:
        argument = rng.integers(words, size=batch)
    else:
        argument = np.zeros((batch, words), np.float32)
        for row in argument:
            count = rivals or int(rng.integers(1, 9))
            selected = rng.choice(words, count + 1, replace=False)
            row[selected[0]] = count
            row[selected[1:]] = -1

    work, expected = np.empty_like(initial), np.empty_like(initial)
    methods = (all_words, active_words, update)
    us = {fn.__name__: [] for fn in methods}
    rates = np.geomspace(0.02, 0.002, 4)
    for r in range(samples + 1):
        lr = rates[r % len(rates)]
        # Keep each pair on the same initial weights. Reverse the timing order on alternate trials.
        for i, fn in enumerate(methods if r % 2 == 0 else reversed(methods)):
            work[:] = initial
            start = time.perf_counter_ns()
            if rivals is None:
                lesson_batch(work, spikes, argument, lr, fn, seed)
            else:
                fn(work, spikes, argument, lr)
            elapsed = (time.perf_counter_ns() - start) / 1000
            if r:
                us[fn.__name__].append(elapsed)
            if i == 0:
                expected[:] = work
            elif not np.array_equal(expected.view(np.uint32), work.view(np.uint32)):
                raise AssertionError(f"weight mismatch on trial {r}, {fn.__name__}")
    return {
        "cues": cues, "words": words, "batch": batch, "spikes": spikes.nnz,
        "target_spikes_per_row": active, "rivals": rivals or ("mixed" if rivals == 0 else "from evidence"),
        "separate_rounding": separate_rounding(words), "us": us,
        "medians_us": {k: median(v) for k, v in us.items()},
        "chosen_speedup": median(us["all_words"]) / median(us["update"]),
    }


def workloads():
    # Isolate writes after dropping silent cues. Vary table size, batch and how many rivals change.
    yield (480, 7, 12, 160, 6)
    for words in (128, 256, 383, 384, 385, 512):
        yield (20_000, words, 256, 250, 8)
    for cues in (4096, 8192, 12_000):
        yield (cues, 384, 256, 250, 8)
    for batch in (1, 2, 3, 4, 8, 32, 256):
        yield (20_000, 597, batch, 250, 8)
    for rivals in (1, 2, 0):
        yield (20_000, 597, 256, 250, rivals)
    for active in (40, 350):
        yield (20_000, 597, 256, active, 8)
    # Include evidence and winner selection. About 250 of the 625 cues survive the 60% lapse.
    for batch in (1, 32, 256):
        yield (20_000, 597, batch, 625, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    report = {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "seed": args.seed, "samples": args.samples, "cases": [],
    }
    for shape in workloads():
        case = measure(args.seed, args.samples, *shape)
        report["cases"].append(case)
        print(*shape, f"{case['chosen_speedup']:.2f}x", flush=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
