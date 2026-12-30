"""Measure 8 × 8 block occupancy by reordering the rows of one fixed projection.

Run with python -m benchmarks.propagation.layouts --output layouts.json.
The benchmark works on synthetic currents, without a trained model or a simulator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from scipy import sparse

if __package__:
    from . import run
else:
    import run  # Standalone use with run.py and kernels.cu in the same directory.

MIXES = (1, 2, 4, 8)


def projection(n, fan_in, seed):
    """Disjoint source blocks within groups of eight consecutive target blocks."""
    block = run.BLOCK
    if n < block**2 or n % (block**2) or fan_in % block or not 0 < fan_in <= n // block:
        raise ValueError("need complete groups of eight blocks and disjoint source sets")
    rng = np.random.default_rng([seed, n, fan_in])
    inhibitory = rng.random(n) < .2
    blocks = np.stack([rng.choice(n // block, (block, fan_in // block), replace=False)
                       for _ in range(n // block**2)])
    blocks.sort(axis=-1)
    columns = (blocks[..., None] * block + np.arange(block)).reshape(-1, fan_in)
    indices = np.repeat(columns, block, axis=0).astype(np.int32).ravel()
    values = rng.uniform(.01, .25, n * fan_in).astype(np.float32)
    values[inhibitory[indices]] *= -1
    return sparse.csr_matrix((values, indices, np.arange(n + 1, dtype=np.int32) * fan_in),
                             shape=(n, n))


def reorder(weights, mix):
    """Interleave mix aligned target blocks, keeping source IDs and spike order."""
    if mix not in MIXES:
        raise ValueError("mix must be 1, 2, 4 or 8")
    order = np.arange(weights.shape[0]).reshape(-1, mix, run.BLOCK).transpose(0, 2, 1).ravel()
    placed = weights[order]
    inverse = np.argsort(order)
    restored = placed[inverse]
    for expected, actual in zip(run.parts(weights), run.parts(restored), strict=True):
        if expected.tobytes() != actual.tobytes():
            raise AssertionError("the inverse row permutation changed the projection")
    return placed, inverse


def measure(lib, weights, mix, workloads, seed, samples, cuda):
    n = weights.shape[0]
    placed, inverse = reorder(weights, mix)
    matrices, costs = run.prepare(placed, cuda)
    if matrices["bsr"].nnz != weights.nnz * mix:
        raise AssertionError("unexpected number of padded entries")
    digest = hashlib.sha256()
    for array in run.parts(weights):
        digest.update(array)
    graph = {
        "n": n, "fan_in": weights.nnz // n, "pattern": f"mix{mix}",
        "density": weights.nnz / n**2, "block_fill": 1 / mix, "edges": weights.nnz,
        "original_csr_sha256": digest.hexdigest(), "formats": costs, "cases": [],
    }
    for batch, active in workloads:
        ids = run.spike_ids(n, batch, active, seed)
        case = run.run_case(lib, matrices, ids, samples, cuda)
        # Independently verify all layouts against the same unpermuted sums.
        expected = run.reference(matrices["active"], ids).ordered[:, inverse]
        case["original_order_sha256"] = hashlib.sha256(expected.tobytes()).hexdigest()
        graph["cases"].append(case)
    return graph


def sweep(lib, n, fan_in, workloads, seed, samples, cuda):
    weights = projection(n, fan_in, seed)
    reference = None
    for mix in (MIXES if seed % 2 else MIXES[::-1]):
        graph = measure(lib, weights, mix, workloads, seed, samples, cuda)
        checks = [(c["active_edges"], c["original_order_sha256"]) for c in graph["cases"]]
        if reference is None:
            reference = checks
        elif checks != reference:
            raise AssertionError("restoring the target order changed the currents")
        yield graph


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    p.add_argument("--cuda", action="store_true", help="include CUDA 12.x methods")
    p.add_argument("--samples", type=int, default=7)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.seed < 0 or args.samples < 1:
        p.error("seed must be nonnegative and samples positive")
    lib = run.build(args.cuda)
    report = {"suite": args.suite, "seed": args.seed, "samples": args.samples,
              "block": run.BLOCK, "tile": run.TILE, "environment": run.environment(lib, args.cuda),
              "graphs": []}
    smoke = args.suite == "smoke"
    for n in ((384,) if smoke else (1024, 2048, 8192)):
        sizes = (24,) if smoke else (24, n // 16)
        batches = (1, 8) if smoke else (1, 8, 64)
        workloads = [(b, a) for b in batches for a in (1, n // 64, n // 8)]
        for fan_in in sizes:
            print(f"{n=} {fan_in=}", file=sys.stderr, flush=True)
            report["graphs"].extend(sweep(lib, n, fan_in, workloads, args.seed,
                                          args.samples, args.cuda))
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
